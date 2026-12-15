"""CLI: load labels.csv, build datasets/loaders, train, checkpoint, evaluate the best model."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import torch
from torch.optim import Adam
from torch.utils.data import DataLoader

from mouse_keypoints.config import DINO_IMG_SIZE, Config, default_config
from mouse_keypoints.data import FKDataset, build_frame_index, load_labels, make_splits, subsample_frames
from mouse_keypoints.effnet import EffNetKeypointRegressor
from mouse_keypoints.inference import evaluate_labels, save_evaluation
from mouse_keypoints.trainer import Trainer
from mouse_keypoints.transforms import CombinedTransform, build_image_transforms
from mouse_keypoints.utils import ExperimentTracker, get_logger, plot_loss_history, set_seed, setup_logging

logger = get_logger(__name__)


def training_dir(cfg: Config, model_name: str, run_name: str | None, resume_from: str | None) -> Path:
    source_dir = Path(resume_from).resolve(strict=True).parent if resume_from else None
    if run_name is None and source_dir is not None and source_dir.parent == (cfg.outputs_dir / model_name).resolve():
        return source_dir

    if run_name is None:
        run_name = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    directory = cfg.run_dir(model_name, run_name)
    directory.mkdir(parents=True, exist_ok=directory.resolve() == source_dir)
    return directory


def final_evaluation(model, val_labels, cfg: Config, tracker: ExperimentTracker, checkpoint_dir,
                     img_size: int, heatmaps: bool, coordinate_scale: float) -> None:
    """Evaluate the best checkpoint on the validation split in original-image pixels."""
    best = checkpoint_dir / "model_best.pth"
    if best.exists():
        checkpoint = torch.load(best, map_location=cfg.device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        logger.info("Evaluating best checkpoint (epoch %d)", checkpoint["epoch"])

    results = evaluate_labels(model, val_labels, cfg.data_dir, img_size, cfg.device,
                              cfg.batch_size, cfg.num_workers, heatmaps=heatmaps, rmse_scale=coordinate_scale)
    paths = save_evaluation(results, checkpoint_dir / "eval")
    overall = results["overall"]
    logger.info("Eval: mean error %.2f px | median %.2f px | PCK@5px %.1f%% | PCK@10px %.1f%%",
                overall["mean_px"], overall["median_px"], 100 * overall["pck@5px"], 100 * overall["pck@10px"])
    logger.info("Per-video:\n%s", results["per_video"].to_string(index=False))
    logger.info("Evaluation files written to %s", checkpoint_dir / "eval")

    tracker.set_summary(**{f"eval/{k}": v for k, v in overall.items()})
    tracker.log_table("eval/per_keypoint", results["per_keypoint"])
    tracker.log_table("eval/per_video", results["per_video"])
    tracker.log_image("eval/per_keypoint_error", paths["plot"])


def main(
    cfg: Config = default_config,
    num_epochs: int = 50,
    resume_from: str | None = None,
    tracker: ExperimentTracker | None = None,
    split: str = "blocks",
    val_videos: tuple[str, ...] = ("video2",),
    deterministic: bool = False,
    model_name: str = "effnet",
    run_dir: Path | None = None,
):
    checkpoint_dir = run_dir if run_dir is not None else training_dir(cfg, model_name, None, resume_from)
    logger.info("Run outputs: %s", checkpoint_dir)
    heatmaps = model_name == "dino"
    img_size = DINO_IMG_SIZE if heatmaps else cfg.img_size
    set_seed(cfg.seed, deterministic)
    labels = load_labels(cfg.labels_csv)
    train_labels, val_labels = make_splits(labels, split, cfg.val_split, cfg.block_size, val_videos, cfg.seed)
    logger.info("Split '%s': %d train / %d val rows (seed %d)", split, len(train_labels), len(val_labels), cfg.seed)

    train_labels = subsample_frames(train_labels, cfg.train_stride)
    val_labels = subsample_frames(val_labels, cfg.train_stride)
    logger.info("Frame stride %d: %d train / %d val rows retained",
                cfg.train_stride, len(train_labels), len(val_labels))

    train_paths, train_keypoints = build_frame_index(train_labels, cfg.data_dir)
    val_paths, val_keypoints = build_frame_index(val_labels, cfg.data_dir)

    # Training: augmented. Validation: plain resize + normalize, no augmentation.
    train_data = FKDataset(train_paths, train_keypoints, img_size,
                           transform_image=build_image_transforms(train=True),
                           combined_transform=CombinedTransform(img_size))
    val_data = FKDataset(val_paths, val_keypoints, img_size,
                         transform_image=build_image_transforms(train=False),
                         combined_transform=None)

    loader_args = dict(
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=cfg.device.type == "cuda",
        persistent_workers=cfg.num_workers > 0,
    )
    generator = torch.Generator().manual_seed(cfg.seed)  # reproducible shuffling and worker seeds
    train_loader = DataLoader(train_data, shuffle=True, generator=generator, **loader_args)
    val_loader = DataLoader(val_data, shuffle=False, **loader_args)

    if heatmaps:
        from mouse_keypoints.dino_v2 import DINOv2KeypointDetector

        model = DINOv2KeypointDetector(num_keypoints=train_keypoints.shape[1] // 2).to(cfg.device)
        optimizer = Adam(model.head.parameters(), lr=cfg.lr_regressor)
    else:
        model = EffNetKeypointRegressor(num_keypoints=cfg.num_keypoints, grad_from=cfg.grad_from_layer)
        optimizer = None
    coordinate_scale = cfg.img_size / img_size  # report errors in the same units for both models

    tracker = tracker or ExperimentTracker(enabled=False)
    trainer = Trainer(
        model, train_loader, val_loader, cfg.device,
        lr_features=cfg.lr_features, lr_regressor=cfg.lr_regressor,
        scheduler_patience=cfg.scheduler_patience, scheduler_factor=cfg.scheduler_factor,
        scheduler_threshold=cfg.scheduler_threshold, min_lr=cfg.min_lr,
        checkpoint_dir=checkpoint_dir, tracker=tracker, optimizer=optimizer,
        heatmaps=heatmaps, coordinate_scale=coordinate_scale,
        preview_every=cfg.preview_every, num_preview_images=cfg.num_preview_images,
        preview_dir=checkpoint_dir / "previews",
    )

    if resume_from:
        trainer.load_checkpoint(resume_from)
        logger.info("Resumed from %s at epoch %d", resume_from, trainer.start_epoch)

    logger.info("Model: %s | train/val samples: %d/%d | device: %s", model_name, len(train_data), len(val_data), cfg.device)
    try:
        train_loss, val_loss = trainer.fit(num_epochs, checkpoint_every=cfg.checkpoint_every)
        plot_loss_history(train_loss, val_loss, save_path=checkpoint_dir / "loss.png")
        logger.info("Best val RMSE: %.5f", min(val_loss))
        final_evaluation(model, val_labels, cfg, tracker, checkpoint_dir, img_size, heatmaps, coordinate_scale)
    finally:
        tracker.finish()


def _config_for_tracking(cfg: Config, num_epochs: int, model_name: str) -> dict:
    return {
        "model": model_name, "img_size": DINO_IMG_SIZE if model_name == "dino" else cfg.img_size,
        "batch_size": cfg.batch_size, "val_split": cfg.val_split,
        "train_stride": cfg.train_stride, "val_stride": cfg.train_stride,
        "num_keypoints": cfg.num_keypoints, "grad_from_layer": cfg.grad_from_layer,
        "lr_features": cfg.lr_features, "lr_regressor": cfg.lr_regressor,
        "epochs": num_epochs, "seed": cfg.seed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["effnet", "dino"], default="effnet")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--resume-from", type=str, default=None)
    parser.add_argument("--split", choices=["blocks", "video", "random"], default="blocks")
    parser.add_argument("--val-videos", nargs="+", default=["video2"], help="Videos held out when --split video")
    parser.add_argument("--block-size", type=int, default=None, help="Frames per held-out block (--split blocks)")
    parser.add_argument("--frame-stride", "--train-stride", dest="train_stride",
                        type=int, default=default_config.train_stride,
                        help="Use every nth labeled frame per video in both splits (default: %(default)s)")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader workers (0 on problem setups)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (default from config)")
    parser.add_argument("--deterministic", action="store_true", help="Deterministic cuDNN (reproducible, slower)")
    parser.add_argument("--preview-every", type=int, default=None, help="Epochs between image previews, 0 = off")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--log-file", help="Override the run's train.log path")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases tracking")
    parser.add_argument("--wandb-project", default="mouse-keypoints")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--run-name", help="Run folder name (default: timestamp for new runs)")
    parser.add_argument("--wandb-mode", default="online", choices=["online", "offline", "disabled"])
    args = parser.parse_args()
    if args.train_stride < 1:
        parser.error("--frame-stride must be at least 1")
    default_config.train_stride = args.train_stride

    try:
        run_dir = training_dir(default_config, args.model, args.run_name, args.resume_from)
    except FileExistsError:
        parser.error(f"Run {args.run_name!r} already exists for {args.model}. Choose another name or resume it.")
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    setup_logging(args.log_level, args.log_file or run_dir / "train.log")
    if args.block_size is not None:
        default_config.block_size = args.block_size
    if args.num_workers is not None:
        default_config.num_workers = args.num_workers
    if args.seed is not None:
        default_config.seed = args.seed
    if args.preview_every is not None:
        default_config.preview_every = args.preview_every
    tracker = ExperimentTracker(
        enabled=args.wandb,
        project=args.wandb_project,
        entity=args.wandb_entity,
        run_name=run_dir.name,
        mode=args.wandb_mode,
        config={**_config_for_tracking(default_config, args.epochs, args.model), "split": args.split,
                "val_videos": args.val_videos, "block_size": default_config.block_size},
    )
    main(num_epochs=args.epochs, resume_from=args.resume_from, tracker=tracker,
         split=args.split, val_videos=tuple(args.val_videos), deterministic=args.deterministic,
         model_name=args.model, run_dir=run_dir)
