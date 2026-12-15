"""CLI: evaluate a checkpoint in original-image pixels (overall, per keypoint, per video).

Use the same --split / --val-videos / --block-size / --seed as in training so the
evaluation set is exactly the held-out data. For a true held-out-video test, train
with ``--split video --val-videos video2`` and evaluate with the same flags.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from mouse_keypoints.config import DINO_IMG_SIZE, default_config
from mouse_keypoints.data import keypoint_names, load_labels, make_splits
from mouse_keypoints.effnet import EffNetKeypointRegressor
from mouse_keypoints.inference import evaluate_labels, save_evaluation
from mouse_keypoints.utils import get_logger, setup_logging

logger = get_logger(__name__)


def main(args) -> None:
    cfg = default_config
    if args.block_size is not None:
        cfg.block_size = args.block_size
    if args.seed is not None:
        cfg.seed = args.seed

    labels = load_labels(cfg.labels_csv)
    _, val_labels = make_splits(labels, args.split, cfg.val_split, cfg.block_size, tuple(args.val_videos), cfg.seed)
    logger.info("Evaluating %d rows (split '%s')", len(val_labels), args.split)

    heatmaps = args.model == "dino"
    img_size = DINO_IMG_SIZE if heatmaps else cfg.img_size
    if heatmaps:
        from mouse_keypoints.dino_v2 import DINOv2KeypointDetector

        model = DINOv2KeypointDetector(num_keypoints=len(keypoint_names(labels))).to(cfg.device)
    else:
        model = EffNetKeypointRegressor(num_keypoints=cfg.num_keypoints, pretrained=False).to(cfg.device)
    if args.run_name is not None:
        checkpoint_dir = cfg.run_dir(args.model, args.run_name)
    else:
        checkpoint_dir = cfg.outputs_dir / ("dino" if heatmaps else "")
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else checkpoint_dir / "model_best.pth"
    checkpoint = torch.load(checkpoint_path, map_location=cfg.device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    results = evaluate_labels(model, val_labels, cfg.data_dir, img_size, cfg.device,
                              cfg.batch_size, args.num_workers if args.num_workers is not None else cfg.num_workers,
                              heatmaps=heatmaps, rmse_scale=cfg.img_size / img_size)
    out_dir = Path(args.out) if args.out else checkpoint_path.parent / "eval"
    save_evaluation(results, out_dir)

    overall = results["overall"]
    logger.info("Mean error %.2f px | median %.2f px | p90 %.2f px | PCK@5px %.1f%% | PCK@10px %.1f%%",
                overall["mean_px"], overall["median_px"], overall["p90_px"],
                100 * overall["pck@5px"], 100 * overall["pck@10px"])
    logger.info("Per video:\n%s", results["per_video"].to_string(index=False))
    worst = results["per_keypoint"].sort_values("mean_px", ascending=False).head(5)
    logger.info("Worst keypoints:\n%s", worst[["keypoint", "mean_px", "median_px"]].to_string(index=False))
    logger.info("Files written to %s", out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["effnet", "dino"], default="effnet")
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--checkpoint", help="Path to a checkpoint file")
    checkpoint.add_argument("--run-name", help="Evaluate model_best.pth from a named training run")
    parser.add_argument("--split", choices=["blocks", "video", "random"], default="blocks")
    parser.add_argument("--val-videos", nargs="+", default=["video2"])
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--out", default=None, help="Default: an eval/ folder next to the checkpoint")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()
    setup_logging(args.log_level)
    main(args)
