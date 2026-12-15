"""CLI: load a checkpoint, predict keypoints for a whole video's frames,
save predictions.csv, and score against known labels."""

from __future__ import annotations
import argparse
import torch
from sklearn.metrics import mean_squared_error

from mouse_keypoints.config import Config, default_config
from mouse_keypoints.data import ID_COLUMN, load_labels
from mouse_keypoints.transforms import build_image_transforms
from mouse_keypoints.inference import predict_video, save_predictions
from mouse_keypoints.effnet import EffNetKeypointRegressor
from mouse_keypoints.utils import get_logger, setup_logging

logger = get_logger(__name__)


def main(cfg: Config, checkpoint_path: str, video_key: str, frame_ids: list[str]):
    labels = load_labels(cfg.labels_csv)
    keypoint_columns = [c for c in labels.columns if c.endswith(("_x", "_y"))]

    model = EffNetKeypointRegressor(num_keypoints=cfg.num_keypoints).to(cfg.device)
    checkpoint = torch.load(checkpoint_path, map_location=cfg.device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    transform = build_image_transforms(train=False)
    predictions = predict_video(
        model, cfg.data_dir / video_key, frame_ids, cfg.img_size, cfg.device, transform, keypoint_columns
    )
    save_predictions(predictions, cfg.predictions_csv)
    logger.info("Wrote %d predictions to %s", len(predictions), cfg.predictions_csv)

    # Score against ground truth, if available for these frame ids.
    tagged_ids = [f"{fid}_{video_key}" for fid in frame_ids]
    matching = labels[labels[ID_COLUMN].isin(tagged_ids)]
    if len(matching):
        merged_pred = predictions.set_index(predictions[ID_COLUMN].astype(str) + f"_{video_key}")
        common_ids = matching[ID_COLUMN]
        y_true = matching.set_index(ID_COLUMN).loc[common_ids, keypoint_columns].values
        y_pred = merged_pred.loc[common_ids, keypoint_columns].values
        logger.info("MSE vs ground truth: %.5f", mean_squared_error(y_true, y_pred))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--video-key", required=True)
    parser.add_argument("--frame-ids", nargs="+", required=True)
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args()
    setup_logging(args.log_level, args.log_file)
    main(default_config, args.checkpoint, args.video_key, args.frame_ids)
