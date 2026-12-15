"""
CLI: extract video frames and build the merged, likelihood-filtered labels used for training.

Edit ``VIDEO_SOURCES`` below (one entry per video: video file, DeepLabCut
CSV, and the bodypart whose likelihood decides which frames to keep), then run:

    python -m mouse_keypoints.scripts.prepare_data
"""
from __future__ import annotations

from mouse_keypoints.config import default_config
from mouse_keypoints.data import (
    build_labels,
    filter_by_likelihood,
    load_dlc_csv,
    save_labels,
    split_coords_and_likelihood,
    tag_video,
)
from mouse_keypoints.data import extract_frames
from mouse_keypoints.utils import get_logger, setup_logging

logger = get_logger(__name__)

VIDEO_SOURCES = [
    dict(video_key="video1", video_path="video/mouse1.avi",
         dlc_csv="dlc/mouse1DLC_Resnet50_Mouseface_1_2May21shuffle1_snapshot_600.csv",
         reference_bodypart="whisker4"),
    dict(video_key="video2", video_path="video/mouse2.avi",
         dlc_csv="dlc/mouse2DLC_Resnet50_Mouseface_1_2May21shuffle1_snapshot_600.csv",
         reference_bodypart="mouth6"),
]


def main(cfg=default_config, sources=VIDEO_SOURCES):
    if not sources:
        raise SystemExit(
            "VIDEO_SOURCES is empty"
        )

    tagged_frames = []
    for src in sources:
        logger.info("Extracting frames for %s...", src["video_key"])
        extract_frames(src["video_path"], cfg.data_dir / src["video_key"])

        raw = load_dlc_csv(src["dlc_csv"])
        coords, likelihood = split_coords_and_likelihood(raw)
        coords = filter_by_likelihood(coords, likelihood, src["reference_bodypart"], cfg.likelihood_threshold)
        coords = tag_video(coords, src["video_key"])
        tagged_frames.append(coords)

    labels = build_labels(tagged_frames)
    save_labels(labels, cfg.labels_csv)
    logger.info("Wrote %d labelled frames to %s", len(labels), cfg.labels_csv)


if __name__ == "__main__":
    setup_logging()
    main()
