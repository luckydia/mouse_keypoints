"""
Inference on new frames.

Replaces cells 51, 60-66.
"""
from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import warnings
from torch.utils.data import DataLoader
from mouse_keypoints.data import FKDataset, build_frame_index, keypoint_names, parse_ids
from mouse_keypoints.transforms import build_image_transforms
from mouse_keypoints.utils import heatmaps_to_coordinates, plot_keypoint_errors

ID_COLUMN = "bodyparts_coords"


def predict_single_image(
    model: nn.Module,
    image_path: str | Path,
    img_size: int,
    device: torch.device,
    transform,
) -> np.ndarray:
    """
    Run the model on one frame and return keypoints in the original
    image's pixel coordinates, shape (num_keypoints * 2,)
    """
    model.eval()
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise FileNotFoundError(f"Could not read frame: {image_path}")
    orig_h, orig_w = frame.shape[:2]

    # RGB uint8, same preprocessing as FKDataset; the transform rescales and normalizes
    image = cv2.cvtColor(cv2.resize(frame, (img_size, img_size)), cv2.COLOR_BGR2RGB)

    with torch.no_grad():
        tensor = transform(image).unsqueeze(0).to(device)
        output = model(tensor)

    keypoints = output.cpu().numpy().reshape(-1, 2)
    keypoints[:, 0] *= orig_w / img_size
    keypoints[:, 1] *= orig_h / img_size
    return keypoints.reshape(-1)


def predict_video(
    model: nn.Module,
    frame_dir: str | Path,
    frame_ids: list[str],
    img_size: int,
    device: torch.device,
    transform,
    keypoint_columns: list[str],
) -> pd.DataFrame:
    """Predict keypoints for a list of frame ids living in frame_dir, returning a dataframe """
    frame_dir = Path(frame_dir)
    rows = []
    for frame_id in frame_ids:
        keypoints = predict_single_image(model, frame_dir / f"{frame_id}.jpg", img_size, device, transform)
        rows.append(keypoints)

    df = pd.DataFrame(rows, columns=keypoint_columns)
    df.insert(0, ID_COLUMN, frame_ids)
    return df


def save_predictions(predictions: pd.DataFrame, path: str | Path) -> None:
    predictions.to_csv(path, index=False)


# --------------------------------------------------------------------------
# Evaluation: pixel error overall, per keypoint and per video
# --------------------------------------------------------------------------
@torch.no_grad()
def collect_errors(model: nn.Module, loader: DataLoader, device: torch.device, img_size: int, heatmaps: bool = False):
    """Run the model over ``loader`` (a dataset built with return_meta=True).

    Returns (errors, rmse_resized): errors is (N, K) Euclidean distances in
    *original-image* pixels, NaN where the keypoint is unlabelled/invalid;
    rmse_resized is the coordinate RMSE in resized pixels, i.e. the same units
    as the training loss. heatmaps=True decodes heatmap models (e.g. DINOv2) to coordinates.
    """
    model.eval()
    errors, sq_sum, n_coords = [], 0.0, 0
    for images, keypoints, meta in loader:
        images = images.to(device)
        outputs = model(images)
        preds = (heatmaps_to_coordinates(outputs, images) if heatmaps else outputs).float().cpu()
        valid = keypoints != -1
        diff = preds - keypoints
        sq_sum += float((diff[valid] ** 2).sum())
        n_coords += int(valid.sum())

        batch = preds.shape[0]
        scale = (meta / img_size).reshape(batch, 1, 2)            # original px per resized px, (x, y)
        dist = torch.sqrt(((diff.reshape(batch, -1, 2) * scale) ** 2).sum(-1))
        dist[~valid.reshape(batch, -1, 2).all(-1)] = float("nan")
        errors.append(dist.numpy())
    return np.concatenate(errors), (sq_sum / max(n_coords, 1)) ** 0.5


def _error_stats(errors: np.ndarray, thresholds, axis=None) -> dict:
    valid = ~np.isnan(errors)
    count = valid.sum(axis=axis)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices just give NaN
        stats = {
            "mean_px": np.nanmean(errors, axis=axis),
            "median_px": np.nanmedian(errors, axis=axis),
            "p90_px": np.nanpercentile(errors, 90, axis=axis),
        }
        for t in thresholds:  # PCK: share of points within t pixels of the label
            stats[f"pck@{t:g}px"] = ((errors <= t) & valid).sum(axis=axis) / np.maximum(count, 1)
    stats["n"] = count
    return stats


def summarize_errors(errors: np.ndarray, names, thresholds=(5.0, 10.0), rmse_resized: float = float("nan")):
    """Turn an (N, K) error matrix into (overall metrics dict, per-keypoint DataFrame)."""
    overall = {k: float(v) for k, v in _error_stats(errors, thresholds).items()}
    overall["n_points"] = int(overall.pop("n"))
    overall["rmse_resized_px"] = float(rmse_resized)
    overall["n_frames"] = int(errors.shape[0])
    per_keypoint = pd.DataFrame({"keypoint": list(names), **_error_stats(errors, thresholds, axis=0)})
    return overall, per_keypoint


def per_video_table(errors: np.ndarray, videos: pd.Series, thresholds=(5.0, 10.0)) -> pd.DataFrame:
    rows = []
    for video in sorted(videos.unique()):
        mask = (videos == video).to_numpy()
        stats = _error_stats(errors[mask], thresholds)
        stats.pop("n")
        rows.append({"video": video, "n_frames": int(mask.sum()), **{k: float(v) for k, v in stats.items()}})
    return pd.DataFrame(rows)


def evaluate_labels(
    model: nn.Module,
    labels: pd.DataFrame,
    data_dir: str | Path,
    img_size: int,
    device: torch.device,
    batch_size: int = 64,
    num_workers: int = 0,
    thresholds=(5.0, 10.0),
    heatmaps: bool = False,
    rmse_scale: float = 1.0,
) -> dict:
    """Evaluate ``model`` on every row of ``labels`` (no augmentation).

    heatmaps: the model outputs keypoint heatmaps (DINOv2). rmse_scale converts the
    RMSE to the units used in the training logs (see Trainer's coordinate_scale).

    Returns {"overall": dict, "per_keypoint": DataFrame, "per_video": DataFrame, "errors": ndarray}.
    Rows keep their order, so errors[i] belongs to labels.iloc[i].
    """
    paths, keypoints = build_frame_index(labels, data_dir)
    dataset = FKDataset(paths, keypoints, img_size, transform_image=build_image_transforms(train=False),
                        combined_transform=None, return_meta=True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=device.type == "cuda")
    errors, rmse_resized = collect_errors(model, loader, device, img_size, heatmaps)
    rmse_resized *= rmse_scale
    overall, per_keypoint = summarize_errors(errors, keypoint_names(labels), thresholds, rmse_resized)
    _, videos = parse_ids(labels)
    return {
        "overall": overall,
        "per_keypoint": per_keypoint,
        "per_video": per_video_table(errors, videos, thresholds),
        "errors": errors,
    }


def save_evaluation(results: dict, out_dir: str | Path) -> dict[str, Path]:
    """Write overall/per-keypoint/per-video CSVs and a per-keypoint error plot."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "overall": out_dir / "overall.csv",
        "per_keypoint": out_dir / "per_keypoint.csv",
        "per_video": out_dir / "per_video.csv",
    }
    pd.Series(results["overall"]).to_csv(paths["overall"], header=["value"])
    results["per_keypoint"].to_csv(paths["per_keypoint"], index=False)
    results["per_video"].to_csv(paths["per_video"], index=False)
    paths["plot"] = plot_keypoint_errors(results["per_keypoint"], out_dir / "per_keypoint_error.png")
    return paths
