"""
Turn raw DeepLabCut export CSVs into a single, clean labels.csv.
Video -> frame extraction.
Loading labelled images + keypoints into arrays, and the PyTorch Dataset
classes used for training/validation.
"""

from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

cv2.setNumThreads(0)  # DataLoader workers parallelize; avoid OpenCV thread oversubscription

ID_COLUMN = "bodyparts_coords"


def load_dlc_csv(csv_path: str | Path) -> pd.DataFrame:
    """
    Load a raw DeepLabCut export and collapse its two-row header into single column names plus frame id.
    """
    df = pd.read_csv(csv_path)
    df.columns = df.iloc[0] + "_" + df.iloc[1]
    df = df.iloc[2:].reset_index(drop=True)
    df = df.rename(columns={df.columns[0]: ID_COLUMN})
    return df


def split_coords_and_likelihood(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split a loaded DLC dataframe into (x/y coordinate columns, likelihood columns).
    """
    likelihood_cols = [c for c in df.columns if c.endswith("_likelihood")]
    coord_cols = [c for c in df.columns if c not in likelihood_cols and c != ID_COLUMN]
    ids = df[ID_COLUMN].astype(float).astype(int)
    coords = df[coord_cols].astype(float).copy()
    coords.insert(0, ID_COLUMN, ids)
    likelihood = df[likelihood_cols].astype(float).copy()
    likelihood.insert(0, ID_COLUMN, ids)

    return coords, likelihood


def filter_by_likelihood(
    coords: pd.DataFrame,
    likelihood: pd.DataFrame,
    reference_bodypart: str,
    threshold: float = 0.79,
) -> pd.DataFrame:
    """
    Keep only the frames where _likelihood clears threshold
    """
    ref_col = f"{reference_bodypart}_likelihood"
    if ref_col not in likelihood.columns:
        raise KeyError(f"{ref_col!r} not found; available: {list(likelihood.columns)}")

    keep_ids = likelihood.loc[likelihood[ref_col] >= threshold, ID_COLUMN]
    return coords[coords[ID_COLUMN].isin(keep_ids)].reset_index(drop=True)


def tag_video(coords: pd.DataFrame, video_key: str) -> pd.DataFrame:
    """Suffix the id column """
    coords = coords.copy()
    coords[ID_COLUMN] = coords[ID_COLUMN].astype(str) + f"_{video_key}"
    return coords


def build_labels(video_frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate the per-video, already-filtered-and-tagged coordinate
    dataframes into the single labels table used for training."""
    labels = pd.concat(video_frames, ignore_index=True)
    return labels


def save_labels(labels: pd.DataFrame, path: str | Path) -> None:
    labels.to_csv(path, index=False)


def load_labels(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def extract_frames(video_path: str | Path, output_dir: str | Path, image_ext: str = "jpg") -> int:
    """Extract every frame of video_path into output_dir.

    Returns the number of frames written
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    existing = list(output_dir.glob(f"*.{image_ext}"))
    if existing:
        return len(existing)

    vidcap = cv2.VideoCapture(str(video_path))
    if not vidcap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    count = 0
    success, image = vidcap.read()
    while success:
        cv2.imwrite(str(output_dir / f"{count}.{image_ext}"), image)
        success, image = vidcap.read()
        count += 1
    vidcap.release()
    return count


def extract_all(video_paths: dict[str, str | Path], data_dir: str | Path, image_ext: str = "jpg") -> dict[str, int]:
    """
    Extract frames for several videos at once.
    """
    data_dir = Path(data_dir)
    counts = {}
    for key, path in video_paths.items():
        counts[key] = extract_frames(path, data_dir / key, image_ext=image_ext)
    return counts


def suffix_frame_filenames(frame_dir: str | Path, suffix: str, image_ext: str = "jpg") -> None:
    frame_dir = Path(frame_dir)
    for f in frame_dir.glob(f"*.{image_ext}"):
        if f.stem.endswith(f"_{suffix}"):
            continue
        f.rename(frame_dir / f"{f.stem}_{suffix}{f.suffix}")


def train_val_split(labels: pd.DataFrame, val_fraction: float = 0.2, shuffle: bool = True, seed: int = 42):
    """Random row-wise split. Neighbouring frames are near-duplicates, so this
    leaks training frames into validation; prefer split_by_blocks/split_by_video."""
    if shuffle:
        labels = labels.sample(frac=1, random_state=seed).reset_index(drop=True)
    val_len = int(len(labels) * val_fraction)
    train_len = len(labels) - val_len
    return labels.iloc[:train_len].reset_index(drop=True), labels.iloc[train_len:].reset_index(drop=True)


def parse_ids(labels: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Split ids like '51214_video1' into (frame number as int, video key)."""
    parts = labels[ID_COLUMN].astype(str).str.rsplit("_", n=1, expand=True)
    return parts[0].astype(int), parts[1]


def split_by_video(labels: pd.DataFrame, val_videos) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out whole videos for validation (strictest test of generalization)."""
    _, video = parse_ids(labels)
    is_val = video.isin(list(val_videos)).to_numpy()
    if not is_val.any():
        raise ValueError(f"No rows for validation videos {list(val_videos)}; available: {sorted(video.unique())}")
    if is_val.all():
        raise ValueError("All rows belong to the validation videos; nothing left to train on.")
    return labels[~is_val].reset_index(drop=True), labels[is_val].reset_index(drop=True)


def split_by_blocks(
    labels: pd.DataFrame, val_fraction: float = 0.2, block_size: int = 500, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out contiguous blocks of ``block_size`` frame numbers (per video).

    Whole blocks go to validation, so near-identical neighbouring frames stay
    on the same side of the split. Only the frames right at a block edge can
    still resemble their neighbours in the other set.
    """
    frame, video = parse_ids(labels)
    block_id = video + "_" + (frame // block_size).astype(str)
    blocks = np.sort(block_id.unique())
    if len(blocks) < 2:
        raise ValueError(f"Need at least 2 blocks to split, got {len(blocks)}; lower block_size.")

    n_val = min(max(1, int(round(len(blocks) * val_fraction))), len(blocks) - 1)
    val_blocks = np.random.default_rng(seed).choice(blocks, size=n_val, replace=False)
    is_val = block_id.isin(val_blocks).to_numpy()
    return labels[~is_val].reset_index(drop=True), labels[is_val].reset_index(drop=True)


def keypoint_columns(labels: pd.DataFrame) -> list[str]:
    """Coordinate columns in order, checked to be interleaved x, y, x, y ...
    (the whole pipeline relies on keypoints[0::2] being x and [1::2] being y)."""
    cols = [c for c in labels.columns if c.endswith(("_x", "_y"))]
    xs, ys = cols[0::2], cols[1::2]
    if len(cols) % 2 or any(not c.endswith("_x") for c in xs) or any(not c.endswith("_y") for c in ys) \
            or [c[:-2] for c in xs] != [c[:-2] for c in ys]:
        raise ValueError("Label columns must be interleaved pairs like nose_x, nose_y, ear_x, ear_y, ...")
    return cols


def keypoint_names(labels: pd.DataFrame) -> list[str]:
    """One name per keypoint, e.g. ['eye1', 'eye2', ...]."""
    return [c[:-2] for c in keypoint_columns(labels)[0::2]]


def make_splits(
    labels: pd.DataFrame,
    split: str = "blocks",
    val_fraction: float = 0.2,
    block_size: int = 500,
    val_videos=("video2",),
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Single entry point used by training and evaluation so both see the same split."""
    if split == "video":
        return split_by_video(labels, val_videos)
    if split == "blocks":
        return split_by_blocks(labels, val_fraction, block_size, seed)
    if split == "random":  # leaky: for comparison only
        return train_val_split(labels, val_fraction, seed=seed)
    raise ValueError(f"Unknown split '{split}' (use blocks, video or random)")


def subsample_frames(labels: pd.DataFrame, stride: int) -> pd.DataFrame:
    """Keep every nth labeled frame of each video, in frame-number order."""
    if stride < 1:
        raise ValueError("Frame stride must be at least 1")
    if stride == 1:
        return labels

    frame, video = parse_ids(labels)
    frame_order = frame.groupby(video).rank(method="first")
    return labels.loc[(frame_order - 1) % stride == 0].reset_index(drop=True)


def build_frame_index(labels: pd.DataFrame, data_dir: str | Path) -> tuple[list[str], np.ndarray]:
    """Map each label row to its frame file and keypoint row, without loading images.

    Returns (frame_paths, keypoints) where keypoints are in original image
    pixels (float32, x/y interleaved). Raises early if any referenced frame is
    missing, instead of failing hours into training.
    """
    data_dir = Path(data_dir)
    frame, video = parse_ids(labels)

    missing: list[str] = []
    for key in video.unique():
        folder = data_dir / key
        if not folder.is_dir():
            raise FileNotFoundError(f"Frame folder not found: {folder}")
        existing = {entry.name for entry in folder.iterdir()}
        missing += [str(folder / f"{n}.jpg") for n in frame[video == key] if f"{n}.jpg" not in existing]
    if missing:
        raise FileNotFoundError(f"{len(missing)} frames listed in labels are missing, e.g. {missing[:3]}")

    paths = [str(data_dir / v / f"{n}.jpg") for n, v in zip(frame, video)]
    keypoints = labels[keypoint_columns(labels)].to_numpy(dtype="float32")
    return paths, keypoints


class FKDataset(Dataset):
    """Lazy dataset: reads one frame from disk per item, so RAM use stays tiny.

    Returns CPU tensors (image CHW float, keypoints in resized-image pixels with
    -1 for invalid points); the training loop moves batches to the device. That
    keeps the dataset usable with DataLoader(num_workers > 0).

    ``transform_image`` takes an RGB uint8 HWC array (e.g. build_image_transforms).
    ``combined_transform`` is the geometric image+keypoint augmentation; pass
    None for validation/test so evaluation is deterministic.
    """

    def __init__(self, frame_paths, keypoints, img_size, transform_image, combined_transform=None, return_meta=False):
        self.frame_paths = list(frame_paths)
        self.keypoints = keypoints
        self.img_size = img_size
        self.transform_image = transform_image
        self.combined_transform = combined_transform
        self.return_meta = return_meta  # also return the original (width, height), for pixel-error evaluation

    def __len__(self):
        return len(self.frame_paths)

    def __getitem__(self, idx):
        path = self.frame_paths[idx]
        frame = cv2.imread(path)
        if frame is None:
            raise FileNotFoundError(f"Could not read frame: {path}")
        orig_h, orig_w = frame.shape[:2]
        size = self.img_size
        image = cv2.cvtColor(cv2.resize(frame, (size, size)), cv2.COLOR_BGR2RGB)

        keypoints = self.keypoints[idx].copy()
        invalid = np.isnan(keypoints)
        keypoints[invalid] = 0
        keypoints[0::2] *= size / orig_w
        keypoints[1::2] *= size / orig_h

        image = self.transform_image(image)
        if self.combined_transform is not None:
            image, keypoints = self.combined_transform(image, keypoints)

        keypoints[(keypoints < 0) | (keypoints > size)] = -1
        keypoints[invalid] = -1
        keypoints = torch.from_numpy(np.asarray(keypoints, dtype="float32"))
        if self.return_meta:
            return image, keypoints, torch.tensor([orig_w, orig_h], dtype=torch.float32)
        return image, keypoints
