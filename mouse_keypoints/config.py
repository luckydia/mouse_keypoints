"""
Configuration for the mouse facial-keypoint project.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
import torch


DINO_IMG_SIZE = 224  # DINOv2 uses 14px patches, so 224 gives a 16x16 grid


@dataclass
class Config:
    # --- filesystem layout  ---
    project_root: Path = Path(".")
    data_dir: Path = field(init=False)
    outputs_dir: Path = field(init=False)
    labels_csv: Path = field(init=False)
    predictions_csv: Path = field(init=False)

    # --- image / training hyperparameters ---
    img_size: int = 224
    batch_size: int = 64
    val_split: float = 0.2
    train_stride: int = 3           # keep every nth labeled frame per video in each split
    block_size: int = 500            # frames per block when splitting validation by time blocks
    seed: int = 42
    num_workers: int = 4             # DataLoader workers reading frames from disk (0 = main process)
    num_keypoints: int = 76          # 38 (x, y) keypoint pairs -- adjust to your DLC export
    grad_from_layer: int = 3         # EfficientNet feature blocks below this index are frozen
    likelihood_threshold: float = 0.79

    # --- optimizer ---
    lr_features: float = 2e-4
    lr_regressor: float = 5e-4
    scheduler_patience: int = 4
    scheduler_factor: float = 0.5
    scheduler_threshold: float = 0.03
    min_lr: float = 1e-5

    # --- checkpointing ---
    checkpoint_every: int = 5

    # --- image previews ---
    preview_every: int = 5           # epochs between previews, 0 = off
    num_preview_images: int = 8

    device: torch.device = field(
        default_factory=lambda: torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    def __post_init__(self) -> None:
        self.project_root = Path(self.project_root)
        self.data_dir = self.project_root / "data"
        self.outputs_dir = self.project_root / "outputs"
        self.labels_csv = self.project_root / "labels.csv"
        self.predictions_csv = self.project_root / "predictions.csv"

    def run_dir(self, model_name: str, run_name: str) -> Path:
        name = PureWindowsPath(run_name)
        if name.name != run_name or run_name in ("", ".", "..") or name.is_reserved() \
                or any(char in run_name for char in r'<>:"/\|?*') or run_name.endswith((".", " ")):
            raise ValueError(f"Run name must be a single valid folder name: {run_name!r}")
        return self.outputs_dir / model_name / run_name


default_config = Config()
