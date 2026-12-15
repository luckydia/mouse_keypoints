"""Project-wide logging setup"""

from __future__ import annotations
import logging
import random
import sys
from typing import Any
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch

LOGGER_NAME = "mouse_keypoints"
_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(level: str | int = "INFO", log_file: str | Path | None = None) -> logging.Logger:
    """Configure the mouse_keypoints logger.
    """
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level if isinstance(level, int) else level.upper())
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(_FORMAT, _DATE_FORMAT)

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    logger.addHandler(console)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a child logger"""
    if not name or name == LOGGER_NAME:
        return logging.getLogger(LOGGER_NAME)
    if name.startswith(LOGGER_NAME + "."):
        return logging.getLogger(name)
    return logging.getLogger(f"{LOGGER_NAME}.{name}")


logger = get_logger(__name__)


class ExperimentTracker:
    def __init__(
        self,
        enabled: bool = False,
        project: str = "mouse-keypoints",
        run_name: str | None = None,
        config: dict[str, Any] | None = None,
        entity: str | None = None,
        mode: str = "online",          # "online" | "offline" | "disabled"
        tags: list[str] | None = None,
    ):
        self._run = None
        self._wandb = None
        self.enabled = False

        if not enabled or mode == "disabled":
            logger.info("W&B tracking disabled.")
            return

        try:
            import wandb
        except ImportError:
            logger.warning("wandb is not installed (pip install wandb); continuing without tracking.")
            return

        try:
            self._run = wandb.init(
                project=project,
                entity=entity,
                name=run_name,
                config=config or {},
                mode=mode,
                tags=tags,
            )
        except Exception as exc:
            logger.warning("Could not start W&B run (%s); continuing without tracking.", exc)
            return

        self._wandb = wandb
        self.enabled = True
        logger.info("W&B run started: %s", getattr(self._run, "url", None) or self._run.name)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        if self.enabled:
            self._wandb.log(metrics, step=step)

    def set_summary(self, **values: Any) -> None:
        if self.enabled:
            for key, value in values.items():
                self._run.summary[key] = value

    def log_image(self, key: str, path: str | Path, step: int | None = None, caption: str | None = None) -> None:
        """Log an image file (e.g. a keypoint preview) to the run."""
        if self.enabled:
            self._wandb.log({key: self._wandb.Image(str(path), caption=caption)}, step=step)

    def log_table(self, key: str, dataframe) -> None:
        """Log a pandas DataFrame as a W&B table."""
        if self.enabled:
            self._wandb.log({key: self._wandb.Table(dataframe=dataframe)})

    def log_checkpoint(self, path: str | Path, epoch: int, metadata: dict[str, Any] | None = None) -> None:
        """Upload a checkpoint file as a versioned W&B artifact."""
        if not self.enabled:
            return
        path = Path(path)
        artifact = self._wandb.Artifact(
            name=f"model-{self._run.id}", type="model", metadata={"epoch": epoch, **(metadata or {})}
        )
        artifact.add_file(str(path))
        self._run.log_artifact(artifact, aliases=[f"epoch-{epoch}", "latest"])

    def watch(self, model, log_freq: int = 100) -> None:
        if self.enabled:
            self._wandb.watch(model, log="gradients", log_freq=log_freq)

    def finish(self) -> None:
        if self.enabled:
            self._run.finish()
            self.enabled = False

    def __enter__(self) -> "ExperimentTracker":
        return self

    def __exit__(self, *exc) -> None:
        self.finish()


def show_image_grid(images: np.ndarray, keypoints_true: np.ndarray, n: int = 2, keypoints_pred: np.ndarray = None):
    """Show up to 4 sample images with their true (blue) and predicted (red) keypoints overlaid."""
    n = min(n, 4)
    rows, cols = (2, 2) if n == 4 else (1, 2)
    fig, ax = plt.subplots(nrows=rows, ncols=cols, figsize=(15, 15) if n == 4 else (10, 10))
    ax = np.atleast_2d(ax)
    positions = [(0, 0), (0, 1), (1, 0), (1, 1)]

    for i in range(n):
        r, c = positions[i]
        ax[r, c].imshow(images[i])
        true_k = keypoints_true[i]
        ax[r, c].scatter(true_k[0::2], true_k[1::2], s=30, c="b")
        if keypoints_pred is not None:
            pred_k = keypoints_pred[i]
            ax[r, c].scatter(pred_k[0::2], pred_k[1::2], marker="x", c="r")

    plt.show()


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed python, numpy and torch. deterministic=True also forces deterministic
    cuDNN kernels (reproducible but slower)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def heatmap_scale(heatmaps: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
    """(x, y) factors from image pixels to heatmap cells."""
    height, width = heatmaps.shape[-2:]
    img_height, img_width = images.shape[-2:]
    return heatmaps.new_tensor(((width - 1) / img_width, (height - 1) / img_height))


def heatmaps_to_coordinates(heatmaps: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
    """Peak of each (B, K, h, w) heatmap -> (B, 2K) x, y image pixels (x, y interleaved)."""
    width = heatmaps.shape[-1]
    peaks = heatmaps.flatten(2).argmax(dim=-1)
    coords = torch.stack((peaks % width, peaks // width), dim=-1)
    return (coords / heatmap_scale(heatmaps, images)).flatten(1)


def _draw_points(ax, keypoints, marker: str, color: str) -> None:
    kp = np.asarray(keypoints.detach().cpu() if isinstance(keypoints, torch.Tensor) else keypoints)
    xs, ys = kp[0::2], kp[1::2]
    valid = (xs >= 0) & (ys >= 0)  # -1 marks invalid/unlabelled points
    ax.scatter(xs[valid], ys[valid], s=14, marker=marker, c=color, linewidths=1)


def plot_keypoint_grid(images, keypoints_true, keypoints_pred=None, titles=None, cols: int = 4, save_path=None):
    """Grid of images with true (blue dots) and predicted (red crosses) keypoints.

    images: (N, 3, H, W) tensor as fed to the model (normalized, any device);
    it is un-normalized and converted to HWC for display.
    keypoints_*: (N, 2K) in the same pixel space as the images, -1 = invalid.
    Returns the figure, or, if save_path is given, saves it, closes it and returns the path.
    """
    from mouse_keypoints.transforms import denormalize

    n = len(images)
    cols = max(1, min(cols, n))
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows), squeeze=False)
    for i, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if i >= n:
            continue
        img = denormalize(images[i].detach().cpu()).clamp(0, 1).permute(1, 2, 0).numpy()
        ax.imshow(img)
        _draw_points(ax, keypoints_true[i], "o", "tab:blue")
        if keypoints_pred is not None:
            _draw_points(ax, keypoints_pred[i], "x", "tab:red")
        if titles is not None:
            ax.set_title(titles[i], fontsize=8)
    fig.tight_layout()

    if save_path is None:
        return fig
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=110)
    plt.close(fig)
    return save_path


def plot_loss_history(train_loss_history: list[float], val_loss_history: list[float], save_path=None, show: bool = False):
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(train_loss_history, "bo-", label="train loss")
    ax.plot(val_loss_history, "ro-", label="validation loss")
    ax.set_xlabel("Epochs")
    ax.set_ylabel("Loss (RMSE, resized px)")
    ax.legend()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=110)
    if show:
        plt.show()
    plt.close(fig)


def plot_keypoint_errors(per_keypoint, save_path) -> Path:
    """Horizontal bar chart of mean pixel error per keypoint (worst on top)."""
    df = per_keypoint.sort_values("mean_px")
    fig, ax = plt.subplots(figsize=(7, max(4, 0.25 * len(df))))
    ax.barh(df["keypoint"], df["mean_px"])
    ax.set_xlabel("Mean error (original-image pixels)")
    fig.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=110)
    plt.close(fig)
    return save_path
