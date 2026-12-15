"""
Training loop, wrapped in a Trainer class
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from mouse_keypoints.utils import (
    ExperimentTracker,
    get_logger,
    heatmap_scale,
    heatmaps_to_coordinates,
    plot_keypoint_grid,
)

logger = get_logger(__name__)


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        lr_features: float = 2e-4,
        lr_regressor: float = 5e-4,
        scheduler_patience: int = 4,
        scheduler_factor: float = 0.5,
        scheduler_threshold: float = 0.03,
        min_lr: float = 1e-5,
        checkpoint_dir: str | Path = "outputs",
        tracker: ExperimentTracker | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        heatmaps: bool = False,
        coordinate_scale: float = 1.0,
        preview_every: int = 5,
        num_preview_images: int = 8,
        preview_dir: str | Path | None = None,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.tracker = tracker or ExperimentTracker(enabled=False)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.preview_every = preview_every
        self.num_preview_images = num_preview_images
        self.preview_dir = Path(preview_dir) if preview_dir else self.checkpoint_dir / "previews"

        if optimizer is None:
            optimizer = torch.optim.Adam([
                {"params": self.model.effnet.features.parameters(), "lr": lr_features},
                {"params": self.model.regressor.parameters(), "lr": lr_regressor},
            ])
        self.optimizer = optimizer
        self.heatmaps = heatmaps
        self.coordinate_scale = coordinate_scale
        self.criterion = nn.MSELoss(reduction="sum")
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            patience=scheduler_patience,
            factor=scheduler_factor,
            threshold=scheduler_threshold,
            min_lr=min_lr,
        )

        self.train_loss_history: list[float] = []
        self.val_loss_history: list[float] = []
        self.start_epoch = 0
        self.best_val = float("inf")
        self._last_lrs: dict[str, float] = {}
        self._preview_batch = None       # fixed validation images, so epochs are comparable
        self._last_train_batch = None    # (augmented images, labels, predictions) of the last train batch

    def _coordinate_mask(self, labels: torch.Tensor) -> torch.Tensor:
        mask = labels != -1
        if self.heatmaps:
            mask = mask.reshape(labels.shape[0], -1, 2).all(dim=-1).repeat_interleave(2, dim=-1)
        return mask

    _heatmap_scale = staticmethod(heatmap_scale)

    def _coordinate_predictions(self, preds: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
        """Model output -> (B, 2K) image coordinates (heatmap models are decoded by peak)."""
        return heatmaps_to_coordinates(preds, images) if self.heatmaps else preds

    def _heatmap_loss(
        self, preds: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor, images: torch.Tensor
    ) -> torch.Tensor:
        valid = mask[:, ::2]
        centers = labels.reshape(labels.shape[0], -1, 2)[valid] * self._heatmap_scale(preds, images)
        height, width = preds.shape[-2:]
        x = torch.arange(width, device=preds.device) - centers[:, 0, None]
        y = torch.arange(height, device=preds.device) - centers[:, 1, None]
        sigma = 1.5
        targets = torch.exp(-(x[:, None, :].square() + y[:, :, None].square()) / (2 * sigma**2))
        return nn.functional.mse_loss(preds[valid], targets)

    def _validate(self) -> float:
        self.model.eval()
        num_examples, val_losses = 0, []
        with torch.no_grad():
            for val_images, val_labels in self.val_loader:
                val_images = val_images.to(self.device, non_blocking=True)
                val_labels = val_labels.to(self.device, non_blocking=True)
                val_preds = self._coordinate_predictions(self.model(val_images), val_images)
                mask = self._coordinate_mask(val_labels)
                val_loss = self.criterion(val_preds[mask], val_labels[mask])
                num_examples += mask.sum().item()
                val_losses.append(val_loss.item())
        self.model.train()
        if not num_examples:
            raise ValueError("Validation split has no valid landmark coordinates")
        return (sum(val_losses) / num_examples) ** 0.5 * self.coordinate_scale

    def train_one_epoch(self) -> tuple[float, float]:
        """Train for one epoch, then validate, so the returned val loss belongs to
        the weights this epoch just produced."""
        self.model.train()
        num_examples, losses = 0, []
        last = None
        for images, labels in tqdm(self.train_loader):
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            mask = self._coordinate_mask(labels)
            count = mask.sum().item()
            if not count:
                continue

            self.optimizer.zero_grad()
            preds = self.model(images)
            coords = self._coordinate_predictions(preds, images)
            squared_error = self.criterion(coords[mask], labels[mask])
            loss = self._heatmap_loss(preds, labels, mask, images) if self.heatmaps else squared_error
            num_examples += count
            losses.append(squared_error.item())
            loss.backward()
            self.optimizer.step()
            last = (images, labels, coords.detach(), mask)

        if last is not None:
            images, labels, coords, mask = last
            k = self.num_preview_images
            self._last_train_batch = (
                images[:k].detach().cpu(), labels[:k].cpu(), coords[:k].masked_fill(~mask[:k], -1).cpu()
            )

        if not num_examples:
            raise ValueError("Training split has no valid landmark coordinates")
        train_loss_epoch = (sum(losses) / num_examples) ** 0.5 * self.coordinate_scale
        val_loss_epoch = self._validate()
        logger.info("train RMSE=%.5f | val RMSE=%.5f", train_loss_epoch, val_loss_epoch)

        self.scheduler.step(val_loss_epoch)
        lr_names = ("head",) if self.heatmaps else ("features", "regressor")
        self._last_lrs = {name: group["lr"] for name, group in zip(lr_names, self.optimizer.param_groups)}
        logger.info(" | ".join(f"lr {name}={lr:.2e}" for name, lr in self._last_lrs.items()))

        return train_loss_epoch, val_loss_epoch

    def _get_preview_batch(self):
        """A fixed, evenly spaced sample of validation images (no augmentation)."""
        if self._preview_batch is None:
            dataset = self.val_loader.dataset
            n = min(self.num_preview_images, len(dataset))
            idx = np.linspace(0, len(dataset) - 1, n).astype(int)
            items = [dataset[int(i)] for i in idx]
            self._preview_batch = (torch.stack([it[0] for it in items]), torch.stack([it[1] for it in items]))
        return self._preview_batch

    def _log_previews(self, epoch: int) -> None:
        """Save keypoint overlays to disk and log them to W&B.

        val: fixed validation images with true (blue) and predicted (red) keypoints.
        train: the last *augmented* training batch, handy for checking that
        augmented keypoints still line up with the augmented images.
        """
        images, labels = self._get_preview_batch()
        self.model.eval()
        with torch.no_grad():
            device_images = images.to(self.device)
            preds = self._coordinate_predictions(self.model(device_images), device_images).cpu()
        self.model.train()

        path = plot_keypoint_grid(images, labels, preds, save_path=self.preview_dir / f"val_epoch_{epoch:03d}.png")
        self.tracker.log_image("val/predictions", path, step=epoch, caption=f"epoch {epoch}")

        if self._last_train_batch is not None:
            t_images, t_labels, t_preds = self._last_train_batch
            path = plot_keypoint_grid(t_images, t_labels, t_preds, save_path=self.preview_dir / f"train_epoch_{epoch:03d}.png")
            self.tracker.log_image("train/augmented_batch", path, step=epoch, caption=f"epoch {epoch}")

    def fit(self, num_epochs: int, checkpoint_every: int = 5) -> tuple[list[float], list[float]]:
        end_epoch = self.start_epoch + num_epochs
        for epoch in range(self.start_epoch, end_epoch):
            logger.info("Epoch %d/%d", epoch + 1, end_epoch)
            train_loss, val_loss = self.train_one_epoch()
            self.train_loss_history.append(train_loss)
            self.val_loss_history.append(val_loss)

            if val_loss < self.best_val:
                self.best_val = val_loss
                self.save_checkpoint(epoch, name="model_best.pth")
                logger.info("New best val RMSE %.5f (saved model_best.pth)", val_loss)

            self.tracker.log_metrics({
                "epoch": epoch,
                "train/rmse": train_loss,
                "val/rmse": val_loss,
                "val/best_rmse": self.best_val,
                **{f"lr/{name}": lr for name, lr in self._last_lrs.items()},
            }, step=epoch)

            if checkpoint_every and epoch % checkpoint_every == 0:
                path = self.save_checkpoint(epoch)
                logger.info("Saved checkpoint %s", path)
                self.tracker.log_checkpoint(path, epoch, {"val_rmse": val_loss})

            if self.preview_every and epoch % self.preview_every == 0:
                self._log_previews(epoch)

        self.start_epoch = end_epoch
        if self.val_loss_history:
            self.tracker.set_summary(best_val_rmse=self.best_val)
        return self.train_loss_history, self.val_loss_history

    def save_checkpoint(self, epoch: int, name: str | None = None) -> Path:
        path = self.checkpoint_dir / (name or f"model_{epoch}.pth")
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val": self.best_val,
            "train_loss_history": self.train_loss_history,
            "val_loss_history": self.val_loss_history,
        }, path)
        return path

    def load_checkpoint(self, path: str | Path) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.train_loss_history = checkpoint.get("train_loss_history", [])
        self.val_loss_history = checkpoint.get("val_loss_history", [])
        self.best_val = checkpoint.get(
            "best_val", min(self.val_loss_history) if self.val_loss_history else float("inf")
        )
        self.start_epoch = checkpoint.get("epoch", 0) + 1
