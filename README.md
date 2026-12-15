# Mouse Face Registration for High-Dimensional Behavioral Analysis

This project tracks facial landmarks in side-view mouse videos. The landmarks can be used to align faces across recordings and compare movements around the eyes, nose, mouth, and whiskers. The project includes two supervised landmark detectors and an exploratory analysis of facial motion using DINOv2 embeddings.

## Dataset

The dataset contains four side-view recordings in `video/`. Videos 1 and 2 provide the DeepLabCut labels used for supervised training. Videos 3 and 4 were used for qualitative checks on other recordings.

The current `labels.csv` contains **383,691 labeled frames**. Video 1 contributes 164,394 and Video 2 contributes 219,297. Each row gives the original-image coordinates of **38 landmarks**: 8 eye points, 10 upper face boundary points, 5 nose points, 5 lower face boundary points, 6 mouth points, and 4 whisker points. The `bodyparts_coords` field identifies the source frame. For example, `12_video1` points to `data/video1/12.jpg`.

The data preparation script exports JPEG frames and builds the label CSV from the DeepLabCut outputs. It filters frames by a reference landmark's confidence, using a threshold of 0.79 by default. The reference landmark is `whisker4` for Video 1 and `mouth6` for Video 2. [Data preparation](scripts/prepare_data.py)

*Image space - Example frame with the 38 DeepLabCut landmarks.*

## Landmark models

### EfficientNet-B0

EfficientNet-B0 starts from ImageNet weights. The early feature blocks are frozen while the later blocks and regression head are fine-tuned. The model takes a 224 × 224 image and returns 76 values, one `(x, y)` pair per landmark. Training uses masked squared coordinate error. [Model code](mouse_keypoints/effnet.py)

### DINOv2 heatmap detector

This detector uses a frozen DINOv2 ViT-S/14 backbone with register tokens. It takes a 224 × 224 image and feeds the spatial patch tokens to a trainable decoder. The decoder outputs one 64 × 64 heatmap per landmark. Training uses Gaussian targets centered on the labeled coordinates and skips a landmark when either coordinate is invalid. The heatmap peaks are decoded back into coordinates for validation. [Model code](mouse_keypoints/dino_v2.py)

### Training and validation

Both models use the same dataset loader, which resizes images and coordinates together. Training applies geometric augmentation to both the image and its landmarks and adds image-only blur and noise. Validation uses deterministic preprocessing.

By default, the split holds out roughly 20% of the 500-frame blocks. Both splits then keep every third labeled frame per video. With the current labels and seed 79, this gives **102,128 training frames and 25,771 validation frames**. The block split measures performance on held-out time segments within the labeled videos. Use `--split video --val-videos video2` to hold out a whole recording. [Training entry point](scripts/train.py)

## Results

### Landmark localization

- **EfficientNet-B0.**
- **DINOv2 heatmap detector.**

*Image space — Ground-truth and predicted landmarks on validation frames.*

*Image space — EfficientNet training and validation RMSE curves.*

### DINOv2 motion features

The motion experiment uses a frozen **DINOv2 ViT-Base** backbone. For each pair of consecutive frames, it computes the absolute pixel difference, resizes the difference image to 224 × 224, and applies ImageNet normalization. The final CLS token gives a 768-dimensional embedding for each frame pair. This workflow uses unlabeled video.

In a qualitative UMAP comparison, embeddings from raw frames grouped primarily by mouse identity. Embeddings from frame differences showed more grouping by apparent motion state, including stationary periods and periods with more movement around the face.

*Image space — UMAP comparison for raw frames and frame differences.*

## Run the project

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run these commands from the project directory. The environment defaults to Python 3.11 and uses matching CUDA 11.8 builds of PyTorch and Torchvision on x86-64 Windows and Linux.

```powershell
uv sync --locked --extra dino --extra dev
uv run --locked python -m scripts.train --model effnet --run-name baseline
uv run --locked --extra dino python -m scripts.train --model dino --run-name baseline
```

Training expects `labels.csv` and the frames under `data/`. To generate them from the configured videos and DeepLabCut CSVs, use `uv run --locked python -m scripts.prepare_data`.

Pass `--frame-stride 5` to keep every fifth labeled frame in each split or `--frame-stride 1` to use all frames. Each run saves its checkpoints, training log, previews, loss plot, and evaluation results under `outputs/<model>/<run-name>/`.

The standalone evaluation command scores a checkpoint on the full holdout and saves overall, per-landmark, and per-video metrics in original-image pixels. Use the same split, seed, and block size as training.

```powershell
uv run --locked python -m scripts.evaluate --model effnet --run-name baseline
uv run --locked --extra dino python -m scripts.evaluate --model dino --run-name baseline
uv run --locked --extra dev pytest
```

