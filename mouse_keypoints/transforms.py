"""
Image + keypoint augmentations.

"""
from __future__ import annotations
import numpy as np
import torch
import torchvision.transforms as T


# --------------------------------------------------------------------------
# Label (keypoint) transforms
# --------------------------------------------------------------------------
def transform_label_rotate(label: np.ndarray, angle_deg: float, img_size: int) -> np.ndarray:
    new_label = np.zeros_like(label)
    rad = np.radians(angle_deg)
    cx = cy = img_size / 2
    new_label[0::2] = (label[0::2] - cx) * np.cos(rad) + (label[1::2] - cy) * np.sin(rad) + cx
    new_label[1::2] = -(label[0::2] - cx) * np.sin(rad) + (label[1::2] - cy) * np.cos(rad) + cy
    return new_label


def transform_label_shift(label: np.ndarray, shift_x: float, shift_y: float, img_size: int) -> np.ndarray:
    new_label = np.zeros_like(label)
    new_label[0::2] = label[0::2] + shift_x
    new_label[1::2] = label[1::2] + shift_y
    return new_label


def transform_label_scale(label: np.ndarray, factor: float, img_size: int) -> np.ndarray:
    new_label = np.zeros_like(label)
    cx = cy = img_size / 2
    new_label[0::2] = (label[0::2] - cx) * factor + cx
    new_label[1::2] = (label[1::2] - cy) * factor + cy
    return new_label


# --------------------------------------------------------------------------
# Image-only tensor transforms
# --------------------------------------------------------------------------
class AddGaussianNoise:
    def __init__(self, mean: float = 0.0, std: float = 1.0, p: float = 0.25):
        self.mean, self.std, self.p = mean, std, p

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if np.random.uniform() < self.p:
            return tensor + torch.randn_like(tensor) * self.std + self.mean
        return tensor


class AddGaussianBlur:
    def __init__(self, kernel_size=(7, 7), sigma=(0.01, 1.5), p: float = 0.25):
        self.transform = T.GaussianBlur(kernel_size=kernel_size, sigma=sigma)
        self.p = p

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        return self.transform(img) if np.random.uniform() < self.p else img


class AdjustBrightness:
    def __init__(self, brightness_range=(-0.2, 0.2), p: float = 0.25):
        self.brightness_range, self.p = brightness_range, p

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if np.random.uniform() < self.p:
            factor = np.random.uniform(*self.brightness_range)
            return tensor + factor
        return tensor


class AdjustContrast:
    def __init__(self, contrast_range=(0.5, 1.5), p: float = 0.25):
        self.contrast_range, self.p = contrast_range, p

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if np.random.uniform() < self.p:
            factor = np.random.uniform(*self.contrast_range)
            mean = tensor.mean()
            return (tensor - mean) * factor + mean
        return tensor


class InvertGrayscale:
    def __init__(self, p: float = 0.25):
        self.p = p

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if np.random.uniform() < self.p:
            return -1 * (tensor - 0.5) + 0.5
        return tensor


# --------------------------------------------------------------------------
# Combined image+keypoint geometric augmentation (rotate/scale/shift)
# --------------------------------------------------------------------------
class CombinedTransform:
    def __init__(
        self,
        img_size: int,
        range_angle: float = 180,
        shift_fraction: float = 1 / 5,
        scale_min: float = 0.6,
        scale_max: float = 1.5,
        p_affine: float = 0.8,
        p_rotate: float = 0.8,
    ):
        self.img_size = img_size
        self.range_angle = range_angle
        self.shift_pixel = img_size * shift_fraction
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.p_affine = p_affine
        self.p_rotate = p_rotate

    def __call__(self, image: torch.Tensor, keypoints: np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
        angle = np.random.uniform(-self.range_angle / 2, self.range_angle / 2) if np.random.uniform() < self.p_rotate else 0
        factor = np.random.uniform(self.scale_min, self.scale_max) if np.random.uniform() < self.p_affine else 1
        if np.random.uniform() < self.p_affine:
            shift_x = np.random.uniform(-self.shift_pixel, self.shift_pixel)
            shift_y = np.random.uniform(-self.shift_pixel, self.shift_pixel)
        else:
            shift_x = shift_y = 0

        image = T.functional.affine(image, angle=-angle, scale=factor, translate=(shift_x, shift_y), shear=0)

        keypoints = transform_label_rotate(keypoints, angle, self.img_size)
        keypoints = transform_label_scale(keypoints, factor, self.img_size)
        keypoints = transform_label_shift(keypoints, shift_x, shift_y, self.img_size)

        return image, keypoints


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_image_transforms(train: bool) -> T.Compose:
    """Per-image (non-geometric) pipeline. Input: RGB uint8 HWC array. Output: normalized CPU tensor.

    Noise/blur run on [0, 1] pixel values, so Normalize is always last.
    """
    normalize = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if not train:
        return T.Compose([T.ToTensor(), normalize])

    return T.Compose([
        T.ToTensor(),
        AddGaussianBlur(kernel_size=(7, 7), sigma=(0.01, 1.5), p=0.25),
        AddGaussianNoise(mean=0.0, std=0.2, p=0.25),
        AdjustBrightness(p=0.0),
        AdjustContrast(p=0.0),
        normalize,
    ])


def denormalize(tensor: torch.Tensor) -> torch.Tensor:
    """Undo ImageNet normalization (CHW tensor), e.g. before plotting."""
    mean = torch.tensor(IMAGENET_MEAN, device=tensor.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=tensor.device).view(3, 1, 1)
    return tensor * std + mean
