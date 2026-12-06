"""Augmentation (train only) and plain preprocessing (val/test/demo).

torchvision.transforms.v2 understands that a `Mask` is a mask: geometric ops
(flip, crop, rotate) are applied identically to image and mask, while colour ops
(brightness, contrast...) touch only the image. Masks use nearest-neighbour automatically.
"""
import torch
from torchvision import tv_tensors
from torchvision.transforms import v2

import config


class JointTransform:
    """Callable (PIL image, PIL mask) -> (float image tensor [3,H,W], float mask [1,H,W] 0/1)."""

    def __init__(self, pipeline: v2.Compose):
        self.pipeline = pipeline

    def __call__(self, image, mask):
        image = tv_tensors.Image(v2.functional.pil_to_tensor(image))           # uint8 [3,H,W]
        mask = tv_tensors.Mask(v2.functional.pil_to_tensor(mask))              # uint8 [1,H,W] 0/255
        image, mask = self.pipeline(image, mask)
        mask = (mask > 127).float()                                            # back to 0/1
        return image.as_subclass(torch.Tensor), mask.as_subclass(torch.Tensor)


def _finish():
    """Last steps shared by all pipelines: uint8 -> float in [0,1] -> ImageNet normalisation."""
    return [v2.ToDtype(torch.float32, scale=True), v2.Normalize(config.MEAN, config.STD)]


def get_train_transform(size: int = config.IMG_SIZE) -> JointTransform:
    return JointTransform(v2.Compose([
        # Geometric: applied to image AND mask
        v2.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.75, 1.33), antialias=True),
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomAffine(degrees=15, translate=(0.05, 0.05)),
        # Photometric: applied to image only
        v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.02),
        v2.RandomGrayscale(p=0.05),
        *_finish(),
    ]))


def get_eval_transform(size: int = config.IMG_SIZE) -> JointTransform:
    """No randomness: val, test and demo images must be processed the same way every time."""
    return JointTransform(v2.Compose([
        v2.Resize((size, size), antialias=True),
        *_finish(),
    ]))


def denormalize(image: torch.Tensor) -> torch.Tensor:
    """Undo Normalize so a tensor can be plotted: [3,H,W] -> values in [0,1]."""
    mean = torch.tensor(config.MEAN, device=image.device).view(3, 1, 1)
    std = torch.tensor(config.STD, device=image.device).view(3, 1, 1)
    return (image * std + mean).clamp(0, 1)