"""Checkpoint loading and image preprocessing for inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image, ImageChops, ImageOps, ImageStat
from torch import Tensor
from torchvision.transforms import functional as transform

from .model import CLASS_NAMES, FashionCNN


DEFAULT_MEAN = 0.2860
DEFAULT_STD = 0.3530
PRODUCT_PHOTO_SCALES = tuple(range(16, 25))
PRODUCT_PHOTO_THRESHOLD = 160
PREVIEW_SCALE = 20


@dataclass(frozen=True)
class Predictor:
    """A loaded model together with the metadata required for prediction."""

    model: FashionCNN
    class_names: Sequence[str]
    mean: float
    std: float
    device: torch.device

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> list[tuple[str, float]]:
        tensors, _ = _preprocess_views(image, self.mean, self.std)
        logits = self.model(torch.stack(tensors).to(self.device))
        # Averaging probabilities across several plausible scales reduces the
        # model's sensitivity to the very different framing of product photos.
        probabilities = torch.softmax(logits, dim=1).mean(dim=0).cpu()
        return sorted(
            zip(self.class_names, probabilities.tolist()),
            key=lambda item: item[1],
            reverse=True,
        )


def _border_mean(image: Image.Image) -> float:
    pixels = torch.tensor(list(image.getdata()), dtype=torch.float32).reshape(
        image.height, image.width
    )
    border = torch.cat((pixels[0], pixels[-1], pixels[1:-1, 0], pixels[1:-1, -1]))
    return border.mean().item()


def _as_rgb_on_solid_background(image: Image.Image) -> Image.Image:
    """Apply transparency on white before converting an uploaded image to RGB."""

    if image.mode in ("RGBA", "LA") or "transparency" in image.info:
        foreground = image.convert("RGBA")
        background = Image.new("RGBA", image.size, (255, 255, 255, 255))
        background.alpha_composite(foreground)
        return background.convert("RGB")
    return image.convert("RGB")


def _corner_background_color(image: Image.Image) -> tuple[int, int, int]:
    """Estimate a product-photo background from its four corners."""

    patch_size = max(1, round(min(image.size) * 0.06))
    width, height = image.size
    patches = (
        image.crop((0, 0, patch_size, patch_size)),
        image.crop((width - patch_size, 0, width, patch_size)),
        image.crop((0, height - patch_size, patch_size, height)),
        image.crop((width - patch_size, height - patch_size, width, height)),
    )
    means = [ImageStat.Stat(patch).mean for patch in patches]
    return tuple(round(sum(mean[channel] for mean in means) / 4) for channel in range(3))


def _crop_product_background(image: Image.Image) -> Image.Image | None:
    """Crop a garment placed on a reasonably uniform product-photo background."""

    background_color = _corner_background_color(image)
    background = Image.new("RGB", image.size, background_color)
    difference = ImageChops.difference(image, background)
    difference_tensor = transform.pil_to_tensor(difference)
    mask = difference_tensor.max(dim=0).values > 18
    foreground_ratio = mask.float().mean().item()
    if not 0.005 <= foreground_ratio <= 0.85:
        return None

    mask_image = transform.to_pil_image(mask.to(torch.uint8) * 255)
    bounding_box = mask_image.getbbox()
    if bounding_box is None:
        return None

    left, top, right, bottom = bounding_box
    margin = max(2, round(max(right - left, bottom - top) * 0.04))
    expanded_box = (
        max(0, left - margin),
        max(0, top - margin),
        min(image.width, right + margin),
        min(image.height, bottom + margin),
    )
    return image.crop(expanded_box)


def _fit_fashion_mnist_canvas(image: Image.Image, content_size: int) -> Image.Image:
    """Preserve garment proportions and center it on a Fashion-MNIST canvas."""

    resized = ImageOps.contain(
        image, (content_size, content_size), method=Image.Resampling.LANCZOS
    )
    canvas = Image.new("L", (28, 28), color=0)
    position = ((28 - resized.width) // 2, (28 - resized.height) // 2)
    canvas.paste(resized, position)
    return canvas


def _normalize(image: Image.Image, mean: float, std: float) -> Tensor:
    tensor = transform.to_tensor(image)
    return transform.normalize(tensor, mean=[mean], std=[std])


def _preprocess_views(
    image: Image.Image,
    mean: float,
    std: float,
) -> tuple[list[Tensor], Image.Image]:
    """Create one or several Fashion-MNIST views of an uploaded image.

    Fashion-MNIST uses light garments on a dark background. Images whose border is
    mostly light are therefore inverted automatically. Product photos on a solid
    background are cropped, simplified into a silhouette and evaluated at several
    scales; native Fashion-MNIST-like inputs retain the conservative fallback.
    """

    image = _as_rgb_on_solid_background(ImageOps.exif_transpose(image))
    cropped_image = _crop_product_background(image)
    if cropped_image is None:
        image = ImageOps.fit(image.convert("L"), (28, 28), method=Image.Resampling.LANCZOS)
        image = ImageOps.autocontrast(image)
        if _border_mean(image) > 127:
            image = ImageOps.invert(image)
        return [_normalize(image, mean, std)], image
    else:
        image = ImageOps.autocontrast(cropped_image.convert("L"))
        if _border_mean(image) > 127:
            image = ImageOps.invert(image)
        image = image.point(
            lambda pixel: 255 if pixel >= PRODUCT_PHOTO_THRESHOLD else 0
        )
        views = [
            _fit_fashion_mnist_canvas(image, content_size)
            for content_size in PRODUCT_PHOTO_SCALES
        ]
        preview = views[PRODUCT_PHOTO_SCALES.index(PREVIEW_SCALE)]
        return [_normalize(view, mean, std) for view in views], preview


def preprocess_image(
    image: Image.Image,
    mean: float = DEFAULT_MEAN,
    std: float = DEFAULT_STD,
) -> tuple[Tensor, Image.Image]:
    """Return the representative 28 x 28 view used for the UI and tests."""

    tensors, preview = _preprocess_views(image, mean, std)
    preview_index = (
        PRODUCT_PHOTO_SCALES.index(PREVIEW_SCALE) if len(tensors) > 1 else 0
    )
    return tensors[preview_index], preview


def load_predictor(checkpoint_path: str | Path, device: str = "cpu") -> Predictor:
    """Load a training checkpoint and return a ready-to-use predictor."""

    target_device = torch.device(device)
    try:
        checkpoint = torch.load(
            Path(checkpoint_path), map_location=target_device, weights_only=True
        )
    except TypeError:  # Compatibility with PyTorch versions before weights_only.
        checkpoint = torch.load(Path(checkpoint_path), map_location=target_device)

    state_dict = checkpoint.get("model_state_dict", checkpoint)
    class_names = tuple(checkpoint.get("class_names", CLASS_NAMES))
    model = FashionCNN(num_classes=len(class_names))
    model.load_state_dict(state_dict)
    model.to(target_device).eval()

    return Predictor(
        model=model,
        class_names=class_names,
        mean=float(checkpoint.get("mean", DEFAULT_MEAN)),
        std=float(checkpoint.get("std", DEFAULT_STD)),
        device=target_device,
    )
