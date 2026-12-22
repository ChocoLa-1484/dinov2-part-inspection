"""Feature extraction: DINOv2-Small (self-supervised) and ResNet-18 (supervised baseline).

Images arrive as uint8 HWC arrays (any size); resizing to the model resolution
and ImageNet normalisation happen on the GPU in one batched call.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .config import DINO_MODEL, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE, PATCH_VIS_SIZE
from .data import ImageCollection, pil_to_uint8

Progress = Callable[[float, str], None] | None


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_model_input(batch: np.ndarray | torch.Tensor, size: int, device: torch.device) -> torch.Tensor:
    """uint8 ``N x H x W x 3`` -> normalised float ``N x 3 x size x size`` on ``device``."""
    x = torch.as_tensor(np.ascontiguousarray(batch)).to(device, non_blocking=True)
    x = x.permute(0, 3, 1, 2).float().div_(255.0)
    if x.shape[-2:] != (size, size):
        x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False,
                          antialias=x.shape[-1] > size).clamp_(0.0, 1.0)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return (x - mean) / std


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return (x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)).astype(np.float32)


class _Extractor:
    """Shared batching logic; subclasses implement ``_embed(x) -> Tensor[N, D]``.

    flip_tta
        average the feature of the image and of its horizontal mirror before
        normalising (test-time augmentation; also applied to database images).

    ``embed_views_*`` return ``[V, N, D]``: V = 1 here; the defect extractor
    returns 4 rotated views, used for rotation augmentation / averaging.
    """

    name = "base"
    dim = 0
    n_views = 1

    def __init__(self, device: torch.device | None = None, img_size: int = IMG_SIZE,
                 flip_tta: bool = False):
        self.device = device or get_device()
        self.img_size = img_size
        self.flip_tta = flip_tta
        self.amp = self.device.type == "cuda"

    @torch.inference_mode()
    def embed_uint8(self, batch: np.ndarray) -> np.ndarray:
        x = to_model_input(batch, self.img_size, self.device)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
            feats = self._embed(x).float()
            if self.flip_tta:
                feats = (feats + self._embed(x.flip(-1)).float()) / 2
        return l2_normalize(feats.cpu().numpy())

    def embed_views_uint8(self, batch: np.ndarray) -> np.ndarray:
        return self.embed_uint8(batch)[None]

    def embed_pil(self, images: list[Image.Image]) -> np.ndarray:
        return self.embed_uint8(np.stack([pil_to_uint8(im, self.img_size) for im in images]))

    def embed_views_pil(self, images: list[Image.Image]) -> np.ndarray:
        return self.embed_views_uint8(np.stack([pil_to_uint8(im, self.img_size) for im in images]))

    def embed_collection(self, coll: ImageCollection, indices: np.ndarray | None = None,
                         batch_size: int = 256, progress: Progress = None,
                         views: bool = False) -> np.ndarray:
        """``[N, D]`` features, or ``[V, N, D]`` with ``views=True``."""
        indices = np.arange(len(coll)) if indices is None else np.asarray(indices)
        n_views = self.n_views if views else 1
        out = np.zeros((n_views, len(indices), self.dim), np.float32)
        done = 0
        for idx, arr in coll.iter_batches(batch_size, indices):
            out[:, done:done + len(idx)] = self.embed_views_uint8(arr) if views else self.embed_uint8(arr)[None]
            done += len(idx)
            if progress:
                progress(done / len(indices), f"{self.name} 特徵擷取 {done}/{len(indices)}")
        return out if views else out[0]


class CenteredExtractor(_Extractor):
    """Wraps an extractor: subtract a fixed mean feature, then re-normalise.

    Centering removes the direction shared by all images, so the remaining
    differences (what tells classes apart) dominate the cosine similarity
    (SimpleShot "CL2N").  The mean is estimated once on the database's
    unlabelled train images and stored with the database, so query photos go
    through exactly the same transform.
    """

    def __init__(self, base: _Extractor, center: np.ndarray):
        super().__init__(base.device, base.img_size, base.flip_tta)
        self.base, self.center = base, np.asarray(center, np.float32)
        self.dim, self.name, self.n_views = base.dim, base.name, base.n_views
        self.model_name = getattr(base, "model_name", base.name)
        self.pooling = getattr(base, "pooling", "")

    def embed_uint8(self, batch: np.ndarray) -> np.ndarray:
        return l2_normalize(self.base.embed_uint8(batch) - self.center)

    def embed_views_uint8(self, batch: np.ndarray) -> np.ndarray:
        return np.stack([l2_normalize(v - self.center) for v in self.base.embed_views_uint8(batch)])

    def patch_tokens(self, img: Image.Image, size: int):
        return self.base.patch_tokens(img, size)


class DinoV2Extractor(_Extractor):
    """Frozen DINOv2 backbone from Hugging Face.

    pooling
        ``cls``      - the [CLS] token (384-d for ViT-S), the default global descriptor
        ``mean``     - average of the patch tokens
        ``cls+mean`` - concatenation of both (768-d), as in DINOv2's linear evaluation
    """

    def __init__(self, model_name: str = DINO_MODEL, pooling: str = "cls",
                 device: torch.device | None = None, img_size: int = IMG_SIZE, flip_tta: bool = False):
        super().__init__(device, img_size, flip_tta)
        from transformers import AutoModel

        self.model_name = model_name
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.hidden = self.model.config.hidden_size
        self.patch_size = self.model.config.patch_size
        self.pooling = pooling
        self.dim = self.hidden * (2 if pooling == "cls+mean" else 1)
        self.name = f"DINOv2[{model_name.split('/')[-1]}]" + ("+flip" if flip_tta else "")

    def _tokens(self, x: torch.Tensor) -> torch.Tensor:
        # last_hidden_state is already layer-normed: [N, 1 + h*w, D]
        return self.model(pixel_values=x).last_hidden_state

    @torch.inference_mode()
    def patch_tokens_uint8(self, batch: np.ndarray, size: int) -> torch.Tensor:
        """Patch tokens of a uint8 batch at input ``size``: float32 ``[N, h*w, D]`` on the device."""
        x = to_model_input(batch, size, self.device)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
            return self._tokens(x)[:, 1:].float()

    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        tok = self._tokens(x)
        cls, patches = tok[:, 0], tok[:, 1:]
        if self.pooling == "cls":
            return cls
        if self.pooling == "mean":
            return patches.mean(1)
        return torch.cat([cls, patches.mean(1)], dim=1)

    @torch.inference_mode()
    def patch_tokens(self, img: Image.Image, size: int = PATCH_VIS_SIZE):
        """Patch features of one image: (tokens[h*w, D] float32, (h, w), resized uint8 image)."""
        size = max(self.patch_size, size // self.patch_size * self.patch_size)
        arr = pil_to_uint8(img, size)
        x = to_model_input(arr[None], size, self.device)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
            tok = self._tokens(x)
        grid = size // self.patch_size
        return tok[0, 1:].float().cpu().numpy(), (grid, grid), arr


class ResNet18Extractor(_Extractor):
    """ImageNet-supervised ResNet-18, global-average-pooled 512-d features (baseline)."""

    def __init__(self, device: torch.device | None = None, img_size: int = IMG_SIZE, flip_tta: bool = False):
        super().__init__(device, img_size, flip_tta)
        from torchvision.models import ResNet18_Weights, resnet18

        m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        m.fc = torch.nn.Identity()
        self.model = m.to(self.device).eval().to(memory_format=torch.channels_last)
        self.dim = 512
        self.name = "ResNet-18[ImageNet]"

    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x.contiguous(memory_format=torch.channels_last))
