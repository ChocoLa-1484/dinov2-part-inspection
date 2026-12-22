"""Supervised ResNet-18 baseline, trained end-to-end on the same labelled images
that the DINOv2 linear / k-NN classifiers get.

init
    ``imagenet`` - fine-tune from torchvision's ImageNet-1k weights (strong, common practice)
    ``scratch``  - random initialisation (a model that has never seen a label before)
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import IMG_SIZE
from .data import ImageCollection
from .features import get_device, to_model_input


def build_resnet18(num_classes: int, init: str = "imagenet") -> nn.Module:
    from torchvision.models import ResNet18_Weights, resnet18

    weights = ResNet18_Weights.IMAGENET1K_V1 if init == "imagenet" else None
    m = resnet18(weights=weights)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def gpu_augment(x: torch.Tensor, rot90: bool = False) -> torch.Tensor:
    """Random zoom-in crop (70-100 % of the side), shift and horizontal flip, done on the GPU;
    with ``rot90`` also a random multiple-of-90-degree rotation (same augmentation the
    DINOv2 defect classifier gets)."""
    n, dev = x.shape[0], x.device
    if rot90:
        k = torch.randint(0, 4, (n,), device=dev)
        x = x.clone()
        for r in (1, 2, 3):
            m = k == r
            if m.any():
                x[m] = torch.rot90(x[m], r, dims=(2, 3))
    scale = torch.empty(n, device=dev).uniform_(0.7, 1.0)
    tx = (1 - scale) * (torch.rand(n, device=dev) * 2 - 1)
    ty = (1 - scale) * (torch.rand(n, device=dev) * 2 - 1)
    flip = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
    theta = torch.zeros(n, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 1, 1] = scale * flip, scale
    theta[:, 0, 2], theta[:, 1, 2] = tx, ty
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def _amp_dtype(device: torch.device):
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def train_resnet18(coll: ImageCollection, train_idx: np.ndarray, y_train: np.ndarray,
                   classes: list[str], init: str = "imagenet", epochs: int = 10,
                   min_steps: int = 100, batch_size: int = 128, img_size: int = IMG_SIZE,
                   seed: int = 0, rot90: bool = False, device: torch.device | None = None,
                   progress=None) -> nn.Module:
    device = device or get_device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cls_to_i = {c: i for i, c in enumerate(classes)}
    targets = torch.tensor([cls_to_i[c] for c in y_train], device=device)

    model = build_resnet18(len(classes), init).to(device).to(memory_format=torch.channels_last)
    bs = min(batch_size, len(train_idx))
    total = max(min_steps, epochs * math.ceil(len(train_idx) / bs))
    lr = 0.01 if init == "imagenet" else 0.05
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True,
                          weight_decay=1e-4 if init == "imagenet" else 5e-4)
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    amp = _amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=amp == torch.float16)

    model.train()
    order = np.empty(0, dtype=int)
    t0 = time.time()
    for step in range(total):
        if len(order) < bs:
            order = np.concatenate([order, rng.permutation(len(train_idx))])
        sel, order = order[:bs], order[bs:]
        x = to_model_input(coll.load_uint8(train_idx[sel]), img_size, device)
        x = gpu_augment(x, rot90).contiguous(memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=amp or torch.float32, enabled=amp is not None):
            loss = F.cross_entropy(model(x), targets[sel])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if progress and (step % 50 == 0 or step == total - 1):
            progress((step + 1) / total, f"ResNet-18[{init}] step {step + 1}/{total} "
                                         f"loss {loss.item():.3f} ({time.time() - t0:.0f}s)")
    return model.eval()


@torch.inference_mode()
def predict_resnet18(model: nn.Module, coll: ImageCollection, idx: np.ndarray, classes: list[str],
                     batch_size: int = 256, img_size: int = IMG_SIZE, tta: str = "none") -> np.ndarray:
    """tta: ``none`` | ``flip`` (average with the mirrored image) | ``rot4`` (4 rotations),
    matching the test-time averaging used for the DINOv2 features."""
    device = next(model.parameters()).device
    amp = _amp_dtype(device)
    views = {"none": [lambda x: x], "flip": [lambda x: x, lambda x: x.flip(-1)],
             "rot4": [lambda x, r=r: torch.rot90(x, r, dims=(2, 3)) for r in range(4)]}[tta]
    preds = []
    for _, arr in coll.iter_batches(batch_size, idx):
        x = to_model_input(arr, img_size, device)
        prob = 0
        for v in views:
            xv = v(x).contiguous(memory_format=torch.channels_last)
            with torch.autocast(device.type, dtype=amp or torch.float32, enabled=amp is not None):
                prob = prob + model(xv).float().softmax(1)
        preds.append(prob.argmax(1).cpu().numpy())
    return np.asarray(classes)[np.concatenate(preds)]
