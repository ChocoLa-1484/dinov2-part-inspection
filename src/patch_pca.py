"""Patch-feature PCA visualisation (DINOv2 paper, Fig. 1 style).

1. Every 14 x 14 patch of the image gets a 384-d DINOv2 token.
2. The first principal component over all patches separates object from
   background; a threshold keeps the foreground patches.
3. A second PCA with 3 components over the foreground patches is mapped to
   RGB, so patches the model considers alike (e.g. all thread patches of a
   screw) get the same colour.  Doing the PCA jointly over several images of
   the same kind shows that matching parts get matching colours across images.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image
from sklearn.decomposition import PCA

from .config import PATCH_VIS_SIZE


@dataclass
class PatchVis:
    image: np.ndarray      # resized input, H x W x 3 uint8
    rgb: np.ndarray        # PCA colours upsampled to H x W x 3 uint8
    overlay: np.ndarray    # blend of image and colours
    fg_mask: np.ndarray    # grid_h x grid_w bool
    first_pc: np.ndarray   # grid_h x grid_w float in [0, 1]


def _minmax(x: np.ndarray, lo_q: float = 1, hi_q: float = 99) -> np.ndarray:
    lo, hi = np.percentile(x, lo_q, axis=0), np.percentile(x, hi_q, axis=0)
    return np.clip((x - lo) / np.maximum(hi - lo, 1e-6), 0, 1)


def _border_mask(h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), bool)
    m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = True
    return m


def patch_pca(extractor, images: list[Image.Image], size: int = PATCH_VIS_SIZE,
              threshold: float = 0.5, remove_background: bool = True,
              alpha: float = 0.55) -> list[PatchVis]:
    toks, grids, arrs = [], [], []
    for im in images:
        t, g, a = extractor.patch_tokens(im, size)
        toks.append(t), grids.append(g), arrs.append(a)
    counts = [len(t) for t in toks]
    allt = np.concatenate(toks)

    # --- step 2: first component -> foreground mask
    pc1 = _minmax(PCA(1).fit_transform(allt)[:, 0:1])[:, 0]
    # PCA's sign is arbitrary: orient it so image borders (mostly background) score low
    border = np.concatenate([_border_mask(*g).ravel() for g in grids])
    if pc1[border].mean() > pc1[~border].mean():
        pc1 = 1.0 - pc1
    fg = pc1 > threshold if remove_background else np.ones_like(pc1, bool)
    if fg.sum() < 3:                    # nothing confidently foreground -> use all patches
        fg = np.ones_like(pc1, bool)

    # --- step 3: 3 components over the foreground -> RGB
    colours = np.zeros((len(allt), 3), np.float32)
    n_comp = min(3, int(fg.sum()) - 1, allt.shape[1])
    comp = PCA(n_comp).fit_transform(allt[fg])
    colours[fg, :n_comp] = _minmax(comp)

    out, start = [], 0
    for n, (gh, gw), arr in zip(counts, grids, arrs):
        sl = slice(start, start + n)
        start += n
        grid_rgb = (colours[sl].reshape(gh, gw, 3) * 255).astype(np.uint8)
        H, W = arr.shape[:2]
        rgb = np.asarray(Image.fromarray(grid_rgb).resize((W, H), Image.NEAREST))
        overlay = (arr * (1 - alpha) + rgb * alpha).astype(np.uint8)
        out.append(PatchVis(arr, rgb, overlay, fg[sl].reshape(gh, gw), pc1[sl].reshape(gh, gw)))
    return out
