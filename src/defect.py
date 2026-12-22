"""Defect-region descriptor for few-shot defect-type classification.

The global [CLS] token describes *what the object is* ("a screw") and barely
changes when a 1 % patch of the image is scratched, so it cannot tell defect
types apart.  This descriptor focuses the same frozen DINOv2 features on the
defect itself:

1. Memory bank: patch tokens of normal ("good") training images
   (MVTec's train split contains only normal parts).
2. Anomaly score of a patch = 1 - cosine similarity to its nearest normal patch.
3. Descriptor = mean DINOv2 token of the ``top_k`` most anomalous patches
   (384-d, L2-normalised), i.e. "what the most unusual region looks like".

A linear classifier / k-NN on this descriptor then recognises the defect type
from a few labelled examples, and the per-patch scores give a defect heat map.

Rotations: parts such as screws lie in arbitrary orientations and DINOv2
patch features are not rotation invariant, so every image also gets the
descriptors of its 90 / 180 / 270 degree rotations ("views").  The few-shot
training set is augmented with them and predictions are averaged over the 4
views.  Ablation on MVTec screw (10 random splits, 1/5/10/all shots):
25 % memory bank 59.8/72.1/80.8/81.2 -> full bank + rotations 61.7/79.8/87.1/89.8.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .data import ImageCollection, pil_to_uint8
from .features import DinoV2Extractor, _Extractor, l2_normalize

DEFECT_SIZE = 448   # 32 x 32 patches of 14 px: small scratches need the resolution


class DefectExtractor(_Extractor):
    def __init__(self, base: DinoV2Extractor, size: int = DEFECT_SIZE, top_k: int = 5,
                 bank_fraction: float = 1.0, seed: int = 0, rotations: tuple = (0, 1, 2, 3)):
        super().__init__(base.device, size)
        self.base = base
        self.top_k, self.bank_fraction, self.seed = top_k, bank_fraction, seed
        self.rotations = tuple(rotations)      # multiples of 90 degrees; view 0 must be 0
        self.n_views = len(self.rotations)
        self.dim = base.hidden
        self.patch_size = base.patch_size
        self.model_name = base.model_name
        self.pooling = "defect"
        self.name = "DINOv2 瑕疵區域特徵"
        self.bank: torch.Tensor | None = None

    # ------------------------------------------------------------- memory bank
    def fit(self, normals: ImageCollection, batch_size: int = 32, progress=None) -> "DefectExtractor":
        gen = torch.Generator().manual_seed(self.seed)
        chunks, done = [], 0
        for idx, arr in normals.iter_batches(batch_size):
            t = F.normalize(self.base.patch_tokens_uint8(arr, self.img_size).flatten(0, 1), dim=1)
            keep = torch.rand(len(t), generator=gen) < self.bank_fraction
            chunks.append(t[keep.to(t.device)].to(self._bank_dtype()))
            done += len(idx)
            if progress:
                progress(done / len(normals), f"建立正常品 patch 記憶庫 {done}/{len(normals)}")
        self.bank = torch.cat(chunks)
        return self

    def _bank_dtype(self):
        return torch.float16 if self.device.type == "cuda" else torch.float32

    @torch.inference_mode()
    def _patch_scores(self, tok_norm: torch.Tensor, chunk: int = 8192) -> torch.Tensor:
        out = []
        for s in range(0, len(tok_norm), chunk):
            sims = tok_norm[s:s + chunk].to(self.bank.dtype) @ self.bank.T
            out.append(1.0 - sims.max(1).values.float())
        return torch.cat(out)

    @torch.inference_mode()
    def score_uint8(self, batch: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """(patch tokens [N, P, D], anomaly scores [N, P])"""
        tok = self.base.patch_tokens_uint8(batch, self.img_size)
        n, p, _ = tok.shape
        return tok, self._patch_scores(F.normalize(tok.flatten(0, 1), dim=1)).view(n, p)

    # -------------------------------------------------------------- features
    @torch.inference_mode()
    def embed_uint8(self, batch: np.ndarray) -> np.ndarray:
        tok, scores = self.score_uint8(batch)
        k = min(self.top_k, tok.shape[1])
        top = scores.topk(k, dim=1).indices
        desc = torch.gather(tok, 1, top[..., None].expand(-1, -1, tok.shape[2])).mean(1)
        return l2_normalize(desc.cpu().numpy())

    def embed_views_uint8(self, batch: np.ndarray) -> np.ndarray:
        """``[V, N, D]`` descriptors of the image rotated by each of ``self.rotations``."""
        return np.stack([self.embed_uint8(np.ascontiguousarray(np.rot90(batch, r, axes=(1, 2))))
                         for r in self.rotations])

    def image_scores(self, coll: ImageCollection, batch_size: int = 32) -> np.ndarray:
        """Image-level anomaly score = highest patch score."""
        return np.concatenate([self.score_uint8(arr)[1].max(1).values.cpu().numpy()
                               for _, arr in coll.iter_batches(batch_size)])

    def anomaly_map(self, img: Image.Image) -> tuple[np.ndarray, float, np.ndarray]:
        """(score grid [g, g], image score, resized uint8 image) for one photo."""
        arr = pil_to_uint8(img, self.img_size)
        _, scores = self.score_uint8(arr[None])
        g = self.img_size // self.patch_size
        s = scores[0].cpu().numpy().reshape(g, g)
        return s, float(s.max()), arr

    def patch_tokens(self, img: Image.Image, size: int):
        return self.base.patch_tokens(img, size)

    # ----------------------------------------------------------- persistence
    def save(self, d: Path) -> None:
        np.save(d / "defect_bank.npy", self.bank.cpu().half().numpy())
        (d / "defect_config.json").write_text(json.dumps(
            {"size": self.img_size, "top_k": self.top_k, "bank_fraction": self.bank_fraction,
             "seed": self.seed, "rotations": list(self.rotations),
             "bank_patches": int(len(self.bank))}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, d: Path, base: DinoV2Extractor) -> "DefectExtractor":
        cfg = json.loads((d / "defect_config.json").read_text(encoding="utf-8"))
        ext = cls(base, cfg["size"], cfg["top_k"], cfg["bank_fraction"], cfg["seed"],
                  tuple(cfg.get("rotations", (0,))))
        ext.bank = torch.from_numpy(np.load(d / "defect_bank.npy")).to(ext.device, ext._bank_dtype())
        return ext


def heatmap_overlay(img: np.ndarray, grid: np.ndarray, vmax: float | None = None,
                    alpha: float = 0.5) -> np.ndarray:
    """Jet-coloured anomaly heat map blended onto ``img``."""
    import matplotlib

    v = grid / (vmax or max(float(grid.max()), 1e-6))
    rgb = (matplotlib.colormaps["jet"](np.clip(v, 0, 1))[..., :3] * 255).astype(np.uint8)
    H, W = img.shape[:2]
    rgb = np.asarray(Image.fromarray(rgb).resize((W, H), Image.BILINEAR))
    return (img * (1 - alpha) + rgb * alpha).astype(np.uint8)
