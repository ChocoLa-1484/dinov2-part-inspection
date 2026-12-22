"""Image collections: CIFAR-10, MVTec AD and user folders.

Every collection exposes the same two things:

* ``meta`` - a DataFrame with one row per image and the columns
  ``ref`` (how to re-open the image), ``label`` (class name, "" if unlabelled),
  ``split`` ("train" / "test" / ""), ``group`` and ``defect`` (MVTec only).
* ``load_uint8(idx)`` - the images ``idx`` as an ``N x H x W x 3`` uint8 array,
  all of the same size, ready to be batched onto the GPU.

``ref`` is either ``cifar10:<split>:<index>`` or a file path (relative to the
project root when the file lives inside it), and ``open_image(ref)`` turns it
back into a PIL image for display.
"""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from PIL import Image

from .config import (CACHE_DIR, CIFAR_DIR, IMAGE_EXTS, IMG_SIZE, MVTEC_CATEGORIES,
                     MVTEC_DIR, ROOT)

META_COLUMNS = ["ref", "label", "split", "group", "defect"]


@dataclass
class ImageCollection:
    name: str
    kind: str                                   # "cifar10" | "mvtec" | "folder"
    meta: pd.DataFrame
    params: dict = field(default_factory=dict)  # enough to rebuild it (see open_collection)
    _loader: Callable[[np.ndarray], np.ndarray] | None = None

    def __len__(self) -> int:
        return len(self.meta)

    def load_uint8(self, idx: Sequence[int] | np.ndarray) -> np.ndarray:
        idx = np.asarray(idx, dtype=np.int64)
        return self._loader(idx)

    def iter_batches(self, batch_size: int, indices: np.ndarray | None = None):
        indices = np.arange(len(self)) if indices is None else np.asarray(indices)
        for start in range(0, len(indices), batch_size):
            idx = indices[start:start + batch_size]
            yield idx, self.load_uint8(idx)


# --------------------------------------------------------------------------- refs

def to_ref(path: Path) -> str:
    """Store paths relative to the project root when possible (portable zip)."""
    path = Path(path).resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def ref_to_path(ref: str) -> Path:
    p = Path(ref)
    return p if p.is_absolute() else ROOT / p


@lru_cache(maxsize=2)
def _cifar_arrays(split: str) -> np.ndarray:
    from torchvision.datasets import CIFAR10
    return CIFAR10(str(CIFAR_DIR), train=(split == "train"), download=True).data


def open_image(ref: str) -> Image.Image:
    """Re-open the image behind a ``ref`` as an RGB PIL image."""
    if ref.startswith("cifar10:"):
        _, split, i = ref.split(":")
        return Image.fromarray(_cifar_arrays(split)[int(i)])
    with Image.open(ref_to_path(ref)) as im:
        return im.convert("RGB")


def pil_to_uint8(img: Image.Image, size: int = IMG_SIZE) -> np.ndarray:
    """Resize (whole image, no crop, so defects at the border are kept) -> HWC uint8."""
    return np.array(img.convert("RGB").resize((size, size), Image.BICUBIC), dtype=np.uint8)  # writable copy


# --------------------------------------------------------------- resized cache

def _read_resized(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as im:
        return pil_to_uint8(im, size)


def resized_file_loader(paths: list[Path], size: int = IMG_SIZE, cache_name: str = "files",
                        progress: Callable[[float, str], None] | None = None):
    """Decode + resize every file once, keep them in an ``.npy`` memmap.

    MVTec AD images are 700-1024 px PNGs; decoding them on every epoch would be
    the bottleneck, while 224 x 224 copies of the whole dataset take < 1 GB.
    The cache key covers the file list, sizes and modification times.
    """
    h = hashlib.sha1()
    for p in paths:
        st = p.stat()
        h.update(f"{p}|{st.st_size}|{int(st.st_mtime)}".encode())
    h.update(str(size).encode())
    cache_file = CACHE_DIR / f"{cache_name}_{size}_{h.hexdigest()[:12]}.npy"

    if not cache_file.exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_suffix(".tmp.npy")
        arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8,
                                        shape=(len(paths), size, size, 3))
        done = 0
        with ThreadPoolExecutor(max_workers=8) as pool:
            for i, img in enumerate(pool.map(lambda p: _read_resized(p, size), paths)):
                arr[i] = img
                done += 1
                if progress and (done % 100 == 0 or done == len(paths)):
                    progress(done / len(paths), f"讀取並縮放影像 {done}/{len(paths)}")
        arr.flush()
        del arr
        tmp.replace(cache_file)

    data = np.load(cache_file, mmap_mode="r")

    def loader(idx: np.ndarray) -> np.ndarray:
        # memmap fancy-indexing is fastest on sorted indices
        order = np.argsort(idx)
        out = np.empty((len(idx), size, size, 3), dtype=np.uint8)
        out[order] = data[idx[order]]
        return out

    return loader


# ------------------------------------------------------------------- CIFAR-10

def load_cifar10(splits: Sequence[str] = ("train", "test"), name: str = "cifar10") -> ImageCollection:
    """CIFAR-10 via torchvision (downloads ~170 MB into data/cifar10 the first time)."""
    from torchvision.datasets import CIFAR10

    arrays, frames = [], []
    for split in splits:
        ds = CIFAR10(str(CIFAR_DIR), train=(split == "train"), download=True)
        arrays.append(ds.data)
        frames.append(pd.DataFrame({
            "ref": [f"cifar10:{split}:{i}" for i in range(len(ds.data))],
            "label": [ds.classes[t] for t in ds.targets],
            "split": split, "group": "", "defect": "",
        }))
    data = np.concatenate(arrays)
    meta = pd.concat(frames, ignore_index=True)
    return ImageCollection(name, "cifar10", meta, {"splits": list(splits)},
                           lambda idx: data[idx])


# ------------------------------------------------------------------- MVTec AD

def find_mvtec_categories(root: Path) -> list[str]:
    root = Path(root)
    if not root.exists():
        return []
    cats = [d.name for d in sorted(root.iterdir())
            if d.is_dir() and (d / "train").is_dir() and (d / "test").is_dir()]
    known = [c for c in MVTEC_CATEGORIES if c in cats]
    return known + [c for c in cats if c not in known]


def load_mvtec(root: Path | str = MVTEC_DIR, categories: Sequence[str] | None = None,
               label_mode: str = "category", name: str | None = None, size: int = IMG_SIZE,
               progress=None, splits: Sequence[str] | None = None) -> ImageCollection:
    """MVTec AD in its official folder layout ``<root>/<category>/{train,test}/<defect>/*.png``.

    label_mode
        ``category`` - part classification: label = object/material category (15 classes),
                       train + test images
        ``defect``   - defect-type classification: label = defect folder ("good", "scratch_head", ...).
                       Only the *test* images (MVTec's train split holds normal parts only and
                       serves as the normal reference, see ``load_mvtec_normals``)
        ``binary``   - label = "good" / "defect", train + test images
    """
    root = ref_to_path(str(root))
    available = find_mvtec_categories(root)
    if not available:
        raise FileNotFoundError(
            f"在 {root} 找不到 MVTec AD（應為 <root>/<category>/train, test）。"
            "請先執行 python scripts/download_mvtec.py 或手動下載解壓。")
    categories = list(categories) if categories else available
    missing = [c for c in categories if c not in available]
    if missing:
        raise FileNotFoundError(f"MVTec AD 缺少類別: {missing}（可用: {available}）")

    splits = splits or (("test",) if label_mode == "defect" else ("train", "test"))
    rows, paths = [], []
    for cat in categories:
        for split in splits:
            for defect_dir in sorted((root / cat / split).iterdir()):
                if not defect_dir.is_dir():
                    continue
                for f in sorted(defect_dir.iterdir()):
                    if f.suffix.lower() not in IMAGE_EXTS:
                        continue
                    defect = defect_dir.name
                    label = {"category": cat, "defect": defect,
                             "binary": "good" if defect == "good" else "defect"}[label_mode]
                    rows.append({"ref": to_ref(f), "label": label, "split": split,
                                 "group": cat, "defect": defect})
                    paths.append(f)
    meta = pd.DataFrame(rows, columns=META_COLUMNS)
    name = name or f"mvtec_{label_mode}"
    loader = resized_file_loader(paths, size, cache_name=f"mvtec_{'-'.join(categories)[:60]}",
                                 progress=progress)
    params = {"root": to_ref(root), "categories": categories, "label_mode": label_mode,
              "size": size, "splits": list(splits)}
    return ImageCollection(name, "mvtec", meta, params, loader)


def load_mvtec_normals(root: Path | str, categories: Sequence[str], size: int = IMG_SIZE,
                       progress=None) -> ImageCollection:
    """MVTec's train split (normal parts only) - the reference for defect-region features."""
    return load_mvtec(root, categories, "category", "normals", size, progress, splits=("train",))


# ------------------------------------------------------------- custom folders

def load_folder(folder: Path | str, name: str | None = None, size: int = IMG_SIZE,
                progress=None) -> ImageCollection:
    """Any folder of photos.

    ``folder/<class>/*.jpg`` (ImageFolder layout) gives labelled data; images
    lying directly in ``folder`` are treated as unlabelled.  An optional
    ``train`` / ``test`` level (``folder/train/<class>/...``) is used as split.
    """
    folder = ref_to_path(str(folder))
    if not folder.is_dir():
        raise FileNotFoundError(f"資料夾不存在: {folder}")
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS and p.is_file())
    if not files:
        raise FileNotFoundError(f"資料夾內沒有影像: {folder}")

    rows = []
    for f in files:
        parts = f.relative_to(folder).parts[:-1]
        split = ""
        if parts and parts[0].lower() in ("train", "test", "val"):
            split = "test" if parts[0].lower() in ("test", "val") else "train"
            parts = parts[1:]
        label = parts[0] if parts else ""
        rows.append({"ref": to_ref(f), "label": label, "split": split, "group": "", "defect": ""})
    meta = pd.DataFrame(rows, columns=META_COLUMNS)
    name = name or folder.name
    loader = resized_file_loader(files, size, cache_name=f"folder_{folder.name[:40]}", progress=progress)
    return ImageCollection(name, "folder", meta, {"folder": to_ref(folder)}, loader)


# --------------------------------------------------------------- persistence

def load_refs(refs: Sequence[str], size: int = IMG_SIZE) -> np.ndarray:
    """Load arbitrary refs (used for images uploaded into a database later)."""
    return np.stack([pil_to_uint8(open_image(r), size) for r in refs]) if len(refs) else \
        np.zeros((0, size, size, 3), np.uint8)


def open_collection(kind: str, params: dict, meta: pd.DataFrame, name: str,
                    progress=None) -> ImageCollection:
    """Re-create the pixel loader for a saved database's ``meta``.

    Rows that were added later (uploads) are not part of the original dataset,
    so they are loaded one by one from their files.
    """
    if kind == "cifar10":
        base = load_cifar10(params.get("splits", ("train", "test")), name)
    elif kind == "mvtec":
        base = load_mvtec(params["root"], params["categories"], params["label_mode"], name,
                          size=params.get("size", IMG_SIZE), progress=progress,
                          splits=params.get("splits"))
    elif kind == "folder":
        base = load_folder(params["folder"], name, progress=progress)
    else:
        raise ValueError(kind)

    pos = {r: i for i, r in enumerate(base.meta["ref"])}
    base_idx = np.array([pos.get(r, -1) for r in meta["ref"]])
    extra_refs = meta["ref"].to_numpy()

    size = params.get("size", IMG_SIZE)

    def loader(idx: np.ndarray) -> np.ndarray:
        bi = base_idx[idx]
        known = bi >= 0
        if known.all():                 # common case; CIFAR stays 32 x 32 (resized on the GPU)
            return base.load_uint8(bi)
        out = np.empty((len(idx), size, size, 3), np.uint8)
        if known.any():
            arr = base.load_uint8(bi[known])
            if arr.shape[1] != size:
                arr = np.stack([pil_to_uint8(Image.fromarray(a), size) for a in arr])
            out[known] = arr
        out[~known] = load_refs(extra_refs[idx[~known]], size)
        return out

    return ImageCollection(name, kind, meta.reset_index(drop=True), params, loader)


def describe(meta: pd.DataFrame) -> dict:
    labelled = meta["label"].astype(str).str.len() > 0
    return {
        "n_images": int(len(meta)),
        "n_labelled": int(labelled.sum()),
        "classes": sorted(meta.loc[labelled, "label"].astype(str).unique().tolist()),
        "splits": {k: int(v) for k, v in meta["split"].fillna("").value_counts().items()},
    }


def dump_json(obj, path: Path):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
