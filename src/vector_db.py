"""FAISS vector index + persistent feature database.

Vectors are L2-normalised, so an inner-product index (``IndexFlatIP``) returns
exact cosine similarities.  If FAISS is not installed the same API falls back
to a NumPy matrix product.

A database lives in ``data/db/<name>/``::

    features.npy        N x D float32, L2-normalised DINOv2 features
    features_aug.npy    V-1 x N x D extra views (rotated images; defect databases only)
    center.npy          mean feature subtracted before normalising (centered databases)
    index.faiss         FAISS index over features.npy
    meta.csv            ref, label, split, group, defect, cluster
    info.json           dataset spec, model, pooling, class list, ...
    kmeans.npy          K-means centroids (cluster column / query assignment)
    classifier.pkl      linear classifier trained on the labelled train rows
    uploads/            photos added through the web UI
"""
from __future__ import annotations

import pickle
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .config import DB_DIR
from .data import ImageCollection, describe, dump_json, open_collection

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover
    faiss = None

Progress = Callable[[float, str], None] | None


class VectorIndex:
    """Exact cosine-similarity search (inner product on unit vectors)."""

    def __init__(self, dim: int):
        self.dim = dim
        self.backend = "faiss" if faiss is not None else "numpy"
        self._faiss = faiss.IndexFlatIP(dim) if faiss is not None else None
        self._mat = np.zeros((0, dim), np.float32)

    def __len__(self) -> int:
        return self._faiss.ntotal if self._faiss is not None else len(self._mat)

    def add(self, vecs: np.ndarray) -> None:
        vecs = np.ascontiguousarray(vecs, dtype=np.float32)
        if self._faiss is not None:
            self._faiss.add(vecs)
        else:
            self._mat = np.concatenate([self._mat, vecs])

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Returns (similarities, ids), both ``n_queries x k``, best first."""
        queries = np.ascontiguousarray(np.atleast_2d(queries), dtype=np.float32)
        k = min(k, len(self))
        if self._faiss is not None:
            return self._faiss.search(queries, k)
        sims = queries @ self._mat.T
        ids = np.argsort(-sims, axis=1)[:, :k]
        return np.take_along_axis(sims, ids, 1), ids

    def save(self, path: Path) -> None:
        if self._faiss is not None:
            faiss.write_index(self._faiss, str(path))

    @classmethod
    def from_vectors(cls, vecs: np.ndarray, path: Path | None = None) -> "VectorIndex":
        idx = cls(vecs.shape[1])
        if idx._faiss is not None and path is not None and path.exists():
            idx._faiss = faiss.read_index(str(path))
            if idx._faiss.ntotal == len(vecs):
                return idx
            idx._faiss = faiss.IndexFlatIP(vecs.shape[1])   # stale file -> rebuild
        idx.add(vecs)
        return idx


class FeatureDatabase:
    def __init__(self, name: str, features: np.ndarray, meta: pd.DataFrame, info: dict,
                 index: VectorIndex | None = None):
        self.name = name
        self.dir = DB_DIR / name
        self.features = features
        self.meta = meta.reset_index(drop=True)
        self.info = info
        self.index = index or VectorIndex.from_vectors(features)
        self.centroids: np.ndarray | None = None
        self.classifier = None
        self.aug_features: np.ndarray | None = None   # [V-1, N, D] rotated views
        self.center: np.ndarray | None = None         # [D] centering vector

    # ------------------------------------------------------------ properties
    def __len__(self) -> int:
        return len(self.meta)

    @property
    def labels(self) -> np.ndarray:
        return self.meta["label"].fillna("").astype(str).to_numpy()

    @property
    def has_labels(self) -> bool:
        return bool((self.meta["label"].fillna("").astype(str) != "").any())

    @property
    def classes(self) -> list[str]:
        lab = self.labels
        return sorted(set(lab[lab != ""]))

    # ---------------------------------------------------------------- search
    def search(self, query: np.ndarray, k: int, exclude: int | None = None):
        """Top-k most similar items: (similarities[k], ids[k]) for one query vector."""
        sims, ids = self.index.search(query.reshape(1, -1), k + (1 if exclude is not None else 0))
        sims, ids = sims[0], ids[0]
        if exclude is not None:
            keep = ids != exclude
            sims, ids = sims[keep][:k], ids[keep][:k]
        return sims, ids

    def assign_cluster(self, query: np.ndarray) -> int | None:
        if self.centroids is None:
            return None
        d = ((self.centroids - query.reshape(1, -1)) ** 2).sum(1)
        return int(np.argmin(d))

    # ----------------------------------------------------------- persistence
    @staticmethod
    def list_databases() -> list[str]:
        if not DB_DIR.exists():
            return []
        return sorted(d.name for d in DB_DIR.iterdir()
                      if (d / "features.npy").exists() and (d / "meta.csv").exists())

    @classmethod
    def load(cls, name: str) -> "FeatureDatabase":
        import json
        d = DB_DIR / name
        features = np.load(d / "features.npy")
        meta = pd.read_csv(d / "meta.csv", keep_default_na=False, dtype={"label": str, "split": str})
        info = json.loads((d / "info.json").read_text(encoding="utf-8"))
        db = cls(name, features, meta, info, VectorIndex.from_vectors(features, d / "index.faiss"))
        if (d / "kmeans.npy").exists():
            db.centroids = np.load(d / "kmeans.npy")
        if (d / "classifier.pkl").exists():
            with open(d / "classifier.pkl", "rb") as f:
                db.classifier = pickle.load(f)
        if (d / "features_aug.npy").exists():
            db.aug_features = np.load(d / "features_aug.npy")
        if (d / "center.npy").exists():
            db.center = np.load(d / "center.npy")
        return db

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        np.save(self.dir / "features.npy", self.features)
        self.meta.to_csv(self.dir / "meta.csv", index=False)
        self.index.save(self.dir / "index.faiss")
        self.info.update(describe(self.meta))
        self.info["dim"] = int(self.features.shape[1])
        self.info["index_backend"] = self.index.backend
        dump_json(self.info, self.dir / "info.json")
        if self.centroids is not None:
            np.save(self.dir / "kmeans.npy", self.centroids)
        if self.classifier is not None:
            with open(self.dir / "classifier.pkl", "wb") as f:
                pickle.dump(self.classifier, f)
        if self.aug_features is not None:
            np.save(self.dir / "features_aug.npy", self.aug_features)
        if self.center is not None:
            np.save(self.dir / "center.npy", self.center)

    def open_collection(self, progress: Progress = None) -> ImageCollection:
        """Pixel access to the database images (needed to train the ResNet-18 baseline)."""
        return open_collection(self.info["kind"], self.info["params"], self.meta, self.name, progress)

    # ------------------------------------------------------------- building
    @classmethod
    def build(cls, collection: ImageCollection, extractor, name: str | None = None,
              n_clusters: int | None = None, batch_size: int = 256, center: bool = False,
              progress: Progress = None) -> "FeatureDatabase":
        """center: subtract the mean feature of the train images (all images if there is
        no train split) and re-normalise; the mean is saved so queries get the same transform."""
        from .analysis import fit_kmeans, fit_default_classifier
        from .features import l2_normalize

        name = name or collection.name
        t0 = time.time()
        views = extractor.embed_collection(collection, batch_size=batch_size, progress=progress, views=True)
        mu = None
        if center:
            train = (collection.meta["split"] == "train").to_numpy()
            mu = views[0][train if train.any() else slice(None)].mean(0).astype(np.float32)
            views = np.stack([l2_normalize(v - mu) for v in views])
        info = {
            "name": name, "kind": collection.kind, "params": collection.params,
            "model": getattr(extractor, "model_name", extractor.name),
            "pooling": getattr(extractor, "pooling", ""),
            "img_size": extractor.img_size,
            "flip_tta": bool(getattr(extractor, "flip_tta", False)),
            "centered": mu is not None,
            "n_views": int(len(views)),
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "extract_seconds": round(time.time() - t0, 1),
        }
        db = cls(name, views[0], collection.meta.copy(), info)
        db.aug_features = views[1:] if len(views) > 1 else None
        db.center = mu

        if progress:
            progress(1.0, "K-means 分群中…")
        k = n_clusters or (len(db.classes) if db.has_labels else 8)
        k = max(2, min(k, len(db) - 1))
        km = fit_kmeans(db.features, k)
        db.centroids = km.cluster_centers_.astype(np.float32)
        db.meta["cluster"] = km.labels_
        info["n_clusters"] = int(k)

        if db.has_labels and len(db.classes) >= 2:
            if progress:
                progress(1.0, "訓練線性分類器中…")
            db.classifier = fit_default_classifier(db)
        # rebuilding over an existing database: drop derived files that may not be re-created
        # (e.g. a classifier when the new data is unlabelled); uploaded photos are kept
        for f in ("classifier.pkl", "kmeans.npy", "index.faiss", "defect_bank.npy", "defect_config.json",
                  "features_aug.npy", "center.npy"):
            (DB_DIR / name / f).unlink(missing_ok=True)
        db.save()
        return db

    def add_items(self, vecs: np.ndarray, rows: list[dict], aug: np.ndarray | None = None) -> None:
        """Append new images (e.g. a newly photographed part) and persist.

        ``vecs`` [n, D]; ``aug`` [V-1, n, D] extra views when the database keeps them."""
        vecs = np.ascontiguousarray(vecs, dtype=np.float32)
        if self.aug_features is not None:
            aug = np.repeat(vecs[None], len(self.aug_features), 0) if aug is None else aug
            self.aug_features = np.concatenate([self.aug_features, aug.astype(np.float32)], axis=1)
        new = pd.DataFrame(rows)
        for col in self.meta.columns:
            if col not in new:
                new[col] = np.nan if pd.api.types.is_numeric_dtype(self.meta[col]) else ""
        if self.centroids is not None:
            new["cluster"] = [self.assign_cluster(v) for v in vecs]
        self.meta = pd.concat([self.meta, new[self.meta.columns]], ignore_index=True)
        self.features = np.concatenate([self.features, vecs])
        self.index.add(vecs)
        self.save()

    def upload_dir(self) -> Path:
        d = self.dir / "uploads"
        d.mkdir(parents=True, exist_ok=True)
        return d
