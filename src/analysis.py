"""AI analysis on frozen features: clustering, 2-D projection, few-shot classifiers, metrics."""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, adjusted_rand_score, confusion_matrix,
                             normalized_mutual_info_score)

# ----------------------------------------------------------------- clustering


def fit_kmeans(X: np.ndarray, k: int, seed: int = 0, n_init: int = 4) -> KMeans:
    return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(X)


def cluster_metrics(y_true, y_pred) -> dict:
    """NMI / ARI against the true labels, plus purity (share of the majority class per cluster)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    ct = pd.crosstab(y_pred, y_true)
    return {
        "NMI": float(normalized_mutual_info_score(y_true, y_pred)),
        "ARI": float(adjusted_rand_score(y_true, y_pred)),
        "Purity": float(ct.max(axis=1).sum() / len(y_true)),
    }


def reduce_2d(X: np.ndarray, method: str = "tsne", seed: int = 0) -> np.ndarray:
    """2-D projection for scatter plots: ``tsne`` / ``umap`` / ``pca``."""
    method = method.lower()
    if method == "pca" or len(X) < 5:
        return PCA(2, random_state=seed).fit_transform(X)
    if method == "umap":
        try:
            import umap  # type: ignore
        except ImportError:
            warnings.warn("umap-learn 未安裝，改用 t-SNE")
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return umap.UMAP(n_neighbors=min(15, len(X) - 1), min_dist=0.1, metric="cosine",
                                 random_state=seed).fit_transform(X)
    from sklearn.manifold import TSNE
    Xp = PCA(min(50, X.shape[1], len(X)), random_state=seed).fit_transform(X)
    return TSNE(2, perplexity=min(30.0, (len(X) - 1) / 3), init="pca",
                random_state=seed).fit_transform(Xp)


# ------------------------------------------------------------ few-shot splits


def has_predefined_split(labels: np.ndarray, splits: np.ndarray) -> bool:
    """True if the dataset's own train/test split covers every test class in train."""
    labels = np.asarray(labels).astype(str)
    splits = np.asarray(splits).astype(str)
    lab = labels != ""
    tr, te = labels[lab & (splits == "train")], labels[lab & (splits == "test")]
    return bool(len(tr) and len(te) and set(te) <= set(tr))


def make_split(labels: np.ndarray, splits: np.ndarray, test_frac: float = 0.3,
               seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(train-pool indices, test indices) over the labelled rows.

    The dataset's own train/test split is used when every test class also
    occurs in train (CIFAR-10, MVTec parts).  Otherwise (e.g. MVTec defect
    types, which only exist in MVTec's test folder) a stratified hold-out of
    ``test_frac`` per class is drawn with a fixed seed.
    """
    labels = np.asarray(labels).astype(str)
    splits = np.asarray(splits).astype(str)
    labelled = labels != ""
    if has_predefined_split(labels, splits):
        return (np.where(labelled & (splits == "train"))[0],
                np.where(labelled & (splits == "test"))[0])

    rng = np.random.default_rng(seed)
    pool, test = [], []
    for c in np.unique(labels[labelled]):
        idx = rng.permutation(np.where(labels == c)[0])
        n_test = int(round(len(idx) * test_frac)) if len(idx) >= 2 else 0
        n_test = min(max(n_test, 1 if len(idx) >= 2 else 0), len(idx) - 1)
        test.extend(idx[:n_test])
        pool.extend(idx[n_test:])
    return np.sort(np.array(pool, dtype=int)), np.sort(np.array(test, dtype=int))


def sample_few_shot(labels: np.ndarray, pool: np.ndarray, shots: int | None,
                    seed: int = 0) -> np.ndarray:
    """``shots`` labelled images per class from ``pool`` (``None`` / 0 -> the whole pool)."""
    if not shots:
        return np.asarray(pool)
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    chosen = []
    for c in np.unique(labels[pool]):
        idx = pool[labels[pool] == c]
        chosen.extend(rng.choice(idx, size=min(shots, len(idx)), replace=False))
    return np.sort(np.array(chosen, dtype=int))


# --------------------------------------------------------------- classifiers


class KNNClassifier:
    """Cosine k-NN with similarity-weighted votes (exp(s / T)), as in DINOv2's k-NN evaluation."""

    def __init__(self, k: int = 20, temperature: float = 0.07):
        self.k, self.T = k, temperature

    def fit(self, X: np.ndarray, y) -> "KNNClassifier":
        self.X = np.ascontiguousarray(X, dtype=np.float32)
        self.classes_, self.y_ = np.unique(np.asarray(y), return_inverse=True)
        return self

    def predict_proba(self, Xq: np.ndarray, chunk: int = 2048) -> np.ndarray:
        Xq = np.atleast_2d(Xq).astype(np.float32)
        k = min(self.k, len(self.X))
        out = np.zeros((len(Xq), len(self.classes_)), np.float32)
        for s in range(0, len(Xq), chunk):
            sims = Xq[s:s + chunk] @ self.X.T
            nn = np.argpartition(-sims, k - 1, axis=1)[:, :k]
            w = np.exp((np.take_along_axis(sims, nn, 1) - 1.0) / self.T)
            block = out[s:s + chunk]
            np.add.at(block, (np.arange(len(nn))[:, None], self.y_[nn]), w)
        return out / np.clip(out.sum(1, keepdims=True), 1e-12, None)

    def predict(self, Xq: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_proba(Xq).argmax(1)]


def make_classifier(method: str = "linear", n_train: int | None = None):
    """``linear`` - multinomial logistic regression on the frozen 384-d features.
    ``knn``    - weighted k-NN (k = 20, or fewer when only a handful of shots exist)."""
    if method == "knn":
        return KNNClassifier(k=min(20, n_train or 20))
    # features are unit-norm, so a larger C (weaker L2) is needed than for raw pixels
    return LogisticRegression(C=10.0, max_iter=3000)


def fit_with_views(method: str, X: np.ndarray, y: np.ndarray, idx: np.ndarray,
                   X_aug: np.ndarray | None = None):
    """Fit on rows ``idx``; with ``X_aug`` [V-1, N, D] every view is an extra training sample."""
    Xtr, ytr = X[idx], y[idx]
    if X_aug is not None and len(X_aug):
        Xtr = np.concatenate([Xtr] + [A[idx] for A in X_aug])
        ytr = np.concatenate([ytr] * (1 + len(X_aug)))
    return make_classifier(method, len(Xtr)).fit(Xtr, ytr)


def predict_proba_views(clf, views: np.ndarray) -> np.ndarray:
    """Class probabilities averaged over views ``[V, n, D]`` (test-time augmentation)."""
    return np.mean([clf.predict_proba(v) for v in views], axis=0)


def run_few_shot(X: np.ndarray, labels: np.ndarray, pool: np.ndarray, test: np.ndarray,
                 shots: int | None, seed: int = 0, method: str = "linear",
                 X_aug: np.ndarray | None = None) -> dict:
    """Sample ``shots`` labelled images per class, train, evaluate on ``test``.

    ``X_aug`` [V-1, N, D] (rotated views of every image) augments the training
    set and the test predictions are averaged over all views."""
    labels = np.asarray(labels)
    train_idx = sample_few_shot(labels, pool, shots, seed)
    t0 = time.time()
    clf = fit_with_views(method, X, labels, train_idx, X_aug)
    if X_aug is not None and len(X_aug):
        views = np.concatenate([X[None, test]] + [A[None, test] for A in X_aug])
        pred = clf.classes_[predict_proba_views(clf, views).argmax(1)]
    else:
        pred = clf.predict(X[test])
    return {
        "classifier": clf, "train_idx": train_idx, "y_pred": pred,
        "accuracy": float(accuracy_score(labels[test], pred)),
        "seconds": time.time() - t0,
    }


def fit_default_classifier(db):
    """Linear classifier on every labelled train row of a database (used for instant predictions)."""
    pool, _ = make_split(db.labels, db.meta["split"].to_numpy())
    return fit_with_views("linear", db.features, db.labels, pool, db.aug_features)


def confusion(y_true, y_pred, classes) -> pd.DataFrame:
    return pd.DataFrame(confusion_matrix(y_true, y_pred, labels=classes), index=classes, columns=classes)


# ---------------------------------------------------------------- retrieval


def precision_at_k(db_X: np.ndarray, db_y: np.ndarray, q_X: np.ndarray, q_y: np.ndarray,
                   ks=(1, 5, 10), exclude_self: bool = False) -> dict:
    """Mean Precision@K: share of the K nearest database images whose label equals the query's.

    With ``exclude_self`` the queries are the database itself and each query's
    own entry is skipped (leave-one-out).
    """
    from .vector_db import VectorIndex

    index = VectorIndex.from_vectors(db_X)
    kmax = max(ks) + (1 if exclude_self else 0)
    _, ids = index.search(q_X, kmax)
    if exclude_self:
        own = np.arange(len(q_X))[:, None]
        ids = np.array([row[row != o[0]][:max(ks)] for row, o in zip(ids, own)])
    hits = np.asarray(db_y)[ids] == np.asarray(q_y)[:, None]
    return {f"P@{k}": float(hits[:, :k].mean()) for k in ks}
