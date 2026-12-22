"""One entry point to build a feature database, shared by the CLI and the web UI."""
from __future__ import annotations

from .config import DINO_MODEL, IMG_SIZE, MVTEC_DIR
from .data import load_cifar10, load_folder, load_mvtec, load_mvtec_normals
from .vector_db import FeatureDatabase


def build_database(kind: str, name: str, *, cifar_splits=("train", "test"), mvtec_root=MVTEC_DIR,
                   categories=None, label_mode: str = "category", folder=None,
                   model: str = DINO_MODEL, pooling: str | None = None, batch_size: int = 256,
                   n_clusters: int | None = None, flip_tta: bool = True, center: bool = True,
                   rotations: bool = True, base_extractor=None, progress=None) -> FeatureDatabase:
    """kind: ``cifar10`` | ``mvtec`` | ``folder``.

    pooling defaults to ``defect`` (defect-region descriptor, 448 px) for MVTec
    defect-type databases and to ``cls`` (global [CLS] token, 224 px) otherwise.

    Global ([CLS]) databases: ``flip_tta`` averages each feature with that of the
    mirrored image and ``center`` subtracts the train-image mean feature
    (CIFAR-10 1-shot 70.1 -> 72.1 %, both keep 384-d).
    Defect databases: full normal-patch memory bank and, with ``rotations``,
    4 rotated views for augmentation / averaging.
    """
    from .features import DinoV2Extractor

    pooling = pooling or ("defect" if kind == "mvtec" and label_mode == "defect" else "cls")
    use_flip = flip_tta and pooling != "defect"
    base = base_extractor
    want_pool = "cls" if pooling == "defect" else pooling
    if base is None or base.model_name != model or base.pooling != want_pool or base.flip_tta != use_flip:
        base = DinoV2Extractor(model, pooling=want_pool, flip_tta=use_flip)

    ext = base
    size = IMG_SIZE
    if pooling == "defect":
        if kind != "mvtec":
            raise ValueError("defect pooling needs MVTec AD (normal train images as reference)")
        from .defect import DEFECT_SIZE, DefectExtractor
        size = DEFECT_SIZE
        ext = DefectExtractor(base, size, rotations=(0, 1, 2, 3) if rotations else (0,))
        batch_size = min(batch_size, 32)

    if kind == "cifar10":
        coll = load_cifar10(cifar_splits, name)
    elif kind == "mvtec":
        coll = load_mvtec(mvtec_root, categories, label_mode, name, size=size, progress=progress)
    elif kind == "folder":
        coll = load_folder(folder, name, progress=progress)
    else:
        raise ValueError(kind)

    if pooling == "defect":
        normals = load_mvtec_normals(mvtec_root, coll.params["categories"], size, progress)
        ext.fit(normals, progress=progress)

    db = FeatureDatabase.build(coll, ext, name=name, n_clusters=n_clusters, batch_size=batch_size,
                               center=center and pooling != "defect", progress=progress)
    if pooling == "defect":
        ext.save(db.dir)
        db.meta["anomaly_score"] = ext.image_scores(coll)
        db.save()
    return db


def query_extractor(db: FeatureDatabase, base_extractor):
    """The extractor that turns a query photo into the same feature space as ``db``.

    ``base_extractor`` must be a DinoV2Extractor matching ``db.info`` (model, pooling, flip)."""
    if db.info.get("pooling") == "defect":
        from .defect import DefectExtractor
        return DefectExtractor.load(db.dir, base_extractor)
    if db.center is not None:
        from .features import CenteredExtractor
        return CenteredExtractor(base_extractor, db.center)
    return base_extractor
