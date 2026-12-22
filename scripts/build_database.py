"""Extract DINOv2 features for a dataset and build its FAISS feature database.

Examples
--------
python scripts/build_database.py cifar10
python scripts/build_database.py mvtec --label-mode category --name mvtec_parts
python scripts/build_database.py mvtec --label-mode defect --categories screw --name mvtec_screw_defect
python scripts/build_database.py folder --folder D:/photos/parts --name my_parts
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DB_DIR, DINO_MODEL, MVTEC_DIR  # noqa: E402
from src.pipeline import build_database  # noqa: E402
from src.utils import console_progress  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="dataset", required=True)

    c = sub.add_parser("cifar10", help="CIFAR-10 (60k images, 10 classes)")
    c.add_argument("--splits", nargs="+", default=["train", "test"], choices=["train", "test"])

    m = sub.add_parser("mvtec", help="MVTec AD (5,354 images, 15 categories)")
    m.add_argument("--root", default=str(MVTEC_DIR))
    m.add_argument("--categories", nargs="*", default=None, help="default: every category found")
    m.add_argument("--label-mode", default="category", choices=["category", "defect", "binary"])

    f = sub.add_parser("folder", help="your own photos: folder/<class>/*.jpg or a flat folder")
    f.add_argument("--folder", required=True)

    for p in (c, m, f):
        p.add_argument("--name", default=None, help="database name (folder under data/db)")
        p.add_argument("--model", default=DINO_MODEL)
        p.add_argument("--pooling", default=None, choices=["cls", "mean", "cls+mean", "defect"],
                       help="default: defect (defect-region descriptor) for MVTec --label-mode defect, "
                            "cls ([CLS] token) otherwise")
        p.add_argument("--batch-size", type=int, default=256)
        p.add_argument("--clusters", type=int, default=None, help="K for K-means (default: #classes)")
        p.add_argument("--no-flip", action="store_true", help="[CLS] databases: no horizontal-flip averaging")
        p.add_argument("--no-center", action="store_true", help="[CLS] databases: no feature centering")
        p.add_argument("--no-rotations", action="store_true", help="defect databases: no rotated views")
    args = ap.parse_args(argv)

    t0 = time.time()
    if args.dataset == "cifar10":
        name = args.name or "cifar10"
    elif args.dataset == "mvtec":
        name = args.name or ("mvtec_parts" if args.label_mode == "category" else
                             f"mvtec_{'_'.join(args.categories or ['all'])}_{args.label_mode}")
    else:
        name = args.name or Path(args.folder).name
    db = build_database(args.dataset, name, cifar_splits=getattr(args, "splits", ("train", "test")),
                        mvtec_root=getattr(args, "root", MVTEC_DIR),
                        categories=getattr(args, "categories", None),
                        label_mode=getattr(args, "label_mode", "category"),
                        folder=getattr(args, "folder", None), model=args.model, pooling=args.pooling,
                        batch_size=args.batch_size, n_clusters=args.clusters, flip_tta=not args.no_flip,
                        center=not args.no_center, rotations=not args.no_rotations, progress=console_progress)
    print(f"\n完成: {DB_DIR / db.name}  ({len(db)} 張, {len(db.classes)} 類, {db.features.shape[1]} 維, "
          f"{db.info['pooling']} 特徵, 索引 {db.index.backend}, 共 {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
