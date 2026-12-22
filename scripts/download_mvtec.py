"""Download MVTec AD from MVTec's official server and extract it into data/mvtec_ad.

The dataset is released under CC BY-NC-SA 4.0 (non-commercial use only):
https://www.mvtec.com/company/research/datasets/mvtec-ad

Each category is a separate archive, so you can fetch only what you need:

python scripts/download_mvtec.py                       # all 15 categories (~4.9 GB)
python scripts/download_mvtec.py --categories screw metal_nut
python scripts/download_mvtec.py --archive D:/downloads/screw.tar.xz   # already downloaded
"""
from __future__ import annotations

import argparse
import sys
import tarfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_DIR, MVTEC_CATEGORIES, MVTEC_DIR  # noqa: E402
from src.data import find_mvtec_categories  # noqa: E402

BASE_URL = "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/{}.tar.xz"


def download(url: str, dest: Path) -> Path:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            pct = f"{done / total * 100:5.1f}%" if total else ""
            print(f"\r  {dest.name}: {done / 2**20:8.1f} MB {pct}", end="", flush=True)
    print()
    tmp.replace(dest)
    return dest


def extract(archive: Path, out: Path) -> None:
    print(f"  解壓 {archive.name} -> {out}")
    with tarfile.open(archive, "r:xz") as tar:
        tar.extractall(out, filter="data")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--categories", nargs="+", default=MVTEC_CATEGORIES, choices=MVTEC_CATEGORIES)
    ap.add_argument("--archive", nargs="+", type=Path, help="extract local .tar.xz files instead")
    ap.add_argument("--out", type=Path, default=MVTEC_DIR)
    ap.add_argument("--keep-archives", action="store_true", help="keep the .tar.xz files after extraction")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.archive:
        for a in args.archive:
            extract(a, args.out)
    else:
        have = set(find_mvtec_categories(args.out))
        dl_dir = DATA_DIR / "downloads"
        dl_dir.mkdir(parents=True, exist_ok=True)
        for cat in args.categories:
            if cat in have:
                print(f"  {cat}: 已存在，略過")
                continue
            archive = dl_dir / f"{cat}.tar.xz"
            if not archive.exists():
                download(BASE_URL.format(cat), archive)
            extract(archive, args.out)
            if not args.keep_archives:
                archive.unlink()
    print(f"完成，可用類別: {find_mvtec_categories(args.out)}")


if __name__ == "__main__":
    main()
