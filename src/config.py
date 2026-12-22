"""Project-wide paths and constants."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # harmless on Windows
DATA_DIR = Path(os.environ.get("SMART_DATA_DIR", ROOT / "data"))
DB_DIR = DATA_DIR / "db"            # one sub-folder per feature database
CACHE_DIR = DATA_DIR / "cache"      # resized-image caches
CIFAR_DIR = DATA_DIR / "cifar10"
MVTEC_DIR = DATA_DIR / "mvtec_ad"
OUTPUT_DIR = ROOT / "outputs"
EXP_DIR = OUTPUT_DIR / "experiments"

# DINOv2-Small: ViT-S/14, 384-d features (https://huggingface.co/facebook/dinov2-small)
DINO_MODEL = os.environ.get("DINO_MODEL", "facebook/dinov2-small")
IMG_SIZE = 224          # input size for global (CLS) features -> 16 x 16 patches
PATCH_VIS_SIZE = 448    # input size for patch-PCA visualisation -> 32 x 32 patches

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

MVTEC_CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
    "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
]

# Display names (Traditional Chinese) used by the web UI
LABEL_ZH = {
    # CIFAR-10
    "airplane": "飛機", "automobile": "汽車", "bird": "鳥", "cat": "貓", "deer": "鹿",
    "dog": "狗", "frog": "青蛙", "horse": "馬", "ship": "船", "truck": "卡車",
    # MVTec AD categories
    "bottle": "瓶子", "cable": "電纜", "capsule": "膠囊", "carpet": "地毯", "grid": "網格",
    "hazelnut": "榛果", "leather": "皮革", "metal_nut": "金屬螺帽", "pill": "藥丸",
    "screw": "螺絲", "tile": "磁磚", "toothbrush": "牙刷", "transistor": "電晶體",
    "wood": "木材", "zipper": "拉鍊",
    # MVTec AD screw defect types
    "good": "正常品", "manipulated_front": "前端變形", "scratch_head": "頭部刮傷",
    "scratch_neck": "頸部刮傷", "thread_side": "螺紋側面損傷", "thread_top": "螺紋頂部損傷",
    # MVTec AD metal_nut defect types
    "bent": "彎曲", "color": "變色", "flip": "翻面", "scratch": "刮傷",
}


def label_zh(name: str) -> str:
    """'screw' -> '螺絲 (screw)'; unknown names are returned unchanged."""
    zh = LABEL_ZH.get(name)
    return f"{zh} ({name})" if zh else name
