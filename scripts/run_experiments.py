"""Experiments of section 5 of the project description.

1. Few-shot classification - 1 / 5 / 10 labelled images per class and all labels:
   DINOv2 features + linear classifier (and k-NN)  vs.  supervised ResNet-18
   (fine-tuned from ImageNet and trained from scratch) on the same images.
2. Retrieval quality - Precision@K (test images as queries, train images as gallery),
   DINOv2 vs. ImageNet ResNet-18 features.
3. Clustering quality - K-means with K = #classes, NMI / ARI / purity.

Results go to outputs/experiments/<db>/ (CSV, summary.md, figures).

Example
-------
python scripts/run_experiments.py --db cifar10
python scripts/run_experiments.py --db mvtec_parts --resnet-epochs 15
python scripts/run_experiments.py --db mvtec_screw_defect --seeds 5
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.analysis import (cluster_metrics, fit_kmeans, has_predefined_split,  # noqa: E402
                          make_split, precision_at_k, reduce_2d, run_few_shot, sample_few_shot)
from src.config import EXP_DIR  # noqa: E402
from src.utils import console_progress, ensure_dir, markdown_table  # noqa: E402
from src.vector_db import FeatureDatabase  # noqa: E402

CLF_NAMES = {"linear": "Linear", "knn": "k-NN"}
RESNET_NAMES = {"imagenet": "ResNet-18 (ImageNet fine-tune)", "scratch": "ResNet-18 (scratch)"}


def shots_label(s: int) -> str:
    return "all" if s == 0 else str(s)


def centered(X: np.ndarray, db: FeatureDatabase) -> np.ndarray:
    """Same centering rule as the database build: train-image mean (all images if no train split)."""
    from src.features import l2_normalize

    train = (db.meta["split"] == "train").to_numpy()
    return l2_normalize(X - X[train if train.any() else slice(None)].mean(0))


def cached_features(name: str, make, db: FeatureDatabase, out_dir: Path) -> np.ndarray:
    cache = out_dir / f"{name}.npy"
    if cache.exists():
        feats = np.load(cache)
        if len(feats) == len(db):
            return feats
    feats = make()
    np.save(cache, feats)
    return feats


def resnet18_features(db: FeatureDatabase, coll, out_dir: Path) -> np.ndarray:
    """ImageNet ResNet-18 features with the same flip averaging + centering as the DINOv2 ones."""
    from src.features import ResNet18Extractor

    raw = cached_features("resnet18_imagenet_flip_features", lambda: ResNet18Extractor(flip_tta=True)
                          .embed_collection(coll, progress=console_progress), db, out_dir)
    return centered(raw, db)


def cls_features(db: FeatureDatabase, coll, out_dir: Path) -> np.ndarray:
    """Global [CLS] features (flip-averaged, centered) of a defect database's images, for comparison."""
    from src.features import DinoV2Extractor

    raw = cached_features("dinov2_cls_flip_features", lambda: DinoV2Extractor(db.info["model"], flip_tta=True)
                          .embed_collection(coll, progress=console_progress), db, out_dir)
    return centered(raw, db)


def few_shot_experiment(args, db, coll, feature_sets: dict, out_dir) -> pd.DataFrame:
    from src.baseline import predict_resnet18, train_resnet18

    labels, splits = db.labels, db.meta["split"].to_numpy()
    predefined = has_predefined_split(labels, splits)
    resnet_size = int(db.info.get("img_size", 224))
    rot = db.aug_features is not None     # defect databases: rotations for DINOv2 -> also for ResNet
    csv = out_dir / "fewshot_runs.csv"
    rows = []
    for shots in args.shots:
        # an official split gives one "all labels" run; a random hold-out is redrawn per seed
        seeds = [0] if (shots == 0 and predefined) else list(range(args.seeds))
        for seed in seeds:
            pool, test = make_split(labels, splits, seed=seed)
            classes = sorted(set(labels[pool]))
            for feat_name, (X, X_aug) in feature_sets.items():
                for method in args.classifiers:
                    r = run_few_shot(X, labels, pool, test, shots or None, seed, method, X_aug)
                    name = f"{feat_name} + {CLF_NAMES[method]}"
                    rows.append({"method": name, "shots": shots_label(shots), "seed": seed,
                                 "n_train": len(r["train_idx"]), "accuracy": r["accuracy"],
                                 "train_seconds": round(r["seconds"], 2)})
                    print(f"  shots={shots_label(shots):>3} seed={seed} {name:<40} acc={r['accuracy']:.4f}")
            for init in args.resnet:
                train_idx = sample_few_shot(labels, pool, shots or None, seed)  # same images as above
                t0 = time.time()
                model = train_resnet18(coll, train_idx, labels[train_idx], classes, init=init,
                                       epochs=args.resnet_epochs, min_steps=args.resnet_min_steps,
                                       batch_size=args.resnet_batch, img_size=resnet_size, seed=seed,
                                       rot90=rot, progress=console_progress)
                pred = predict_resnet18(model, coll, test, classes, img_size=resnet_size,
                                        tta="rot4" if rot else "flip")
                acc = float((pred == labels[test]).mean())
                rows.append({"method": RESNET_NAMES[init], "shots": shots_label(shots), "seed": seed,
                             "n_train": len(train_idx), "accuracy": acc,
                             "train_seconds": round(time.time() - t0, 2)})
                print(f"  shots={shots_label(shots):>3} seed={seed} {RESNET_NAMES[init]:<40} acc={acc:.4f}")
                del model
            pd.DataFrame(rows).to_csv(csv, index=False)   # keep partial results of long runs
    return pd.DataFrame(rows)


def summarise_few_shot(runs: pd.DataFrame, shots_order: list[str]) -> pd.DataFrame:
    g = runs.groupby(["method", "shots"])["accuracy"].agg(["mean", "std", "count"]).reset_index()
    g["std"] = g["std"].fillna(0.0)
    g["shots"] = pd.Categorical(g["shots"], shots_order, ordered=True)
    return g.sort_values(["method", "shots"]).reset_index(drop=True)


def plot_few_shot(summary: pd.DataFrame, shots_order: list[str], title: str, path: Path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = {s: i for i, s in enumerate(shots_order)}
    for method, d in summary.groupby("method", sort=False):
        d = d.sort_values("shots")
        xs = [x[s] for s in d["shots"]]
        ax.errorbar(xs, d["mean"] * 100, yerr=d["std"] * 100, marker="o", capsize=4, label=method)
    ax.set_xticks(range(len(shots_order)), [s if s == "all" else f"{s}-shot" for s in shots_order])
    ax.set_xlabel("labelled images per class")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_embeddings(feats: dict[str, np.ndarray], labels: np.ndarray, path: Path, seed: int = 0):
    classes = sorted(set(labels))
    cmap = plt.get_cmap("tab20" if len(classes) > 10 else "tab10")
    fig, axes = plt.subplots(1, len(feats), figsize=(6 * len(feats), 5.5))
    axes = np.atleast_1d(axes)
    for ax, (name, X) in zip(axes, feats.items()):
        Z = reduce_2d(X, "tsne", seed)
        for i, c in enumerate(classes):
            m = labels == c
            ax.scatter(Z[m, 0], Z[m, 1], s=4, color=cmap(i % cmap.N), label=c)
        ax.set_title(f"t-SNE of {name} features")
        ax.set_xticks([]), ax.set_yticks([])
    axes[-1].legend(markerscale=3, fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", required=True, help="database name under data/db")
    ap.add_argument("--shots", type=int, nargs="+", default=[1, 5, 10, 0], help="0 = all labels")
    ap.add_argument("--seeds", type=int, default=3, help="random draws of the few-shot subsets")
    ap.add_argument("--classifiers", nargs="+", default=["linear", "knn"], choices=["linear", "knn"])
    ap.add_argument("--resnet", nargs="*", default=["imagenet", "scratch"],
                    help="ResNet-18 baselines: imagenet and/or scratch; empty or 'none' to skip")
    ap.add_argument("--resnet-epochs", type=int, default=10)
    ap.add_argument("--resnet-min-steps", type=int, default=200)
    ap.add_argument("--resnet-batch", type=int, default=128)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 5, 10])
    ap.add_argument("--cluster-max", type=int, default=10000, help="max images for clustering")
    ap.add_argument("--tsne-max", type=int, default=3000, help="max images in the t-SNE figure")
    ap.add_argument("--skip", nargs="*", default=[], choices=["fewshot", "retrieval", "clustering"])
    args = ap.parse_args(argv)
    args.resnet = [r for r in args.resnet if r != "none"]

    db = FeatureDatabase.load(args.db)
    out_dir = ensure_dir(EXP_DIR / args.db)
    labels = db.labels
    pool, test = make_split(labels, db.meta["split"].to_numpy())
    classes = sorted(set(labels[pool]))
    print(f"資料庫 {args.db}: {len(db)} 筆, {len(classes)} 類, train pool {len(pool)}, test {len(test)}")
    defect_db = db.info.get("pooling") == "defect"
    need_pixels = bool(args.resnet and "fewshot" not in args.skip) or defect_db or \
        bool({"retrieval", "clustering"} - set(args.skip))
    coll = db.open_collection(progress=console_progress) if need_pixels else None

    # feature sets compared by the DINOv2 classifiers / retrieval / clustering
    # name -> (features [N, D], extra views [V-1, N, D] or None)
    if defect_db:
        print("擷取 DINOv2 [CLS] 對照特徵（瑕疵資料庫）")
        feature_sets = {"DINOv2 defect-region": (db.features, db.aug_features),
                        "DINOv2 [CLS]": (cls_features(db, coll, out_dir), None)}
    else:
        feature_sets = {"DINOv2": (db.features, None)}

    shots_order = [shots_label(s) for s in args.shots]
    report = {"db": args.db, "n_images": len(db), "classes": classes, "n_pool": int(len(pool)),
              "n_test": int(len(test)), "args": vars(args)}
    predefined = has_predefined_split(labels, db.meta["split"].to_numpy())
    split_note = "資料集官方 train/test 切分" if predefined else \
        f"每類分層隨機抽 30% 為測試集，每個種子重新抽（{args.seeds} 次）；檢索與分群使用種子 0 的切分"
    report["split"] = split_note
    md = [f"# 實驗結果：{args.db}", "",
          f"- 影像 {len(db)} 張、{len(classes)} 類；訓練池 {len(pool)} 張、測試 {len(test)} 張",
          f"- 切分：{split_note}",
          f"- 特徵：{db.info.get('model')}（{db.info.get('pooling')}，{db.features.shape[1]} 維）；"
          f"ResNet-18 輸入 {db.info.get('img_size', 224)} px",
          "- 增強：" + ("DINOv2 瑕疵特徵與 ResNet-18 皆使用 4 個旋轉方向（訓練擴增＋測試平均），記憶庫保留全部正常品 patch"
                       if defect_db else "DINOv2 與 ResNet-18 特徵皆做水平翻轉平均＋置中（減訓練影像平均特徵）；"
                                         "ResNet-18 分類器測試時做翻轉平均"), ""]

    # 1. few-shot ---------------------------------------------------------
    if "fewshot" not in args.skip:
        print("\n[1] 少樣本分類")
        runs = few_shot_experiment(args, db, coll, feature_sets, out_dir)
        summary = summarise_few_shot(runs, shots_order)
        summary.to_csv(out_dir / "fewshot_summary.csv", index=False)
        plot_few_shot(summary, shots_order, f"Few-shot classification - {args.db}",
                      out_dir / "fewshot_accuracy.png")
        pivot = summary.assign(cell=lambda d: d.apply(
            lambda r: f"{r['mean'] * 100:.2f} ± {r['std'] * 100:.2f}", axis=1)) \
            .pivot(index="method", columns="shots", values="cell").reset_index()
        pivot.columns = ["method"] + [f"{c}-shot" if c != "all" else "all" for c in pivot.columns[1:]]
        md += ["## 1. 少樣本分類準確率 (%)，平均 ± 標準差", "", markdown_table(pivot), "",
               "![few-shot](fewshot_accuracy.png)", ""]
        report["fewshot"] = summary.assign(shots=summary["shots"].astype(str)).to_dict("records")

    feats = {n: X for n, (X, _) in feature_sets.items()}
    if {"retrieval", "clustering"} - set(args.skip):
        print("\n擷取 ResNet-18 (ImageNet) 對照特徵")
        feats["ResNet-18 (ImageNet)"] = resnet18_features(db, coll, out_dir)

    # 2. retrieval --------------------------------------------------------
    if "retrieval" not in args.skip:
        print("\n[2] 相似影像檢索 Precision@K")
        rows = [{"features": n, **precision_at_k(X[pool], labels[pool], X[test], labels[test], args.ks)}
                for n, X in feats.items()]
        ret = pd.DataFrame(rows)
        ret.to_csv(out_dir / "retrieval.csv", index=False)
        print(ret.to_string(index=False))
        md += ["## 2. 相似影像檢索（查詢 = 測試集，資料庫 = 訓練池）", "", markdown_table(ret), ""]
        report["retrieval"] = rows

    # 3. clustering -------------------------------------------------------
    if "clustering" not in args.skip:
        print("\n[3] K-means 分群 NMI / ARI")
        lab_idx = np.where(labels != "")[0]
        rng = np.random.default_rng(0)
        if len(lab_idx) > args.cluster_max:
            lab_idx = np.sort(rng.choice(lab_idx, args.cluster_max, replace=False))
        rows = []
        for n, X in feats.items():
            km = fit_kmeans(X[lab_idx], len(classes), seed=0, n_init=10)
            rows.append({"features": n, **cluster_metrics(labels[lab_idx], km.labels_)})
        clu = pd.DataFrame(rows)
        clu.to_csv(out_dir / "clustering.csv", index=False)
        print(clu.to_string(index=False))
        md += [f"## 3. K-means 分群（K = {len(classes)}，{len(lab_idx)} 張）", "", markdown_table(clu), ""]
        report["clustering"] = rows

        print("繪製 t-SNE 圖…")
        t_idx = lab_idx if len(lab_idx) <= args.tsne_max else \
            np.sort(rng.choice(lab_idx, args.tsne_max, replace=False))
        plot_embeddings({n: X[t_idx] for n, X in feats.items()}, labels[t_idx], out_dir / "tsne.png")
        md += ["![t-SNE](tsne.png)", ""]

    (out_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")
    (out_dir / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str),
                                          encoding="utf-8")
    print(f"\n結果已存到 {out_dir}")


if __name__ == "__main__":
    main()
