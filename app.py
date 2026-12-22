"""自監督基礎模型之工業影像特徵分析系統 - Streamlit web UI.

Run:  streamlit run app.py
"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.analysis import (cluster_metrics, confusion, fit_kmeans, has_predefined_split,  # noqa: E402
                          make_split, predict_proba_views, reduce_2d, run_few_shot)
from src.config import (DB_DIR, DINO_MODEL, EXP_DIR, MVTEC_CATEGORIES, MVTEC_DIR,  # noqa: E402
                        label_zh)
from src.data import find_mvtec_categories, open_image, to_ref  # noqa: E402
from src.vector_db import FeatureDatabase  # noqa: E402

st.set_page_config(page_title="工業影像特徵分析系統", page_icon="🔩", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2.2rem;}
.pipeline {display:flex; gap:.45rem; align-items:stretch; flex-wrap:wrap; margin:.3rem 0 1.1rem;}
.pipeline .step {flex:1; min-width:130px; background:linear-gradient(135deg,#1F4E79,#2E75B6);
  color:#fff; border-radius:10px; padding:.5rem .75rem; font-size:.78rem; line-height:1.35;}
.pipeline .step b {display:block; font-size:.92rem; margin-bottom:.1rem;}
.pipeline .arrow {align-self:center; color:#2E75B6; font-weight:700; font-size:1.2rem;}
.card-cap {font-size:.8rem; line-height:1.3; text-align:center; margin:-.3rem 0 .7rem;}
.sim {display:inline-block; padding:0 .45rem; border-radius:8px; color:#fff; font-weight:600;}
[data-testid="stMain"] [data-testid="stMetricValue"] {font-size:1.55rem;}
[data-testid="stMetricDelta"] div {white-space:normal; overflow:visible; text-overflow:clip;}
</style>
""", unsafe_allow_html=True)

IMG_TYPES = ["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"]


# ============================================================ cached resources

@st.cache_resource(show_spinner="載入 DINOv2 模型中…")
def get_extractor(model: str, pooling: str, flip_tta: bool = False):
    from src.features import DinoV2Extractor
    return DinoV2Extractor(model, pooling=pooling, flip_tta=flip_tta)


def db_stamp(name: str) -> float:
    return (DB_DIR / name / "meta.csv").stat().st_mtime


@st.cache_resource(show_spinner="載入特徵資料庫中…", max_entries=4)
def get_db(name: str, stamp: float) -> FeatureDatabase:
    return FeatureDatabase.load(name)


@st.cache_data(max_entries=4000, show_spinner=False)
def thumb(ref: str, size: int = 192) -> np.ndarray:
    im = open_image(ref)
    im.thumbnail((size, size), Image.LANCZOS)
    if max(im.size) < size:                         # CIFAR: 32 x 32 -> enlarge for display
        s = size / max(im.size)
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    return np.asarray(im)


@st.cache_resource(show_spinner="載入特徵擷取設定…", max_entries=8)
def get_query_extractor(name: str, stamp: float):
    """Query photos -> the database's feature space (same pooling, flip averaging, centering,
    or defect-region descriptor with its normal-patch memory bank)."""
    from src.pipeline import query_extractor
    d = get_db(name, stamp)
    pooling = d.info.get("pooling", "cls") or "cls"
    base = get_extractor(d.info.get("model", DINO_MODEL), "cls" if pooling == "defect" else pooling,
                         bool(d.info.get("flip_tta", False)))
    return query_extractor(d, base)


def extractor_for(db: FeatureDatabase):
    return get_query_extractor(db.name, db_stamp(db.name))


def embed_views(db: FeatureDatabase, images: list) -> np.ndarray:
    """``[V, n, D]``: view 0 is the indexed feature; defect databases add 3 rotated views."""
    return extractor_for(db).embed_views_pil(images)


def stored_views(db: FeatureDatabase, rows: list[int]) -> np.ndarray:
    """``[V, n, D]`` of database rows, exactly as stored when the database was built."""
    v = db.features[rows][None]
    return v if db.aug_features is None else np.concatenate([v, db.aug_features[:, rows]], axis=0)


def aug_of(views: np.ndarray, db: FeatureDatabase):
    return views[1:] if db.aug_features is not None else None


def read_upload(f) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(io.BytesIO(f.getvalue()))).convert("RGB")


def lz(name) -> str:
    return label_zh(str(name)) if str(name) else "（未標註）"


@st.cache_data(show_spinner=False, max_entries=8)
def sim_levels(name: str, stamp: float) -> tuple[float, float]:
    """Badge thresholds taken from the database itself, because the similarity scale differs per
    database (centred [CLS] vs. defect features): median and 10th percentile of each image's
    similarity to its nearest other image, over up to 1,000 sampled images."""
    d = get_db(name, stamp)
    rows = np.random.default_rng(0).choice(len(d), min(1000, len(d)), replace=False)
    sims, ids = d.index.search(d.features[rows], 2)
    nn = np.where(ids[:, 0] == rows, sims[:, 1], sims[:, 0])     # skip the image itself
    return float(np.median(nn)), float(np.quantile(nn, 0.1))


def sim_badge(s: float, levels: tuple[float, float]) -> str:
    hi, lo = levels
    colour = "#2E7D32" if s >= hi else "#F9A825" if s >= lo else "#C62828"
    return f'<span class="sim" style="background:{colour}">{s:.3f}</span>'


def image_grid(items: list[tuple[np.ndarray, str]], n_cols: int = 5):
    for start in range(0, len(items), n_cols):
        cols = st.columns(n_cols)
        for col, (img, cap) in zip(cols, items[start:start + n_cols]):
            with col:
                st.image(img, width="stretch")
                st.markdown(f'<div class="card-cap">{cap}</div>', unsafe_allow_html=True)


def progress_bar():
    bar = st.progress(0.0, text="準備中…")
    return lambda f, msg: bar.progress(float(min(max(f, 0.0), 1.0)), text=msg)


# ================================================================== sidebar

st.sidebar.title("🔩 工業影像特徵分析系統")
st.sidebar.caption("DINOv2 自監督特徵 · FAISS 向量索引 · 少樣本分類")
dbs = FeatureDatabase.list_databases()
db: FeatureDatabase | None = None
if dbs:
    # The selectbox keeps its choice under its key. Passing a changing `index` instead would give the
    # widget a new identity on the next run, which drops the user's next pick (the "click twice" bug).
    # The choice is seeded from ?db=<name> in the URL (shareable link), or from a switch that the
    # build page requests: session state of a keyed widget may only be set before it is drawn.
    pending = st.session_state.pop("db_switch_to", None)
    if pending in dbs:
        st.session_state["db_name"] = pending
        st.toast(f"已建立並切換到資料庫 {pending}", icon="✅")
    elif st.session_state.get("db_name") not in dbs:
        q = st.query_params.get("db")
        st.session_state["db_name"] = q if q in dbs else dbs[0]
    name = st.sidebar.selectbox("特徵資料庫", dbs, key="db_name")
    db = get_db(name, db_stamp(name))
    info = db.info
    c1, c2 = st.sidebar.columns(2)
    c1.metric("影像數", f"{len(db):,}")
    c2.metric("類別數", len(db.classes) if db.has_labels else "—")
    c1.metric("特徵維度", db.features.shape[1])
    c2.metric("分群數 K", info.get("n_clusters", "—"))
    with st.sidebar.expander("資料庫資訊"):
        import torch
        st.write(f"**模型**：{info.get('model')}（{info.get('pooling')}）")
        st.write(f"**索引**：{db.index.backend} · {len(db.index):,} 筆向量（餘弦相似度）")
        st.write(f"**資料來源**：{info.get('kind')} · 建立於 {info.get('built_at')}")
        st.write(f"**運算裝置**：{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
else:
    st.sidebar.warning("尚未建立任何特徵資料庫，請到「🗂️ 資料庫管理」分頁建立。")

top_k = st.sidebar.slider("以圖搜圖：回傳前 K 張", 1, 30, 10)

# ==================================================================== header

st.title("自監督基礎模型之工業影像特徵分析系統")
st.markdown("""
<div class="pipeline">
 <div class="step"><b>① 影像輸入</b>上傳零件照片或載入資料集</div><div class="arrow">➜</div>
 <div class="step"><b>② 特徵擷取</b>DINOv2-Small · 384 維特徵</div><div class="arrow">➜</div>
 <div class="step"><b>③ 特徵資料庫</b>FAISS 向量索引</div><div class="arrow">➜</div>
 <div class="step"><b>④ AI 分析</b>相似檢索 · 分群 · 少樣本分類</div><div class="arrow">➜</div>
 <div class="step"><b>⑤ 網頁介面</b>Streamlit 結果與圖表</div>
</div>
""", unsafe_allow_html=True)

tabs = st.tabs(["🔍 以圖搜圖", "🧩 特徵分群", "🏷️ 少樣本分類", "🎨 特徵視覺化", "📊 實驗結果", "🗂️ 資料庫管理"])


def need_db() -> bool:
    if db is None:
        st.info("請先到「🗂️ 資料庫管理」分頁建立特徵資料庫（例如 CIFAR-10 或 MVTec AD）。")
        return False
    return True


def pick_from_db(key: str, n: int = 1) -> list[int]:
    """Class filter + 'random' button; returns database row indices kept in session state."""
    labels = db.labels
    opts = ["全部"] + db.classes if db.has_labels else ["全部"]
    c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
    cls = c1.selectbox("類別", opts, format_func=lambda c: c if c == "全部" else lz(c), key=f"{key}_cls")
    pool = np.arange(len(db)) if cls == "全部" else np.where(labels == cls)[0]
    state = f"{key}_idx"
    if c2.button("🎲 隨機抽樣", key=f"{key}_btn", width="stretch") \
            or st.session_state.get(f"{state}_for") != (db.name, cls, n):
        rng = np.random.default_rng()
        st.session_state[state] = rng.choice(pool, size=min(n, len(pool)), replace=False).tolist()
        st.session_state[f"{state}_for"] = (db.name, cls, n)
    return st.session_state[state]


# ============================================================ 1. image search

with tabs[0]:
    if need_db():
        st.subheader("相似影像檢索（以圖搜圖）")
        st.caption("將查詢照片轉成 DINOv2 特徵，在 FAISS 索引中以餘弦相似度找出最相近的前 K 張，"
                   "並同時回報所屬群集與預測類別。")
        left, right = st.columns([1, 2.6], gap="large")
        query_img, exclude, uploaded = None, None, None
        with left:
            src = st.segmented_control("查詢影像來源", ["上傳照片", "資料庫抽樣"], default="上傳照片",
                                       required=True, key="search_src")
            if src == "上傳照片":
                uploaded = st.file_uploader("上傳零件照片", type=IMG_TYPES, key="search_upload")
                if uploaded:
                    query_img = read_upload(uploaded)
            else:
                idx = pick_from_db("search")[0]
                query_img, exclude = open_image(db.meta.at[idx, "ref"]), idx
            if query_img is not None:
                cap = f"資料庫 #{exclude} · {lz(db.labels[exclude])}" if exclude is not None else "查詢照片"
                st.image(query_img, caption=cap, width="stretch")

        if query_img is None:
            right.info("⬅️ 上傳一張照片，或從資料庫隨機抽一張作為查詢。")
        else:
            ext = extractor_for(db)
            t0 = time.perf_counter()
            # a database sample reuses its stored vectors (same preprocessing as the build)
            qv = stored_views(db, [exclude]) if exclude is not None else embed_views(db, [query_img])
            q = qv[0, 0]
            sims, ids = db.search(q, top_k, exclude=exclude)
            elapsed = (time.perf_counter() - t0) * 1000

            with left:
                st.markdown("##### 分析結果")
                if db.has_labels:
                    labs = db.labels[ids]
                    w = np.exp((sims - 1) / 0.07) * (labs != "")
                    votes = pd.Series(w, index=labs).groupby(level=0).sum().sort_values(ascending=False)
                    if db.classifier is not None:
                        proba = predict_proba_views(db.classifier, qv)[0]
                        best = int(np.argmax(proba))
                        st.metric("預測類別（線性分類器）", lz(db.classifier.classes_[best]),
                                  f"信心 {proba[best]:.1%}", delta_color="off", delta_arrow="off")
                    if votes.sum() > 0:
                        st.metric(f"k-NN 投票（前 {len(ids)} 張）", lz(votes.index[0]),
                                  f"票數占比 {votes.iloc[0] / votes.sum():.1%}", delta_color="off", delta_arrow="off")
                cid = db.assign_cluster(q)
                if cid is not None and "cluster" in db.meta:
                    members = db.meta["cluster"] == cid
                    txt = f"共 {int(members.sum()):,} 張"
                    if db.has_labels:
                        top = pd.Series(db.labels[members.to_numpy()]).value_counts()
                        if len(top):
                            txt += f"，多數為 {lz(top.index[0])}（{top.iloc[0] / top.sum():.0%}）"
                    st.metric("所屬群集（K-means）", f"群集 {cid}", txt, delta_color="off", delta_arrow="off")
                step = "檢索（使用已存特徵）" if exclude is not None else "特徵擷取＋檢索"
                st.caption(f"{step}耗時 {elapsed:.0f} ms（{len(db):,} 筆資料）")

                score = None
                if db.info.get("pooling") == "defect":
                    from src.defect import heatmap_overlay
                    grid, score, arr = ext.anomaly_map(query_img)
                    all_scores = pd.to_numeric(db.meta["anomaly_score"], errors="coerce")
                    good = all_scores[db.labels == "good"].dropna()
                    ref = float(good.quantile(0.95)) if len(good) else None
                    note = f"正常品 95 百分位 {ref:.3f}" if ref else ""
                    st.metric("異常分數（最異常區塊）", f"{score:.3f}",
                              ("高於" if ref and score > ref else "低於") + note if ref else None,
                              delta_color="inverse" if ref and score > ref else "normal", delta_arrow="off")
                    vmax = float(all_scores.max())
                    st.image(heatmap_overlay(arr, grid, vmax), width="stretch",
                             caption="瑕疵熱圖：與正常品 patch 差異越大越紅")

                if uploaded is not None:
                    with st.expander("➕ 新零件入庫：將此照片加入資料庫"):
                        guess = ""
                        if db.classifier is not None:
                            guess = str(db.classifier.classes_[predict_proba_views(db.classifier, qv)[0].argmax()])
                        new_label = st.text_input("類別名稱", value=guess, key="add_label")
                        if st.button("加入資料庫", type="primary", key="add_btn"):
                            path = db.upload_dir() / f"{time.strftime('%Y%m%d_%H%M%S')}_{Path(uploaded.name).stem}.png"
                            query_img.save(path)
                            row = {"ref": to_ref(path), "label": new_label.strip(), "split": "", "group": "", "defect": ""}
                            if score is not None:
                                row["anomaly_score"] = score
                            db.add_items(q[None], [row], aug_of(qv, db))
                            st.success(f"已加入：{path.name}（資料庫現有 {len(db):,} 筆）")

            with right:
                st.markdown(f"##### 最相似的前 {len(ids)} 張")
                levels = sim_levels(db.name, db_stamp(db.name))
                items = []
                for rank, (s, i) in enumerate(zip(sims, ids), 1):
                    row = db.meta.iloc[int(i)]
                    extra = f" · {row['defect']}" if row.get("defect", "") and row.get("defect") != row["label"] else ""
                    items.append((thumb(row["ref"]),
                                  f"#{rank} {sim_badge(float(s), levels)}<br>{lz(row['label'])}{extra}"
                                  f"<br><span style='opacity:.6'>{row['split'] or 'db'} #{int(i)}</span>"))
                image_grid(items, n_cols=5)
                st.caption(f"相似度顏色依本資料庫的尺度：綠 ≥ {levels[0]:.3f}（資料庫影像與其最近鄰相似度的中位數）、"
                           f"黃 ≥ {levels[1]:.3f}（第 10 百分位）、紅為更低。")
                fig = px.bar(x=[f"#{r}" for r in range(1, len(ids) + 1)], y=sims,
                             color=[lz(l) for l in db.labels[ids]] if db.has_labels else None,
                             labels={"x": "名次", "y": "餘弦相似度", "color": "類別"}, height=260)
                fig.update_layout(margin=dict(t=10, b=10), yaxis_range=[max(0, float(sims.min()) - 0.05), min(1, float(sims.max()) + 0.05)])
                st.plotly_chart(fig, width="stretch")


# ============================================================== 2. clustering

@st.cache_data(show_spinner=False, max_entries=16)
def compute_clusters(name: str, stamp: float, k: int, method: str, n: int, seed: int):
    d = get_db(name, stamp)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(d), size=min(n, len(d)), replace=False))
    X = d.features[idx]
    km = fit_kmeans(X, k, seed=seed)
    return idx, km.labels_, reduce_2d(X, method, seed), km.transform(X)   # transform = distance to each centre


with tabs[1]:
    if need_db():
        st.subheader("無監督特徵分群")
        st.caption("不使用任何標註，以 K-means 將特徵自動分群，再以 t-SNE／UMAP 投影到 2D，"
                   "觀察零件是否依外觀自然聚集；若資料有標註，則以 NMI／ARI 評估分群與真實類別的吻合度。")
        c = st.columns([1, 1, 1.4, 1, 1], vertical_alignment="bottom")
        n_max = min(len(db), 8000)
        k_max = max(2, min(50, n_max))                  # K-means needs at least K samples
        k = c[0].number_input("群數 K", 2, k_max, min(int(db.info.get("n_clusters", 8)), k_max))
        method = c[1].selectbox("投影方法", ["t-SNE", "UMAP", "PCA"],
                                help="只決定散佈圖上每個點的 2D 位置。K-means 在原始 384 維特徵上分群，"
                                     "換投影方法不會改變分群結果與 NMI／ARI／Purity。\n\n"
                                     "t-SNE、UMAP 為非線性，同類較易聚在一起；PCA 為線性投影，速度最快、結果固定，可作對照。")
        # small databases (the MVTec defect ones hold 115-160 images) step by 1: with a step of 100
        # the slider has no position between its minimum and its maximum, so it cannot move.
        # Below 50 images there is nothing to choose (and a slider with min == max is an error): use all.
        big = n_max >= 1000
        n_min = min(100 if big else 50, n_max)
        if n_min < n_max:
            n = c[2].slider("樣本數", n_min, n_max, min(2000, n_max), step=100 if big else 1)
        else:
            n = n_max
            c[2].markdown(f"**樣本數**：全部 {n_max:,} 張")
        color_by = c[3].selectbox("著色依據", ["群集", "真實類別"] if db.has_labels else ["群集"])
        seed = c[4].number_input("隨機種子", 0, 9999, 0)

        key = (db.name, db_stamp(db.name), int(k), method, int(n), int(seed))
        if st.button("執行分群", type="primary") or st.session_state.get("cluster_key") == key:
            with st.spinner(f"K-means + {method} 計算中…"):
                idx, cl, Z, dist = compute_clusters(*key)
            st.session_state["cluster_key"] = key
            labels = db.labels[idx]
            if db.has_labels:
                m = cluster_metrics(labels[labels != ""], cl[labels != ""])
                mc = st.columns(4)
                mc[0].metric("NMI", f"{m['NMI']:.3f}", help="正規化互資訊，1 = 分群與真實類別完全一致")
                mc[1].metric("ARI", f"{m['ARI']:.3f}", help="調整蘭德指數，0 ≈ 隨機分群")
                mc[2].metric("Purity", f"{m['Purity']:.3f}", help="每群多數類別所占比例")
                mc[3].metric("樣本數", f"{len(idx):,}")

            df = pd.DataFrame({"x": Z[:, 0], "y": Z[:, 1], "row": idx,
                               "群集": [f"群集 {c_}" for c_ in cl],
                               "真實類別": [lz(l) for l in labels]})
            order = sorted(df[color_by].unique(), key=lambda s: (len(s), s))
            fig = px.scatter(df, x="x", y="y", color=color_by, custom_data=["row"],
                             hover_data={"x": False, "y": False, "row": True, "群集": True, "真實類別": True},
                             category_orders={color_by: order}, height=560,
                             color_discrete_sequence=px.colors.qualitative.Dark24)
            fig.update_traces(marker=dict(size=5, opacity=0.8))
            fig.update_layout(xaxis_title=f"{method}-1", yaxis_title=f"{method}-2", legend_title=color_by,
                              margin=dict(t=10))
            st.caption("💡 可用框選／套索工具圈選散佈圖上的點，下方會顯示對應的影像。")
            event = st.plotly_chart(fig, width="stretch", key="cluster_plot", on_select="rerun",
                                    selection_mode=("box", "lasso", "points"))
            pts = getattr(getattr(event, "selection", None), "points", None) or []
            rows = [int(p["customdata"][0]) for p in pts if p.get("customdata")]
            if rows:
                st.markdown(f"##### 圈選的影像（{len(rows)} 張，顯示前 20 張）")
                image_grid([(thumb(db.meta.at[r, "ref"]), f"{lz(db.labels[r])}<br>#{r}") for r in rows[:20]], 10)

            st.markdown("##### 各群集內容")
            g1, g2 = st.columns([1, 2.4], gap="large")
            with g1:
                cid = st.selectbox("檢視群集", sorted(set(cl)), format_func=lambda x: f"群集 {x}（{int((cl == x).sum())} 張）")
                if db.has_labels:
                    comp = pd.Series(labels[cl == cid]).map(lz).value_counts()
                    fig = px.pie(values=comp.values, names=comp.index, hole=0.45, height=300)
                    fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), showlegend=True)
                    st.plotly_chart(fig, width="stretch")
            with g2:
                members = np.where(cl == cid)[0]
                closest = members[np.argsort(dist[members, cid])][:15]
                st.caption("最接近群集中心的影像（最具代表性）")
                image_grid([(thumb(db.meta.at[idx[j], "ref"]), lz(labels[j])) for j in closest], 5)

            if db.has_labels:
                with st.expander("群集 × 真實類別 對照表"):
                    ct = pd.crosstab(pd.Series(cl, name="群集"), pd.Series([lz(l) for l in labels], name="類別"))
                    fig = px.imshow(ct, text_auto=True, aspect="auto", color_continuous_scale="Blues",
                                    height=max(300, 28 * len(ct) + 120))
                    st.plotly_chart(fig, width="stretch")


# ======================================================= 3. few-shot classify

@st.cache_data(show_spinner=False, max_entries=8)
def fewshot_curve(name: str, stamp: float, shots_list: tuple, seeds: int, methods: tuple) -> pd.DataFrame:
    d = get_db(name, stamp)
    pool, test = make_split(d.labels, d.meta["split"].to_numpy())
    rows = []
    for shots in shots_list:
        for seed in range(1 if shots == 0 else seeds):
            for mth in methods:
                r = run_few_shot(d.features, d.labels, pool, test, shots or None, seed, mth, d.aug_features)
                rows.append({"每類標註數": "全部" if shots == 0 else str(shots),
                             "方法": {"linear": "線性分類器", "knn": "k-NN"}[mth], "準確率": r["accuracy"]})
    return pd.DataFrame(rows)


with tabs[2]:
    if need_db():
        st.subheader("少樣本零件／瑕疵分類")
        st.caption("凍結 DINOv2 權重，只在特徵上訓練線性分類器或 k-NN；每類只給少量標註照片，"
                   "即可判斷零件類別。選擇瑕疵資料庫（如 MVTec 螺絲）即可辨識瑕疵類型。")
        if not db.has_labels or len(db.classes) < 2:
            st.warning("此資料庫沒有標註（至少需要 2 個類別），無法進行分類。")
        else:
            labels = db.labels
            pool, test = make_split(labels, db.meta["split"].to_numpy())
            c = st.columns([2, 1.3, 1, 1], vertical_alignment="bottom")
            shots_opt = [1, 2, 3, 5, 10, 20, 50, "全部"]
            shots = c[0].select_slider("每類標註照片數", shots_opt, value=5)
            mth = c[1].radio("分類器", ["linear", "knn"], horizontal=True,
                             format_func=lambda m: {"linear": "線性分類器", "knn": "k-NN"}[m])
            seed = c[2].number_input("抽樣種子", 0, 9999, 0, key="fs_seed")
            go = c[3].button("訓練並評估", type="primary", width="stretch")
            st.caption(f"訓練池 {len(pool):,} 張 · 測試集 {len(test):,} 張"
                       + ("（使用資料集原本的 train/test 切分）" if has_predefined_split(labels, db.meta["split"])
                          else "（每類分層隨機抽出 30% 作為測試集）"))

            fs_key = (db.name, db_stamp(db.name), shots, mth, int(seed))
            if go:
                with st.spinner("訓練中…"):
                    r = run_few_shot(db.features, labels, pool, test,
                                     None if shots == "全部" else int(shots), int(seed), mth, db.aug_features)
                st.session_state["fewshot"] = (fs_key, r)
            res = st.session_state.get("fewshot")
            if res and res[0][:2] == fs_key[:2]:
                (_, _, r_shots, r_mth, _), r = res
                y_true = labels[test]
                m = st.columns(4)
                m[0].metric("測試準確率", f"{r['accuracy']:.2%}")
                m[1].metric("訓練用標註照片", f"{len(r['train_idx']):,} 張")
                m[2].metric("測試照片", f"{len(test):,} 張")
                m[3].metric("訓練時間", f"{r['seconds'] * 1000:.0f} ms")

                cls = db.classes
                cm = confusion(y_true, r["y_pred"], cls)
                cmn = cm.div(cm.sum(1).replace(0, 1), axis=0)
                cmn.index = cmn.columns = [lz(x) for x in cls]
                a, b = st.columns([1.5, 1], gap="large")
                fig = px.imshow(cmn, text_auto=".2f", color_continuous_scale="Blues", zmin=0, zmax=1,
                                labels=dict(x="預測類別", y="真實類別", color="比例"), aspect="auto",
                                height=max(420, 40 * len(cls) + 200))
                fig.update_xaxes(tickangle=-35)
                a.markdown("##### 混淆矩陣（列正規化）")
                a.plotly_chart(fig, width="stretch")
                per = pd.DataFrame({"類別": cmn.index, "準確率": np.diag(cmn.values)}).sort_values("準確率")
                fig = px.bar(per, x="準確率", y="類別", orientation="h", range_x=[0, 1],
                             height=max(380, 26 * len(cls) + 120))
                b.markdown("##### 各類別準確率")
                b.plotly_chart(fig, width="stretch")

                if len(r["train_idx"]) <= 60:
                    with st.expander(f"模型只看過這 {len(r['train_idx'])} 張標註照片", expanded=False):
                        image_grid([(thumb(db.meta.at[i, "ref"], 128), lz(labels[i])) for i in r["train_idx"]], 10)

                st.markdown("##### 用目前的分類器辨識新照片")
                up = st.file_uploader("上傳要分類的照片", type=IMG_TYPES, key="fs_upload")
                if up:
                    img = read_upload(up)
                    proba = predict_proba_views(r["classifier"], embed_views(db, [img]))[0]
                    order = np.argsort(-proba)[:5]
                    u1, u2 = st.columns([1, 2])
                    u1.image(img, width="stretch")
                    clf_classes = r["classifier"].classes_
                    u2.metric("預測結果", lz(clf_classes[order[0]]), f"機率 {proba[order[0]]:.1%}", delta_color="off", delta_arrow="off")
                    fig = px.bar(x=proba[order][::-1], y=[lz(clf_classes[o]) for o in order][::-1],
                                 orientation="h", labels={"x": "機率", "y": ""}, range_x=[0, 1], height=240)
                    fig.update_layout(margin=dict(t=10, b=10))
                    u2.plotly_chart(fig, width="stretch")

            st.divider()
            st.markdown("##### 標註數量 vs. 準確率")
            st.caption("每種標註數抽樣 3 次取平均，觀察只需多少標註就能達到可用的準確率。")
            if st.button("產生曲線"):
                st.session_state["curve_for"] = (db.name, db_stamp(db.name))
            if st.session_state.get("curve_for") == (db.name, db_stamp(db.name)):
                with st.spinner("計算中（「全部」需訓練完整資料，可能需要數十秒）…"):
                    cur = fewshot_curve(db.name, db_stamp(db.name), (1, 2, 5, 10, 20, 0), 3, ("linear", "knn"))
                s = cur.groupby(["方法", "每類標註數"], sort=False)["準確率"].agg(["mean", "std"]).reset_index()
                fig = px.line(s, x="每類標註數", y="mean", color="方法", error_y="std", markers=True,
                              labels={"mean": "測試準確率"}, height=380)
                fig.update_xaxes(type="category", categoryorder="array",
                                 categoryarray=["1", "2", "5", "10", "20", "全部"])
                fig.update_yaxes(tickformat=".0%")
                st.plotly_chart(fig, width="stretch")


# ============================================================ 4. patch PCA

with tabs[3]:
    if need_db():
        from src.patch_pca import patch_pca

        st.subheader("特徵視覺化：影像區塊（patch）特徵 PCA 上色")
        st.caption("DINOv2 會為每個 14×14 像素區塊產生一個特徵。先以第一主成分分離前景與背景，"
                   "再對前景區塊做 3 個主成分的 PCA 映射成 RGB：顏色相同代表模型認為是相同的部位"
                   "（例如螺紋、頭部）。多張同類影像一起分析時，相同部位會呈現相同顏色。")
        c = st.columns([1.3, 1, 1, 1], vertical_alignment="bottom")
        src = c[0].segmented_control("影像來源", ["資料庫抽樣", "上傳照片"], default="資料庫抽樣",
                                     required=True, key="pca_src")
        res = c[1].selectbox("輸入解析度", [224, 448, 672], index=1,
                             help="解析度越高 → 區塊越多、細節越清楚（448 → 32×32 個區塊）")
        thr = c[2].slider("前景門檻", 0.0, 1.0, 0.5, 0.05)
        rm_bg = c[3].checkbox("去除背景", value=True)

        images, caps = [], []
        if src == "上傳照片":
            ups = st.file_uploader("上傳 1–4 張照片（同類零件可比較部位對應）", type=IMG_TYPES,
                                   accept_multiple_files=True, key="pca_upload")
            for f in (ups or [])[:4]:
                images.append(read_upload(f))
                caps.append(f.name)
        else:
            n_img = st.slider("影像張數", 1, 4, 3, key="pca_n")
            for i in pick_from_db("pca", n_img):
                images.append(open_image(db.meta.at[i, "ref"]))
                caps.append(f"#{i} · {lz(db.labels[i])}")

        if images:
            with st.spinner("計算 patch 特徵與 PCA…"):
                vis = patch_pca(extractor_for(db), images, size=res, threshold=thr, remove_background=rm_bg)
            for v, cap in zip(vis, caps):
                st.markdown(f"**{cap}**")
                cols = st.columns(4)
                cols[0].image(v.image, caption="原圖（縮放後）", width="stretch")
                cols[1].image(v.rgb, caption="Patch 特徵 PCA（RGB）", width="stretch")
                cols[2].image(v.overlay, caption="疊加結果", width="stretch")
                heat = (np.stack([v.first_pc] * 3, -1) * 255).astype(np.uint8)
                heat = np.asarray(Image.fromarray(heat).resize(v.image.shape[1::-1], Image.NEAREST))
                cols[3].image(heat, caption=f"第一主成分（前景 {v.fg_mask.mean():.0%}）", width="stretch")
        else:
            st.info("請上傳照片。")


# ======================================================== 5. experiment results

with tabs[4]:
    st.subheader("實驗結果")
    st.caption("由 `python scripts/run_experiments.py --db <資料庫>` 產生：比較不同標註數下 "
               "DINOv2＋線性分類器與監督式 ResNet-18 的準確率，以及 Precision@K 與 NMI／ARI。")
    exps = sorted(d.name for d in EXP_DIR.iterdir() if (d / "summary.md").exists()) if EXP_DIR.exists() else []
    if not exps:
        st.info("尚無實驗結果。請在終端機執行：\n\n`python scripts/run_experiments.py --db cifar10`")
    else:
        exp = st.selectbox("實驗", exps, index=exps.index(db.name) if db is not None and db.name in exps else 0)
        d = EXP_DIR / exp
        res_json = json.loads((d / "results.json").read_text(encoding="utf-8")) if (d / "results.json").exists() else {}
        if res_json:
            st.caption(f"{res_json.get('n_images', '?')} 張影像 · {len(res_json.get('classes', []))} 類 · "
                       f"訓練池 {res_json.get('n_pool')} · 測試 {res_json.get('n_test')}")
        if (d / "fewshot_summary.csv").exists():
            s = pd.read_csv(d / "fewshot_summary.csv", dtype={"shots": str})
            order = [x for x in ["1", "2", "3", "5", "10", "20", "50", "all"] if x in set(s["shots"])]
            s["shots"] = pd.Categorical(s["shots"], order, ordered=True)
            s = s.sort_values(["method", "shots"])
            st.markdown("##### 1. 不同標註數下的分類準確率")
            s["shots"] = s["shots"].astype(str)
            fig = px.line(s, x="shots", y="mean", color="method", error_y="std", markers=True, height=420,
                          labels={"shots": "每類標註數", "mean": "測試準確率", "method": "方法"})
            fig.update_xaxes(type="category", categoryorder="array", categoryarray=order)
            fig.update_yaxes(tickformat=".0%")
            st.plotly_chart(fig, width="stretch")
            tbl = s.assign(acc=lambda x: (x["mean"] * 100).map("{:.2f}".format) + " ± " +
                           (x["std"] * 100).map("{:.2f}".format)).pivot(index="method", columns="shots", values="acc")
            tbl = tbl[[c for c in order if c in tbl.columns]]
            st.dataframe(tbl, width="stretch")
        c1, c2 = st.columns(2)
        if (d / "retrieval.csv").exists():
            c1.markdown("##### 2. 檢索品質 Precision@K")
            c1.dataframe(pd.read_csv(d / "retrieval.csv").set_index("features").style.format("{:.4f}"),
                         width="stretch")
        if (d / "clustering.csv").exists():
            c2.markdown("##### 3. 分群品質 NMI／ARI")
            c2.dataframe(pd.read_csv(d / "clustering.csv").set_index("features").style.format("{:.4f}"),
                         width="stretch")
        if (d / "tsne.png").exists():
            st.markdown("##### t-SNE：DINOv2 vs. ResNet-18（依真實類別著色）")
            st.image(str(d / "tsne.png"), width="stretch")
        with st.expander("summary.md 原文"):
            st.markdown((d / "summary.md").read_text(encoding="utf-8").replace("![", "!\\["))


# ======================================================== 6. database manager

with tabs[5]:
    st.subheader("資料庫管理")
    if db is not None:
        st.markdown(f"##### 目前資料庫：`{db.name}`")
        dist = db.meta.assign(類別=[lz(l) for l in db.labels], 切分=db.meta["split"].replace("", "（無）"))
        cnt = dist.groupby(["類別", "切分"]).size().reset_index(name="張數")
        fig = px.bar(cnt, x="類別", y="張數", color="切分", height=320, barmode="stack")
        fig.update_layout(margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")

        with st.expander("📥 批次上傳照片加入目前資料庫（新零件入庫）"):
            ups = st.file_uploader("選擇照片", type=IMG_TYPES, accept_multiple_files=True, key="batch_upload")
            lab = st.text_input("這批照片的類別名稱（可留空）", key="batch_label")
            if st.button("加入", disabled=not ups, key="batch_add"):
                imgs = [read_upload(f) for f in ups]
                views = embed_views(db, imgs)
                rows = []
                for f, im in zip(ups, imgs):
                    p = db.upload_dir() / f"{time.strftime('%Y%m%d_%H%M%S')}_{Path(f.name).stem}.png"
                    im.save(p)
                    rows.append({"ref": to_ref(p), "label": lab.strip(), "split": "", "group": "", "defect": ""})
                if db.info.get("pooling") == "defect":
                    for row, im in zip(rows, imgs):
                        row["anomaly_score"] = extractor_for(db).anomaly_map(im)[1]
                db.add_items(views[0], rows, aug_of(views, db))
                st.success(f"已加入 {len(rows)} 張，資料庫現有 {len(db):,} 筆。")

    st.markdown("##### 建立新的特徵資料庫")
    kind = st.radio("資料來源", ["CIFAR-10", "MVTec AD", "自訂資料夾"], horizontal=True)
    params: dict = {}
    if kind == "CIFAR-10":
        st.caption("6 萬張、10 類公開影像（第一次會自動下載約 170 MB）。")
        new_name = st.text_input("資料庫名稱", "cifar10")
    elif kind == "MVTec AD":
        root = st.text_input("MVTec AD 路徑", str(MVTEC_DIR))
        found = find_mvtec_categories(Path(root))
        if not found:
            st.warning("找不到 MVTec AD，請先執行 `python scripts/download_mvtec.py`。")
        mode = st.selectbox("標籤模式", ["category", "defect", "binary"],
                            format_func={"category": "零件類別（15 類）", "defect": "瑕疵類型（建議選單一類別）",
                                         "binary": "正常／瑕疵"}.get)
        if mode == "defect":
            st.caption("瑕疵類型資料庫使用 MVTec 測試集影像，並以訓練集全部正常品 patch 建立記憶庫，"
                       "特徵取「最異常的 5 個區塊」的 DINOv2 特徵平均（448 px 輸入）；每張影像另存 3 個旋轉方向，"
                       "用於少樣本訓練擴增與預測平均。")
        cats = st.multiselect("類別", found or MVTEC_CATEGORIES,
                              default=found if mode == "category" else (["screw"] if "screw" in found else found[:1]),
                              format_func=lz)
        new_name = st.text_input("資料庫名稱", "mvtec_parts" if mode == "category" else f"mvtec_{'_'.join(cats)}_{mode}")
        params = {"root": root, "categories": cats, "label_mode": mode}
    else:
        st.caption("資料夾結構：`資料夾/<類別>/*.jpg`（有標註）或照片直接放在資料夾內（無標註）。")
        folder = st.text_input("資料夾路徑", "")
        new_name = st.text_input("資料庫名稱", Path(folder).name if folder else "my_parts")
        params = {"folder": folder}

    exists = new_name in dbs
    if exists:
        st.warning(f"資料庫 `{new_name}` 已存在，建立會覆蓋它。")
    if st.button("🚀 建立資料庫", type="primary", disabled=not new_name):
        from src.pipeline import build_database
        prog = progress_bar()
        try:
            t0 = time.time()
            prog(0.0, "載入資料集中…（CIFAR-10 第一次需下載）")
            new_db = build_database({"CIFAR-10": "cifar10", "MVTec AD": "mvtec", "自訂資料夾": "folder"}[kind],
                                    new_name, mvtec_root=params.get("root", MVTEC_DIR),
                                    categories=params.get("categories"),
                                    label_mode=params.get("label_mode", "category"),
                                    folder=params.get("folder"),
                                    base_extractor=get_extractor(DINO_MODEL, "cls", True), progress=prog)
            prog(1.0, f"完成：{len(new_db):,} 張，耗時 {time.time() - t0:.0f} 秒")
            st.session_state["db_switch_to"] = new_name     # applied before the sidebar selectbox is drawn
            st.rerun()
        except Exception as e:  # show the problem in the UI instead of a stack trace
            st.error(f"建立失敗：{e}")
