# 自監督基礎模型之工業影像特徵分析系統

智慧加工系統 期末專題（主題八）

以自監督基礎模型 **DINOv2-Small** 將零件照片轉成 384 維特徵向量，存入 **FAISS** 向量索引，
提供以圖搜圖、無監督分群、少樣本零件／瑕疵分類、瑕疵分析（異常分數與瑕疵熱圖）與 patch 特徵視覺化五項 AI 功能，並以 **Streamlit** 網頁介面操作。

```
影像輸入 ➜ 特徵擷取 (DINOv2-Small, 384 維) ➜ 特徵資料庫 (FAISS) ➜ AI 分析模組 ➜ 網頁介面 (Streamlit)
```

## AI 功能

| 功能 | 做法 | 程式 |
|---|---|---|
| 相似影像檢索（以圖搜圖） | 特徵 L2 正規化後以 FAISS `IndexFlatIP` 計算餘弦相似度，回傳前 K 張與分數，並顯示預測類別與所屬群集 | `src/vector_db.py` |
| 無監督特徵分群 | K-means 分群，t-SNE／UMAP／PCA 投影成 2D 散佈圖，以 NMI／ARI／Purity 評估 | `src/analysis.py` |
| 少樣本零件與瑕疵分類 | 凍結 DINOv2，只在特徵上訓練線性分類器（Logistic Regression）或 k-NN；每類 1、5、10 張或全部標註。瑕疵類型使用「瑕疵區域特徵」並以 4 個旋轉方向擴增（見下） | `src/analysis.py`、`src/defect.py` |
| 瑕疵分析 | 以 MVTec 訓練集（全為正常品）的 patch 特徵建立記憶庫，每個 patch 與最近的正常 patch 比較得到異常分數；輸出影像異常分數（與正常品 95 百分位比較）與瑕疵熱圖 | `src/defect.py` |
| 特徵視覺化 | 影像各 14×14 區塊特徵做 PCA：第一主成分分前景／背景，前景再取 3 個主成分映射為 RGB | `src/patch_pca.py` |

## 專案結構

```
app.py                      Streamlit 網頁介面（6 個分頁）
src/
  config.py                 路徑、模型名稱、類別中文名稱
  data.py                   CIFAR-10 / MVTec AD / 自訂資料夾載入，縮圖快取
  features.py               DINOv2 特徵擷取（CLS / patch tokens）、ResNet-18 對照特徵
  vector_db.py              FAISS 向量索引與特徵資料庫（存檔、載入、新增）
  analysis.py               K-means、t-SNE/UMAP、少樣本抽樣、線性/k-NN 分類器、P@K、NMI/ARI
  patch_pca.py              patch 特徵 PCA 上色
  defect.py                 瑕疵區域特徵（正常品 patch 記憶庫、異常分數、瑕疵熱圖）
  pipeline.py               建立資料庫的共用流程（命令列與網頁共用）
  baseline.py               監督式 ResNet-18（ImageNet 微調／從頭訓練）
scripts/
  download_mvtec.py         從 MVTec 官方網站下載 MVTec AD
  build_database.py         擷取特徵並建立資料庫
  run_experiments.py        第五節實驗：少樣本準確率、Precision@K、NMI/ARI
data/                       資料集、特徵資料庫、快取（自動產生）
outputs/experiments/        實驗結果（CSV、圖表、summary.md；.npy 特徵快取重跑實驗時自動產生）
```

## 安裝

需要 Python 3.11；有 NVIDIA 顯示卡會快很多（CPU 也可執行）。

```bash
python -m venv .venv            # 或 uv venv --python 3.11 .venv
.venv\Scripts\activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

第一次執行時會自動從 Hugging Face 下載 `facebook/dinov2-small` 權重（約 88 MB）。

## 使用步驟

### 1. 準備資料集

- **CIFAR-10**：建立資料庫時自動下載（約 170 MB）。
- **MVTec AD**（CC BY-NC-SA 4.0，僅限非商業用途）：

  ```bash
  python scripts/download_mvtec.py                          # 15 類全部，約 4.9 GB
  python scripts/download_mvtec.py --categories screw metal_nut
  ```

- **自己的零件照片**：放成 `資料夾/<類別>/*.jpg`（有標註），或全部放在同一個資料夾（無標註）。

### 2. 建立特徵資料庫

```bash
python scripts/build_database.py cifar10                                   # 6 萬張，10 類
python scripts/build_database.py mvtec --label-mode category --name mvtec_parts            # 15 類零件分類
python scripts/build_database.py mvtec --label-mode defect --categories screw --name mvtec_screw_defect          # 螺絲瑕疵類型
python scripts/build_database.py mvtec --label-mode defect --categories metal_nut --name mvtec_metal_nut_defect  # 金屬螺帽瑕疵類型
python scripts/build_database.py folder --folder D:/photos/parts --name my_parts
```

預設會做下列特徵增強（見「特徵增強」一節），可用參數關閉以做比較：`--no-flip`（不做水平翻轉平均）、`--no-center`（不置中）、`--no-rotations`（瑕疵資料庫不做旋轉）。

也可以在網頁的「🗂️ 資料庫管理」分頁用按鈕建立。

### 3. 啟動網頁介面

```bash
streamlit run app.py
```

網址加上 `?db=<資料庫名稱>`（例如 `http://localhost:8501/?db=mvtec_screw_defect`）可直接開啟指定資料庫。

| 分頁 | 內容 |
|---|---|
| 🔍 以圖搜圖 | 上傳照片或從資料庫抽樣 → 前 K 張相似照片與相似度、預測類別、所屬群集；瑕疵資料庫另顯示異常分數與瑕疵熱圖；可把新零件照片加入資料庫 |
| 🧩 特徵分群 | 設定 K 與投影方法 → 散佈圖（可框選看影像）、NMI/ARI、每群代表影像、群集×類別對照表 |
| 🏷️ 少樣本分類 | 選每類標註數與分類器 → 測試準確率、混淆矩陣、各類準確率、上傳照片分類、標註數 vs 準確率曲線 |
| 🎨 特徵視覺化 | 1–4 張影像的 patch 特徵 PCA 上色（同類多張一起分析時相同部位同色） |
| 📊 實驗結果 | 顯示 `run_experiments.py` 的結果圖表 |
| 🗂️ 資料庫管理 | 類別分布、批次上傳入庫、建立新資料庫 |

### 4. 執行實驗（第五節）

```bash
python scripts/run_experiments.py --db cifar10
python scripts/run_experiments.py --db mvtec_parts
python scripts/run_experiments.py --db mvtec_screw_defect --seeds 5
python scripts/run_experiments.py --db mvtec_metal_nut_defect --seeds 5
```

- **少樣本分類**：每類 1、5、10 張與全部標註（`--shots 1 5 10 0`），少樣本條件各抽 3 次（`--seeds 3`）取平均±標準差。
  比較 DINOv2＋線性分類器、DINOv2＋k-NN、ResNet-18（ImageNet 預訓練後微調）、ResNet-18（從頭訓練），
  四者使用**完全相同**的標註照片；瑕疵資料庫的 ResNet-18 也同樣做 4 方向旋轉擴增與測試時旋轉平均。
- **檢索品質**：測試集為查詢、訓練池為資料庫，計算 Precision@1/5/10（DINOv2 vs. ImageNet ResNet-18 特徵）。
- **分群品質**：K = 類別數的 K-means，計算 NMI、ARI、Purity。

結果輸出到 `outputs/experiments/<資料庫>/`：`fewshot_runs.csv`、`fewshot_summary.csv`、`fewshot_accuracy.png`、
`retrieval.csv`、`clustering.csv`、`tsne.png`、`summary.md`。

### 資料切分

- CIFAR-10：官方 train（5 萬）/ test（1 萬）。
- MVTec AD 零件分類：官方 train（3,629 張正常品）為訓練池，官方 test（1,725 張，含瑕疵品）為測試集。
- MVTec AD 瑕疵類型：瑕疵只出現在官方 test，因此資料庫只含官方 test 影像（螺絲 160 張、金屬螺帽 115 張），
  每類分層隨機抽 30% 作為測試集，每個種子重抽一次；官方 train（只有正常品）作為瑕疵區域特徵的正常參考。

## 瑕疵區域特徵（`src/defect.py`）

全域 [CLS] 特徵描述的是「這是什麼物體」（一顆螺絲），螺紋上一小塊刮痕幾乎不影響它，因此直接用來分瑕疵類型效果很差
（螺絲 6 類 1-shot 僅約 19%，接近隨機）。瑕疵資料庫改用同一個凍結的 DINOv2，但把特徵聚焦在瑕疵上：

1. 以 448×448 輸入取得 32×32 個 patch 特徵；用 MVTec 訓練集（全為正常品）的全部 patch 特徵建立記憶庫。
2. 每個 patch 的異常分數 = 1 −（與最近正常 patch 的餘弦相似度）。
3. 取異常分數最高的 5 個 patch，平均其 DINOv2 特徵（384 維，L2 正規化）作為瑕疵描述子，再交給線性分類器／k-NN／FAISS。
4. 零件在照片中的方向是隨機的，因此每張影像另外計算旋轉 90°／180°／270° 的描述子：訓練分類器時當作額外樣本，預測時把 4 個方向的機率平均。

同時得到影像異常分數（最高 patch 分數）與瑕疵熱圖，顯示於「以圖搜圖」分頁。

## 特徵增強

以下改進都不改變模型（仍是凍結的 DINOv2-Small、384 維），只改變特徵怎麼算：

| 資料庫 | 做法 | 效果（線性分類器，1 / 5 / 10 / 全部標註） |
|---|---|---|
| CIFAR-10、零件分類（[CLS] 特徵） | 原圖與水平翻轉圖的特徵平均；再減去訓練影像的平均特徵後重新 L2 正規化（置中） | CIFAR-10：70.1 / 88.5 / 92.8 / 97.6 → 72.1 / 88.7 / 92.9 / 97.6 |
| 瑕疵類型（瑕疵區域特徵） | 記憶庫保留全部正常品 patch（原本隨機保留 25%）；4 個旋轉方向訓練擴增＋測試平均 | 螺絲：59.8 / 72.1 / 80.8 / 81.2 → 61.7 / 79.8 / 87.1 / 89.8<br>金屬螺帽：63.9 / 90.0 / 92.5 / 94.4 → 73.6 / 90.3 / 94.4 / 96.1 |

（數字為消融實驗，瑕疵資料重複 10 次隨機切分取平均。）置中向量存在資料庫的 `center.npy`，旋轉後的特徵存在 `features_aug.npy`；網頁查詢新照片時自動套用相同處理。

## 實作細節

- 影像直接縮放成 224×224（不裁切，避免切掉邊緣的瑕疵），以 ImageNet 平均值／標準差正規化；縮放與正規化在 GPU 上批次完成。
- 全域特徵使用 DINOv2 最後一層（已 LayerNorm）的 [CLS] token，384 維，翻轉平均與置中後 L2 正規化，內積即餘弦相似度。
- MVTec 原圖為 700–1024 px PNG，第一次讀取時縮成 224×224 存成 `data/cache/*.npy`，之後直接讀快取。
- k-NN 以相似度加權投票（權重 exp(s/0.07)，k = 20），與 DINOv2 論文的 k-NN 評估相同。
- ResNet-18 訓練：SGD（Nesterov）、warmup＋cosine 學習率、GPU 上隨機縮放裁切與水平翻轉（瑕疵資料另加隨機 90° 旋轉）、bfloat16 混合精度；測試時做翻轉平均（瑕疵資料為 4 方向旋轉平均）。

## 參考資料

- M. Oquab et al., "DINOv2: Learning Robust Visual Features without Supervision," TMLR, 2024.
- P. Bergmann et al., "MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection," CVPR, 2019.
- DINOv2-Small 權重：https://huggingface.co/facebook/dinov2-small
- CIFAR-10：https://www.cs.toronto.edu/~kriz/cifar.html
