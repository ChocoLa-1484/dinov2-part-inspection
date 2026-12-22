# 實驗結果：mvtec_screw_defect

- 影像 160 張、6 類；訓練池 112 張、測試 48 張
- 切分：每類分層隨機抽 30% 為測試集，每個種子重新抽（5 次）；檢索與分群使用種子 0 的切分
- 特徵：facebook/dinov2-small（defect，384 維）；ResNet-18 輸入 448 px
- 增強：DINOv2 瑕疵特徵與 ResNet-18 皆使用 4 個旋轉方向（訓練擴增＋測試平均），記憶庫保留全部正常品 patch

## 1. 少樣本分類準確率 (%)，平均 ± 標準差

| method | 1-shot | 5-shot | 10-shot | all |
|---|---|---|---|---|
| DINOv2 [CLS] + Linear | 17.08 ± 9.01 | 37.92 ± 6.32 | 57.92 ± 7.13 | 67.50 ± 7.60 |
| DINOv2 [CLS] + k-NN | 18.75 ± 8.84 | 25.83 ± 4.32 | 37.08 ± 6.81 | 47.50 ± 2.28 |
| DINOv2 defect-region + Linear | 65.42 ± 8.91 | 79.58 ± 3.42 | 85.83 ± 6.81 | 87.92 ± 1.74 |
| DINOv2 defect-region + k-NN | 65.42 ± 9.50 | 73.75 ± 8.79 | 81.67 ± 5.19 | 79.17 ± 6.07 |
| ResNet-18 (ImageNet fine-tune) | 48.33 ± 6.97 | 54.17 ± 6.59 | 72.08 ± 6.85 | 80.42 ± 7.88 |
| ResNet-18 (scratch) | 48.33 ± 3.09 | 55.00 ± 4.06 | 62.08 ± 4.52 | 71.25 ± 5.39 |

![few-shot](fewshot_accuracy.png)

## 2. 相似影像檢索（查詢 = 測試集，資料庫 = 訓練池）

| features | P@1 | P@5 | P@10 |
|---|---|---|---|
| DINOv2 defect-region | 0.8750 | 0.7750 | 0.6729 |
| DINOv2 [CLS] | 0.4375 | 0.2833 | 0.2208 |
| ResNet-18 (ImageNet) | 0.4375 | 0.2917 | 0.2271 |

## 3. K-means 分群（K = 6，160 張）

| features | NMI | ARI | Purity |
|---|---|---|---|
| DINOv2 defect-region | 0.6782 | 0.5659 | 0.7750 |
| DINOv2 [CLS] | 0.0295 | -0.0149 | 0.2625 |
| ResNet-18 (ImageNet) | 0.0221 | -0.0181 | 0.2625 |

![t-SNE](tsne.png)
