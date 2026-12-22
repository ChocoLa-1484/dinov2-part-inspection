# 實驗結果：mvtec_metal_nut_defect

- 影像 115 張、5 類；訓練池 79 張、測試 36 張
- 切分：每類分層隨機抽 30% 為測試集，每個種子重新抽（5 次）；檢索與分群使用種子 0 的切分
- 特徵：facebook/dinov2-small（defect，384 維）；ResNet-18 輸入 448 px
- 增強：DINOv2 瑕疵特徵與 ResNet-18 皆使用 4 個旋轉方向（訓練擴增＋測試平均），記憶庫保留全部正常品 patch

## 1. 少樣本分類準確率 (%)，平均 ± 標準差

| method | 1-shot | 5-shot | 10-shot | all |
|---|---|---|---|---|
| DINOv2 [CLS] + Linear | 51.11 ± 4.21 | 70.56 ± 6.69 | 80.00 ± 3.62 | 87.78 ± 3.73 |
| DINOv2 [CLS] + k-NN | 51.11 ± 6.09 | 63.33 ± 11.01 | 70.56 ± 6.69 | 72.22 ± 6.51 |
| DINOv2 defect-region + Linear | 70.00 ± 10.28 | 92.78 ± 3.17 | 97.22 ± 3.40 | 96.67 ± 3.62 |
| DINOv2 defect-region + k-NN | 68.89 ± 10.09 | 89.44 ± 4.97 | 94.44 ± 1.96 | 93.33 ± 5.05 |
| ResNet-18 (ImageNet fine-tune) | 52.22 ± 8.87 | 66.67 ± 8.10 | 82.22 ± 2.48 | 86.67 ± 6.33 |
| ResNet-18 (scratch) | 35.00 ± 10.50 | 64.44 ± 7.45 | 72.78 ± 7.71 | 75.56 ± 6.92 |

![few-shot](fewshot_accuracy.png)

## 2. 相似影像檢索（查詢 = 測試集，資料庫 = 訓練池）

| features | P@1 | P@5 | P@10 |
|---|---|---|---|
| DINOv2 defect-region | 0.8889 | 0.8389 | 0.7722 |
| DINOv2 [CLS] | 0.6667 | 0.5778 | 0.5472 |
| ResNet-18 (ImageNet) | 0.6111 | 0.4778 | 0.4889 |

## 3. K-means 分群（K = 5，115 張）

| features | NMI | ARI | Purity |
|---|---|---|---|
| DINOv2 defect-region | 0.7535 | 0.6935 | 0.8000 |
| DINOv2 [CLS] | 0.3938 | 0.3040 | 0.5304 |
| ResNet-18 (ImageNet) | 0.3865 | 0.2691 | 0.5130 |

![t-SNE](tsne.png)
