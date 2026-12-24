## Test accuracy (%), mean ± std over splits

Hyper-parameters of features and classifier chosen on validation. Bold: best classifier for that feature method and column.

| Features | Classifier | Yale (5) | Ext. Yale B (5) | Ext. Yale B (10) | Ext. Yale B (20) | Ext. Yale B (30) |
|---|---|---|---|---|---|---|
| PCA | 1-NN (Euclidean) | 74.4 ± 5.3 | 37.4 ± 1.8 | 51.9 ± 1.7 | 65.8 ± 1.4 | 72.6 ± 1.5 |
| PCA | 1-NN, whitened + cosine | 81.2 ± 6.5 | 82.0 ± 1.8 | 90.8 ± 0.8 | 95.2 ± 0.8 | 96.5 ± 0.7 |
| PCA | Nearest class mean | 77.8 ± 6.0 | 16.9 ± 1.1 | 19.4 ± 1.6 | 22.4 ± 2.1 | 24.9 ± 2.5 |
| PCA | Linear SVM | **95.3 ± 2.5** | **82.9 ± 2.1** | **92.0 ± 1.3** | **96.6 ± 0.6** | **98.1 ± 0.6** |
| PCA | SRC | 77.6 ± 6.6 | 72.4 ± 2.6 | 89.2 ± 0.9 | 95.1 ± 0.9 | 96.6 ± 1.0 |
| PCA w/o top 3 | 1-NN (Euclidean) | 78.1 ± 4.3 | 68.1 ± 1.8 | 79.6 ± 1.6 | 87.1 ± 1.2 | 90.1 ± 0.9 |
| PCA w/o top 3 | 1-NN, whitened + cosine | 83.2 ± 4.1 | 82.9 ± 1.6 | 91.3 ± 0.8 | 95.4 ± 0.8 | 96.7 ± 0.7 |
| PCA w/o top 3 | Nearest class mean | 85.3 ± 4.8 | 61.9 ± 2.1 | 70.2 ± 1.9 | 76.2 ± 1.7 | 79.7 ± 1.1 |
| PCA w/o top 3 | Linear SVM | **91.8 ± 3.4** | **83.5 ± 1.7** | **92.5 ± 1.1** | **96.6 ± 1.1** | **98.2 ± 0.7** |
| PCA w/o top 3 | SRC | 83.7 ± 4.7 | 77.8 ± 1.6 | 89.3 ± 1.1 | 94.9 ± 1.1 | 96.7 ± 0.6 |
| KPCA | 1-NN (Euclidean) | 74.0 ± 6.1 | 37.1 ± 1.9 | 51.6 ± 1.7 | 65.7 ± 1.5 | 71.9 ± 1.7 |
| KPCA | 1-NN, whitened + cosine | 79.2 ± 5.2 | 77.7 ± 2.1 | 88.4 ± 1.1 | 93.7 ± 1.0 | 95.7 ± 0.8 |
| KPCA | Nearest class mean | 77.3 ± 5.6 | 28.3 ± 1.7 | 39.7 ± 2.5 | 52.0 ± 2.2 | 60.5 ± 1.8 |
| KPCA | Linear SVM | **93.8 ± 3.3** | **80.5 ± 2.2** | **91.1 ± 0.9** | **96.2 ± 0.9** | **97.4 ± 0.5** |
| KPCA | SRC | 76.7 ± 7.2 | 68.9 ± 2.8 | 87.3 ± 1.3 | 94.8 ± 0.6 | 96.5 ± 0.8 |
| PCA+LDA | 1-NN (Euclidean) | 91.0 ± 4.6 | 74.8 ± 2.4 | 87.5 ± 1.3 | 94.1 ± 1.4 | 96.9 ± 0.9 |
| PCA+LDA | 1-NN, whitened + cosine | 94.6 ± 4.0 | **82.5 ± 1.6** | 92.0 ± 1.1 | 96.2 ± 1.5 | 98.2 ± 0.5 |
| PCA+LDA | Nearest class mean | 89.9 ± 5.0 | 74.2 ± 3.2 | 88.5 ± 1.7 | 94.9 ± 1.2 | 96.9 ± 0.8 |
| PCA+LDA | Linear SVM | **96.1 ± 2.7** | 82.2 ± 2.1 | **92.4 ± 0.8** | **97.0 ± 0.4** | 98.3 ± 0.4 |
| PCA+LDA | SRC | 92.2 ± 4.1 | 79.1 ± 2.1 | 91.2 ± 0.8 | 96.5 ± 0.7 | **98.3 ± 0.3** |
| KPCA+LDA | 1-NN (Euclidean) | 87.9 ± 4.6 | 71.9 ± 3.2 | 86.4 ± 1.2 | 94.1 ± 1.0 | 96.9 ± 0.8 |
| KPCA+LDA | 1-NN, whitened + cosine | 93.3 ± 4.4 | 79.9 ± 1.9 | 90.8 ± 1.0 | 96.2 ± 0.8 | **97.8 ± 0.6** |
| KPCA+LDA | Nearest class mean | 88.4 ± 5.5 | 71.6 ± 3.8 | 87.3 ± 1.6 | 94.2 ± 1.5 | 96.5 ± 1.4 |
| KPCA+LDA | Linear SVM | **94.0 ± 3.1** | **79.9 ± 2.2** | **91.5 ± 0.9** | **96.4 ± 0.6** | 97.6 ± 0.6 |
| KPCA+LDA | SRC | 91.0 ± 4.4 | 77.1 ± 2.8 | 90.2 ± 0.8 | 96.2 ± 0.7 | 97.6 ± 0.6 |
| FaceNet | 1-NN (Euclidean) | **100.0 ± 0.0** | 80.4 ± 1.0 | 83.0 ± 0.6 | 85.4 ± 0.8 | 86.3 ± 1.0 |
| FaceNet | 1-NN, whitened + cosine | **100.0 ± 0.0** | 81.2 ± 0.9 | 83.3 ± 0.7 | 85.7 ± 0.9 | 86.6 ± 1.1 |
| FaceNet | Nearest class mean | **100.0 ± 0.0** | 80.6 ± 0.8 | 82.6 ± 0.7 | 83.8 ± 1.0 | 84.4 ± 0.6 |
| FaceNet | Linear SVM | **100.0 ± 0.0** | **82.7 ± 1.2** | **84.7 ± 0.8** | 86.1 ± 1.1 | **87.8 ± 1.5** |
| FaceNet | SRC | **100.0 ± 0.0** | 81.6 ± 0.8 | 83.9 ± 0.7 | **86.5 ± 1.1** | 87.7 ± 0.9 |

## Paired with 1-NN on the same splits: mean gain in points (wins / ties / losses)

| Features | Classifier | Yale (5) | Ext. Yale B (5) | Ext. Yale B (10) | Ext. Yale B (20) | Ext. Yale B (30) |
|---|---|---|---|---|---|---|
| PCA | 1-NN, whitened + cosine | +6.8 (16/2/2) | +44.7 (10/0/0) | +38.9 (10/0/0) | +29.4 (10/0/0) | +24.0 (10/0/0) |
| PCA | Nearest class mean | +3.3 (15/4/1) | -20.4 (0/0/10) | -32.5 (0/0/10) | -43.4 (0/0/10) | -47.6 (0/0/10) |
| PCA | Linear SVM | +20.9 (20/0/0) | +45.5 (10/0/0) | +40.1 (10/0/0) | +30.8 (10/0/0) | +25.5 (10/0/0) |
| PCA | SRC | +3.1 (15/2/3) | +35.0 (10/0/0) | +37.3 (10/0/0) | +29.3 (10/0/0) | +24.1 (10/0/0) |
| PCA w/o top 3 | 1-NN, whitened + cosine | +5.1 (17/2/1) | +14.8 (10/0/0) | +11.7 (10/0/0) | +8.3 (10/0/0) | +6.6 (10/0/0) |
| PCA w/o top 3 | Nearest class mean | +7.2 (19/1/0) | -6.1 (0/0/10) | -9.4 (0/0/10) | -10.9 (0/0/10) | -10.4 (0/0/10) |
| PCA w/o top 3 | Linear SVM | +13.7 (20/0/0) | +15.4 (10/0/0) | +12.9 (10/0/0) | +9.5 (10/0/0) | +8.1 (10/0/0) |
| PCA w/o top 3 | SRC | +5.6 (17/0/3) | +9.7 (10/0/0) | +9.7 (10/0/0) | +7.8 (10/0/0) | +6.6 (10/0/0) |
| KPCA | 1-NN, whitened + cosine | +5.2 (17/2/1) | +40.6 (10/0/0) | +36.8 (10/0/0) | +28.0 (10/0/0) | +23.8 (10/0/0) |
| KPCA | Nearest class mean | +3.3 (16/3/1) | -8.8 (0/0/10) | -11.9 (0/0/10) | -13.7 (0/0/10) | -11.3 (0/0/10) |
| KPCA | Linear SVM | +19.8 (20/0/0) | +43.4 (10/0/0) | +39.5 (10/0/0) | +30.5 (10/0/0) | +25.5 (10/0/0) |
| KPCA | SRC | +2.7 (15/2/3) | +31.8 (10/0/0) | +35.7 (10/0/0) | +29.1 (10/0/0) | +24.6 (10/0/0) |
| PCA+LDA | 1-NN, whitened + cosine | +3.6 (14/4/2) | +7.7 (10/0/0) | +4.4 (10/0/0) | +2.1 (10/0/0) | +1.3 (10/0/0) |
| PCA+LDA | Nearest class mean | -1.1 (6/4/10) | -0.5 (3/0/7) | +1.0 (8/0/2) | +0.8 (7/0/3) | +0.0 (4/2/4) |
| PCA+LDA | Linear SVM | +5.1 (17/2/1) | +7.5 (10/0/0) | +4.8 (10/0/0) | +2.9 (10/0/0) | +1.4 (10/0/0) |
| PCA+LDA | SRC | +1.2 (10/3/7) | +4.4 (10/0/0) | +3.7 (10/0/0) | +2.4 (10/0/0) | +1.4 (10/0/0) |
| KPCA+LDA | 1-NN, whitened + cosine | +5.4 (18/1/1) | +8.0 (10/0/0) | +4.4 (10/0/0) | +2.0 (10/0/0) | +0.9 (9/1/0) |
| KPCA+LDA | Nearest class mean | +0.6 (8/6/6) | -0.3 (4/0/6) | +0.9 (8/0/2) | +0.1 (4/1/5) | -0.4 (3/2/5) |
| KPCA+LDA | Linear SVM | +6.1 (18/2/0) | +8.0 (10/0/0) | +5.0 (10/0/0) | +2.3 (10/0/0) | +0.7 (9/0/1) |
| KPCA+LDA | SRC | +3.1 (15/2/3) | +5.2 (10/0/0) | +3.8 (10/0/0) | +2.0 (10/0/0) | +0.7 (8/0/2) |
| FaceNet | 1-NN, whitened + cosine | +0.0 (0/20/0) | +0.8 (10/0/0) | +0.3 (9/0/1) | +0.3 (7/1/2) | +0.3 (8/1/1) |
| FaceNet | Nearest class mean | +0.0 (0/20/0) | +0.2 (7/0/3) | -0.4 (5/0/5) | -1.6 (0/0/10) | -1.9 (1/0/9) |
| FaceNet | Linear SVM | +0.0 (0/20/0) | +2.3 (10/0/0) | +1.7 (10/0/0) | +0.8 (7/1/2) | +1.4 (9/0/1) |
| FaceNet | SRC | +0.0 (0/20/0) | +1.2 (10/0/0) | +0.9 (10/0/0) | +1.1 (9/0/1) | +1.4 (9/0/1) |

## Hyper-parameters chosen on validation (Extended Yale B, 20 train)

* PCA / 1-NN (Euclidean): k ∈ [150, 200, 300]
* PCA / 1-NN, whitened + cosine: k ∈ [150, 200, 300]
* PCA / Nearest class mean: k ∈ [100, 150, 200, 75]
* PCA / Linear SVM: k ∈ [150, 200, 300], scale ∈ ['whiten'], C ∈ [0.0001, 0.01, 0.1]
* PCA / SRC: k ∈ [150, 200, 300], alpha ∈ [0.001]
* PCA w/o top 3 / 1-NN (Euclidean): k ∈ [150, 200, 300]
* PCA w/o top 3 / 1-NN, whitened + cosine: k ∈ [150, 200, 300]
* PCA w/o top 3 / Nearest class mean: k ∈ [100, 150, 200, 300]
* PCA w/o top 3 / Linear SVM: k ∈ [100, 150, 200, 300], scale ∈ ['whiten'], C ∈ [0.0001, 0.01, 0.1]
* PCA w/o top 3 / SRC: k ∈ [150, 200, 300], alpha ∈ [0.001, 0.01]
* KPCA / 1-NN (Euclidean): m ∈ [5], k ∈ [300]
* KPCA / 1-NN, whitened + cosine: m ∈ [5], k ∈ [150, 200, 300]
* KPCA / Nearest class mean: m ∈ [1], k ∈ [300]
* KPCA / Linear SVM: m ∈ [5], k ∈ [200, 300], scale ∈ ['global', 'whiten'], C ∈ [0.0001, 0.01, 10]
* KPCA / SRC: m ∈ [5], k ∈ [200, 300], alpha ∈ [0.001]
* PCA+LDA / 1-NN (Euclidean): p ∈ [100, 150, 200, 300, 75]
* PCA+LDA / 1-NN, whitened + cosine: p ∈ [100, 150, 200, 300, 75]
* PCA+LDA / Nearest class mean: p ∈ [150, 200, 300]
* PCA+LDA / Linear SVM: p ∈ [150, 200, 300], scale ∈ ['global'], C ∈ [0.1, 1, 10]
* PCA+LDA / SRC: p ∈ [100, 150, 200, 300], alpha ∈ [0.001, 0.05]
* KPCA+LDA / 1-NN (Euclidean): m ∈ [5], p ∈ [150, 200, 300]
* KPCA+LDA / 1-NN, whitened + cosine: m ∈ [5], p ∈ [200, 300]
* KPCA+LDA / Nearest class mean: m ∈ [5], p ∈ [150, 200, 300]
* KPCA+LDA / Linear SVM: m ∈ [5], p ∈ [150, 200, 300], scale ∈ ['global'], C ∈ [0.1, 1]
* KPCA+LDA / SRC: m ∈ [5], p ∈ [150, 200, 300], alpha ∈ [0.001, 0.05]
* FaceNet / 1-NN (Euclidean): –
* FaceNet / 1-NN, whitened + cosine: –
* FaceNet / Nearest class mean: –
* FaceNet / Linear SVM: scale ∈ ['global', 'whiten'], C ∈ [0.01, 0.1, 1, 10]
* FaceNet / SRC: alpha ∈ [0.001, 0.05]
