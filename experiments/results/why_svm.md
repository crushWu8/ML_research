## Ladder: test accuracy (%), mean ± std over splits

Same splits and validation protocol as classifier_comparison.jsonl (its 1-NN, whitened cosine, nearest class mean and SVM rows are copied from there).

| Features | Classifier | Yale (5) | Ext. Yale B (5) | (10) | (20) | (30) |
|---|---|---|---|---|---|---|
| PCA | 1-NN, Euclidean | 74.4 ± 5.3 | 37.4 ± 1.8 | 51.9 ± 1.7 | 65.8 ± 1.4 | 72.6 ± 1.5 |
| PCA | 1-NN, whitened (Euclidean) | 75.9 ± 8.1 | 74.4 ± 2.1 | 84.5 ± 1.3 | 91.0 ± 1.1 | 93.5 ± 1.0 |
| PCA | 1-NN, whitened + cosine | 81.2 ± 6.5 | 82.0 ± 1.8 | 90.8 ± 0.8 | 95.2 ± 0.8 | 96.5 ± 0.7 |
| PCA | Nearest class mean | 77.8 ± 6.0 | 16.9 ± 1.1 | 19.4 ± 1.6 | 22.4 ± 2.1 | 24.9 ± 2.5 |
| PCA | Class-mean template, not whitened | 68.4 ± 6.5 | 12.1 ± 1.8 | 14.3 ± 3.0 | 15.9 ± 1.1 | 15.3 ± 2.8 |
| PCA | Nearest class mean, whitened | 95.1 ± 2.9 | 82.4 ± 2.1 | 91.8 ± 1.0 | 96.5 ± 0.6 | 97.8 ± 0.7 |
| PCA | Class-mean template, whitened (SVM as C → 0) | 95.9 ± 2.1 | 83.0 ± 1.8 | 92.0 ± 1.3 | 96.8 ± 0.6 | 98.1 ± 0.6 |
| PCA | Linear SVM (C chosen on validation) | 95.3 ± 2.5 | 82.9 ± 2.1 | 92.0 ± 1.3 | 96.6 ± 0.6 | 98.1 ± 0.6 |
| KPCA | 1-NN, Euclidean | 74.0 ± 6.1 | 37.1 ± 1.9 | 51.6 ± 1.7 | 65.7 ± 1.5 | 71.9 ± 1.7 |
| KPCA | 1-NN, whitened (Euclidean) | 76.1 ± 6.4 | 70.4 ± 2.4 | 82.4 ± 1.6 | 89.7 ± 1.2 | 92.5 ± 1.1 |
| KPCA | 1-NN, whitened + cosine | 79.2 ± 5.2 | 77.7 ± 2.1 | 88.4 ± 1.1 | 93.7 ± 1.0 | 95.7 ± 0.8 |
| KPCA | Nearest class mean | 77.3 ± 5.6 | 28.3 ± 1.7 | 39.7 ± 2.5 | 52.0 ± 2.2 | 60.5 ± 1.8 |
| KPCA | Class-mean template, not whitened | 75.7 ± 6.0 | 34.9 ± 2.3 | 47.7 ± 1.6 | 58.2 ± 2.0 | 60.8 ± 2.6 |
| KPCA | Nearest class mean, whitened | 94.2 ± 4.1 | 80.1 ± 2.2 | 90.7 ± 0.9 | 96.0 ± 0.8 | 97.7 ± 0.6 |
| KPCA | Class-mean template, whitened (SVM as C → 0) | 93.8 ± 4.4 | 80.5 ± 2.2 | 91.2 ± 0.8 | 96.1 ± 0.6 | 97.5 ± 0.8 |
| KPCA | Linear SVM (C chosen on validation) | 93.8 ± 3.3 | 80.5 ± 2.2 | 91.1 ± 0.9 | 96.2 ± 0.9 | 97.4 ± 0.5 |

## Template vs SVM, paired on the same splits: mean difference in points (template − SVM), wins / ties / losses of the template

| Features | Classifier | Yale (5) | Ext. Yale B (5) | (10) | (20) | (30) |
|---|---|---|---|---|---|---|
| PCA | template − Linear SVM (C chosen on validation) | +0.6 (3/17/0) | +0.2 (1/9/0) | +0.0 (1/8/1) | +0.2 (3/6/1) | +0.0 (2/7/1) |
| PCA | template − 1-NN, whitened + cosine | +14.7 (20/0/0) | +1.0 (7/0/3) | +1.2 (9/0/1) | +1.6 (10/0/0) | +1.6 (10/0/0) |
| PCA | template − Nearest class mean, whitened | +0.8 (9/9/2) | +0.7 (9/0/1) | +0.1 (7/0/3) | +0.3 (6/1/3) | +0.3 (8/1/1) |
| KPCA | template − Linear SVM (C chosen on validation) | +0.0 (3/14/3) | +0.0 (0/10/0) | +0.1 (2/8/0) | -0.0 (3/5/2) | +0.1 (4/4/2) |
| KPCA | template − 1-NN, whitened + cosine | +14.6 (20/0/0) | +2.8 (10/0/0) | +2.8 (10/0/0) | +2.4 (10/0/0) | +1.8 (10/0/0) |
| KPCA | template − Nearest class mean, whitened | -0.4 (5/11/4) | +0.4 (8/1/1) | +0.5 (9/1/0) | +0.1 (6/3/1) | -0.2 (3/1/6) |

## Linear SVM against C (PCA, whitened, fixed k; test accuracy, mean over splits)

| Setting | C | accuracy (%) | same prediction as template (%) | cos(w_c, mu_c) | training images inside the margin (%) | seconds per fit |
|---|---|---|---|---|---|---|
| Yale Faces (5 train), k = 30 | 1e-06 | 95.2 | 100.0 | 1.000 | 100 | 0.0 |
| Yale Faces (5 train), k = 30 | 1e-05 | 95.2 | 100.0 | 1.000 | 100 | 0.0 |
| Yale Faces (5 train), k = 30 | 0.0001 | 95.2 | 100.0 | 1.000 | 100 | 0.0 |
| Yale Faces (5 train), k = 30 | 0.001 | 95.2 | 100.0 | 1.000 | 100 | 0.0 |
| Yale Faces (5 train), k = 30 | 0.01 | 95.2 | 100.0 | 1.000 | 100 | 0.0 |
| Yale Faces (5 train), k = 30 | 0.1 | 94.8 | 96.8 | 0.985 | 69 | 0.0 |
| Yale Faces (5 train), k = 30 | 1 | 91.9 | 93.7 | 0.940 | 41 | 0.0 |
| Yale Faces (5 train), k = 30 | template | 95.2 | 100 | 1 | – | – |
| Yale Faces (5 train), k = 30 | 1-NN, whitened + cosine | 79.2 | – | – | – | – |
| Ext. Yale B (20 train), k = 200 | 1e-06 | 96.6 | 100.0 | 1.000 | 100 | 0.1 |
| Ext. Yale B (20 train), k = 200 | 1e-05 | 96.6 | 100.0 | 1.000 | 100 | 0.1 |
| Ext. Yale B (20 train), k = 200 | 0.0001 | 96.6 | 100.0 | 1.000 | 100 | 0.1 |
| Ext. Yale B (20 train), k = 200 | 0.001 | 96.6 | 100.0 | 1.000 | 100 | 0.1 |
| Ext. Yale B (20 train), k = 200 | 0.01 | 96.6 | 99.5 | 0.997 | 87 | 0.3 |
| Ext. Yale B (20 train), k = 200 | 0.1 | 96.0 | 97.3 | 0.955 | 41 | 0.8 |
| Ext. Yale B (20 train), k = 200 | 1 | 94.1 | 94.8 | 0.897 | 33 | 6.6 |
| Ext. Yale B (20 train), k = 200 | template | 96.6 | 100 | 1 | – | – |
| Ext. Yale B (20 train), k = 200 | 1-NN, whitened + cosine | 95.2 | – | – | – | – |

## Share of the decision carried by the first PCA components (%, mean over splits)

| Setting | Rule | components 1–3 | 1–10 | 1–50 |
|---|---|---|---|---|
| Yale Faces (5 train), k = 30 | 1-NN, Euclidean | 53.8 | 82.8 | 100.0 |
| Yale Faces (5 train), k = 30 | 1-NN, whitened | 10.0 | 33.3 | 100.0 |
| Yale Faces (5 train), k = 30 | Linear SVM, C = 1e-4 | 13.5 | 50.2 | 100.0 |
| Yale Faces (5 train), k = 30 | Class-mean template | 13.5 | 50.2 | 100.0 |
| Yale Faces (5 train), k = 30 | PCA + LDA | 27.5 | 63.9 | 100.0 |
| Yale Faces (5 train), k = 30 | between-person / total variance of components 1, 2, 3 | 0.53, 0.70, 0.41 | median over all 30: 0.41 | max: 0.75 |
| Ext. Yale B (20 train), k = 200 | 1-NN, Euclidean | 72.3 | 85.2 | 96.0 |
| Ext. Yale B (20 train), k = 200 | 1-NN, whitened | 1.5 | 5.0 | 25.0 |
| Ext. Yale B (20 train), k = 200 | Linear SVM, C = 1e-4 | 1.3 | 11.8 | 58.6 |
| Ext. Yale B (20 train), k = 200 | Class-mean template | 1.3 | 11.8 | 58.6 |
| Ext. Yale B (20 train), k = 200 | PCA + LDA | 1.7 | 16.2 | 65.8 |
| Ext. Yale B (20 train), k = 200 | between-person / total variance of components 1, 2, 3 | 0.05, 0.12, 0.16 | median over all 200: 0.07 | max: 0.58 |
