# PCA, Kernel PCA and LDA for Face Recognition

*A lesson on linear algebra in machine learning. Code: [`01_pca_vs_kpca_synthetic.ipynb`](01_pca_vs_kpca_synthetic.ipynb) (Part 1) and [`02_face_recognition.ipynb`](02_face_recognition.ipynb) (Part 2); the classifier comparison of Sections 4.7–4.8 is in [`experiments/`](experiments/). A four-part blog version is in [`blog/`](blog/).*

## Summary

* **PCA and Kernel PCA are the same eigenvalue problem on different matrices** — the covariance (or Gram) matrix versus a centred kernel matrix. With the right kernel, one KPCA component separates nonlinear toy data that defeats every linear projection (rings: 66% → 91%; XOR: 47% → 100%, 1-NN on one component).
* **On faces, Gaussian KPCA does not beat PCA.** With every hyper-parameter chosen on a validation split, the two are within 1 point everywhere with 1-NN, and KPCA is never better than PCA with the whitened-cosine, SVM or SRC classifiers of Section 4.7. The kernel width that validation prefers makes the centred kernel matrix a 0.995-correlated copy of the linear one; narrower kernels are worse.
* **With a 1-NN (Euclidean) classifier, LDA (Fisherfaces) is the big improvement:** 74% → 91% on Yale Faces and 37–73% → 75–97% on Extended Yale B, depending on training size. PCA's leading components encode lighting and dominate Euclidean distance; LDA uses the labels to keep identity and suppress lighting.
* **The final classifier matters as much as the projection (Section 4.7).** Whitening the PCA features and comparing by cosine, or a linear SVM, lifts PCA on Extended Yale B from 37–73% to 82–98% and leaves LDA less than 2 points ahead; on Yale Faces a linear SVM does the same (PCA 95.3% vs PCA + LDA 96.1%). The best results rise to 96.1% on Yale Faces and 83.5–98.3% on Extended Yale B. The SVM's advantage is not its margin: at the small cost $C$ that validation picks, it is exactly a class-mean template, correlating the whitened face with each subject's mean whitened face (Section 4.8). A pretrained FaceNet reaches 100% on Yale Faces but only 80–88% under Extended Yale B's extreme lighting.
* **A data audit changed the earlier conclusions.** The Extended Yale B copy in this repository holds full frames whose backgrounds differ per subject: two 20-pixel background strips identify the subject 100% of the time. All face experiments now use face crops.

## 1 Questions

1. What are PCA and Kernel PCA, and how do they differ?
2. Where does the kernel help, and why?
3. Does KPCA improve face recognition over PCA (Eigenfaces)?
4. Does adding LDA (Fisherfaces) improve it, and why?

## 2 Methods

**PCA.** For centred data $\tilde X\in\mathbb{R}^{N\times D}$, maximising the projected variance $w^TSw$ with $\|w\|=1$ and $S=\tilde X^T\tilde X/(N-1)$ gives $Sw=\lambda w$; the eigenvalue is the variance along $w$.

**Gram-matrix trick.** If $\tilde X\tilde X^Tu=\mu u$ then $w=\tilde X^Tu/\sqrt\mu$ is a unit eigenvector of $S$. Faces ($D=3{,}584$ pixels, $N\le 840$ images) therefore need only an $N\times N$ eigenproblem, and every computation needs only inner products $\tilde x_i^T\tilde x_j$.

**Kernel PCA.** Replace the inner products by a kernel $k(x_i,x_j)=\phi(x_i)^T\phi(x_j)$, centre in feature space, $\tilde K=K-\mathbf 1_NK-K\mathbf 1_N+\mathbf 1_NK\mathbf 1_N$, solve $\tilde Ku_m=\mu_mu_m$ and project with $z_m(x)=\sum_i\alpha_i^{(m)}\tilde k(x,x_i)$, $\alpha^{(m)}=u_m/\sqrt{\mu_m}$. A linear kernel gives PCA. For the Gaussian kernel with $\sigma\gg d$, $\tilde K\approx\tilde G/\sigma^2$: KPCA becomes PCA.

**LDA.** With within-class scatter $S_W$ and between-class scatter $S_B$, maximising $|W^TS_BW|/|W^TS_WW|$ gives the generalised eigenproblem $S_Bw=\lambda S_Ww$. $\operatorname{rank}S_B\le C-1$, so at most $C-1$ directions; $\operatorname{rank}S_W\le N-C$, so in pixel space $S_W$ is singular. **Fisherfaces** project to $p\le N-C$ PCA dimensions first, then apply LDA; **kernel Fisherfaces** use KPCA in the first step.

**Classifier and protocol.** Every method ends with 1-nearest-neighbour (Euclidean) in the projected space; Section 4.7 replaces that last step with four other classifiers. Results are mean ± std over repeated random splits; every hyper-parameter is chosen without the test set (inner cross-validation in Part 1, a separate validation split in Part 2).

## 3 Part 1: synthetic data

Four 2-D datasets: a noisy line, three concentric rings, two moons, and four anisotropic XOR clusters.

**Linear data.** PC1 carries 99.3% of the variance; a quadratic-kernel KPCA orders the points identically (Spearman 1.00). No kernel helps when the structure is linear.

**Nonlinear data.** 1-NN accuracy using **one** component, 20 stratified 70/30 splits; Gaussian σ chosen by 5-fold CV on the training part.

| Data | Kernel | PCA | KPCA | KPCA wins |
|---|---|---|---|---|
| Rings | Gaussian, σ by CV | 66.4 ± 6.6% | **90.7 ± 7.6%** | 20/20 splits |
| Moons | Gaussian, σ by CV | 76.8 ± 5.3% | 79.0 ± 6.3% | 12/20 (no clear winner) |
| XOR | $(x^Ty)^2$ | 46.8 ± 7.4% | **100.0 ± 0.0%** | 20/20 |

![KPCA on rings](figures/synthetic_kpca_rings.png)
![1-NN accuracy vs number of components](figures/synthetic_1nn_vs_k.png)

**The kernel is a modelling decision.** $(x^Ty+1)^2$ instead of $(x^Ty)^2$ lets the large variance of $x_1$ into the first component (XOR at $k=1$: 85.8 ± 13.8%). On moons, a hand-picked σ = 0.5 gives 70.2 ± 3.4% vs 79.0 ± 6.3% with σ from cross-validation: KPCA orders components by feature-space variance, not by class separability.

**Clustering** (K-Means, adjusted Rand index): PCA 0.13 / 0.22 / −0.01, KPCA 0.55 / 0.38 / **1.00**, spectral clustering 0.31 / 0.74 / 0.25 for rings / moons / XOR. KPCA fixes K-Means only when the kernel matches the structure exactly.

## 4 Part 2: face recognition

### 4.1 Data and a data audit

| Dataset | Subjects | Images / subject | Variation |
|---|---|---|---|
| Yale Faces | 15 | 11 | expression, glasses, three lighting directions |
| Extended Yale B, frontal pose | 28 | 64 | illumination, frontal to extreme side light |

`Datasets/yaleB_extended` holds **full frames** (192×168) with the lab, clothes and sometimes other people in view, and a different background for every subject. 1-NN on raw pixels, 20 training images per subject, 5 splits:

| Input | Accuracy (chance 3.6%) |
|---|---|
| Whole frame | 96.5 ± 0.5% |
| Two 20-pixel background strips, no face | **100.0 ± 0.0%** |
| Face crop | 66.4 ± 0.7% |

![Full frames with background strips, and face crops](figures/face_data_and_crops.png)

Full-frame accuracy measures background recognition. All experiments below use 64×56 face crops; the boxes come from a Haar-cascade detector ([`tools/detect_faces.py`](tools/detect_faces.py)), one per Yale image and one per Extended Yale B subject (head and camera are fixed while only the light changes). This reproduces the standard *Cropped* Extended Yale B setting.

### 4.2 Eigenfaces and Fisherfaces

![Mean face, eigenfaces, Fisherfaces, reconstructions](figures/face_eigenfaces_fisherfaces.png)

On Extended Yale B (20 training images per subject) the first three eigenfaces are light from the left, right and above, and together explain 72% of the pixel variance (90% needs 21 components). Fisherfaces concentrate on eyes, nose and mouth. In two dimensions PCA scatters each person across a lighting-ordered cloud; LDA separates the people:

![PCA vs LDA, 2-D](figures/face_pca_vs_lda_2d.png)

### 4.3 Accuracy vs number of components

![Accuracy vs number of components](figures/face_accuracy_vs_components.png)

Test accuracy at every $k$ (diagnostic only; 20 training images per subject, 5 splits). Best points on the grid: PCA 66.5%, KPCA $m=5$ 66.1%, $m=1$ 60.4%, $m=0.5$ 26.8%, PCA+LDA 94.7%, KPCA+LDA 94.1%. Here $\sigma=m\cdot\overline{d_{NN}}$, the mean nearest-neighbour distance among training images; $m=5$ is the rule used by Wang (2012).

### 4.4 Honest comparison

Hyper-parameters ($k$; σ multiplier $m\in\{0.5,1,2,5\}$; dimension $p$ before LDA) chosen on a validation split; test accuracy, mean ± std. Yale Faces: 5 train / 3 validation / 3 test per subject, 20 splits. Extended Yale B: $n$ train / 10 validation per subject, all remaining images test (672–1,372 per split), 10 splits.

| Method | Yale Faces (5 train) | Ext. Yale B (5) | (10) | (20) | (30) |
|---|---|---|---|---|---|
| PCA (Eigenfaces) | 74.4 ± 5.3 | 37.4 ± 1.8 | 51.9 ± 1.7 | 65.8 ± 1.4 | 72.6 ± 1.5 |
| PCA without top 3 | 78.1 ± 4.3 | 68.1 ± 1.8 | 79.6 ± 1.6 | 87.1 ± 1.2 | 90.1 ± 0.9 |
| KPCA (Gaussian) | 74.0 ± 6.1 | 37.1 ± 1.9 | 51.6 ± 1.7 | 65.7 ± 1.5 | 71.9 ± 1.7 |
| **PCA + LDA (Fisherfaces)** | **91.0 ± 4.6** | **74.8 ± 2.4** | **87.5 ± 1.3** | **94.1 ± 1.4** | **96.9 ± 0.9** |
| KPCA + LDA | 87.9 ± 4.6 | 71.9 ± 3.2 | 86.4 ± 1.2 | 94.1 ± 1.0 | 96.9 ± 0.8 |

![Honest comparison](figures/face_honest_comparison.png)

### 4.5 Why KPCA ≈ PCA on faces

Validation picks wide kernels ($m=5$ in every Extended Yale B split with ≥ 20 training images per subject, $m\in\{2,5\}$ with fewer, never $m=0.5$). How linear is the kernel at each width? On the 560 training images of one split:

| $m$ | σ | median $k(x_i,x_j)$ | corr$(\tilde K,\tilde G)$ |
|---|---|---|---|
| 0.5 | 790 | 0.000 | 0.162 |
| 1 | 1,579 | 0.009 | 0.552 |
| 2 | 3,159 | 0.311 | 0.898 |
| 5 | 7,897 | 0.829 | **0.995** |
| 10 | 15,794 | 0.954 | 1.000 |

At the width that works, the centred kernel matrix is the linear Gram matrix up to scale, so KPCA is PCA. Narrower kernels are genuinely nonlinear but too local: under strong side light the nearest images in pixel space share the *lighting*, not the person, and a distance-based kernel amplifies that. KPCA won in Part 1 because there neighbours shared the label and the structure was low-dimensional and smooth; raw-pixel faces under extreme lighting have neither property.

### 4.6 Why LDA helps

PCA keeps the directions of largest *total* variance, and under changing light that is lighting: dropping just the first three components raises Extended Yale B accuracy by 17–31 points. LDA removes nuisance variation systematically. Maximising $w^TS_Bw/w^TS_Ww$ rewards directions along which *different* people differ and penalises directions along which the *same* person varies — lighting, expression, glasses — so it keeps identity and suppresses illumination without being told which directions are lighting. The gain is largest with few training images per subject (+37 points at 5 images) and remains large at 30 (+24 points). KPCA + LDA matches PCA + LDA with enough training data and is slightly worse with little (Yale: 87.9 vs 91.0), consistent with 4.5. Section 4.7 shows that most of this gain is specific to the Euclidean 1-NN classifier.

### 4.7 Does the classifier matter?

Everything above ends with 1-NN on Euclidean distance. [`experiments/compare_classifiers.py`](experiments/compare_classifiers.py) keeps the rest of Section 4.4 — face crops, seeded splits, the five feature extractors and the validation protocol; it executes the notebook's own code — and replaces only that last step. Each classifier's own hyper-parameters are chosen on the validation split jointly with $k$, $p$ and σ. Its 1-NN results reproduce every number of the 4.4 table.

| Classifier | Rule | Chosen on validation |
|---|---|---|
| 1-NN, Euclidean | nearest training image (Section 4.4) | – |
| 1-NN, whitened + cosine | scale every feature to unit variance on the training set, then nearest training image by cosine similarity | – |
| Nearest class mean | nearest per-subject mean in feature space, Euclidean | – |
| Linear SVM | one-vs-rest linear SVM (scikit-learn `LinearSVC`) on globally scaled or whitened features | scaling, $C$ |
| SRC | sparse representation classification (Wright et al., 2009): write the test face as a sparse combination of all training faces, $\min_x \tfrac12\lVert b-Ax\rVert^2+\alpha\lVert x\rVert_1$, and pick the subject whose own coefficients reconstruct it with the smallest residual | $\alpha$ |

Whitening is exact here: PCA, KPCA and LDA coordinates are uncorrelated on the training set (for LDA because $V^TS_WV=I$ and $V^TS_BV=\Lambda$ make $V^T(S_W+S_B)V$ diagonal), so dividing each coordinate by its standard deviation turns Euclidean distance into Mahalanobis distance.

As a reference from outside linear algebra, **FaceNet** is a pretrained Inception-ResNet-v1 embedding network (Schroff et al., 2015) trained on VGGFace2 (Cao et al., 2018), from [facenet-pytorch](https://github.com/timesler/facenet-pytorch). It maps the same face region (the crop above at 160×160, grey copied to three channels) to 512 dimensions without fine-tuning ([`experiments/facenet_embeddings.py`](experiments/facenet_embeddings.py)); the same five classifiers then run on the embeddings.

Test accuracy (%), mean ± std over the splits of Section 4.4; bold: best classifier for that feature method and column. `PCA w/o top 3` and the per-split paired comparisons are in [`experiments/results/summary.md`](experiments/results/summary.md).

| Features | Classifier | Yale Faces (5 train) | Ext. Yale B (5) | (10) | (20) | (30) |
|---|---|---|---|---|---|---|
| PCA | 1-NN, Euclidean | 74.4 ± 5.3 | 37.4 ± 1.8 | 51.9 ± 1.7 | 65.8 ± 1.4 | 72.6 ± 1.5 |
|  | 1-NN, whitened + cosine | 81.2 ± 6.5 | 82.0 ± 1.8 | 90.8 ± 0.8 | 95.2 ± 0.8 | 96.5 ± 0.7 |
|  | Nearest class mean | 77.8 ± 6.0 | 16.9 ± 1.1 | 19.4 ± 1.6 | 22.4 ± 2.1 | 24.9 ± 2.5 |
|  | Linear SVM | **95.3 ± 2.5** | **82.9 ± 2.1** | **92.0 ± 1.3** | **96.6 ± 0.6** | **98.1 ± 0.6** |
|  | SRC | 77.6 ± 6.6 | 72.4 ± 2.6 | 89.2 ± 0.9 | 95.1 ± 0.9 | 96.6 ± 1.0 |
| KPCA | 1-NN, Euclidean | 74.0 ± 6.1 | 37.1 ± 1.9 | 51.6 ± 1.7 | 65.7 ± 1.5 | 71.9 ± 1.7 |
|  | 1-NN, whitened + cosine | 79.2 ± 5.2 | 77.7 ± 2.1 | 88.4 ± 1.1 | 93.7 ± 1.0 | 95.7 ± 0.8 |
|  | Nearest class mean | 77.3 ± 5.6 | 28.3 ± 1.7 | 39.7 ± 2.5 | 52.0 ± 2.2 | 60.5 ± 1.8 |
|  | Linear SVM | **93.8 ± 3.3** | **80.5 ± 2.2** | **91.1 ± 0.9** | **96.2 ± 0.9** | **97.4 ± 0.5** |
|  | SRC | 76.7 ± 7.2 | 68.9 ± 2.8 | 87.3 ± 1.3 | 94.8 ± 0.6 | 96.5 ± 0.8 |
| PCA + LDA | 1-NN, Euclidean | 91.0 ± 4.6 | 74.8 ± 2.4 | 87.5 ± 1.3 | 94.1 ± 1.4 | 96.9 ± 0.9 |
|  | 1-NN, whitened + cosine | 94.6 ± 4.0 | **82.5 ± 1.6** | 92.0 ± 1.1 | 96.2 ± 1.5 | 98.2 ± 0.5 |
|  | Nearest class mean | 89.9 ± 5.0 | 74.2 ± 3.2 | 88.5 ± 1.7 | 94.9 ± 1.2 | 96.9 ± 0.8 |
|  | Linear SVM | **96.1 ± 2.7** | 82.2 ± 2.1 | **92.4 ± 0.8** | **97.0 ± 0.4** | **98.3 ± 0.4** |
|  | SRC | 92.2 ± 4.1 | 79.1 ± 2.1 | 91.2 ± 0.8 | 96.5 ± 0.7 | **98.3 ± 0.3** |
| KPCA + LDA | 1-NN, Euclidean | 87.9 ± 4.6 | 71.9 ± 3.2 | 86.4 ± 1.2 | 94.1 ± 1.0 | 96.9 ± 0.8 |
|  | 1-NN, whitened + cosine | 93.3 ± 4.4 | **79.9 ± 1.9** | 90.8 ± 1.0 | 96.2 ± 0.8 | **97.8 ± 0.6** |
|  | Nearest class mean | 88.4 ± 5.5 | 71.6 ± 3.8 | 87.3 ± 1.6 | 94.2 ± 1.5 | 96.5 ± 1.4 |
|  | Linear SVM | **94.0 ± 3.1** | **79.9 ± 2.2** | **91.5 ± 0.9** | **96.4 ± 0.6** | 97.6 ± 0.6 |
|  | SRC | 91.0 ± 4.4 | 77.1 ± 2.8 | 90.2 ± 0.8 | 96.2 ± 0.7 | 97.6 ± 0.6 |
| FaceNet | 1-NN, Euclidean | **100.0 ± 0.0** | 80.4 ± 1.0 | 83.0 ± 0.6 | 85.4 ± 0.8 | 86.3 ± 1.0 |
|  | 1-NN, whitened + cosine | **100.0 ± 0.0** | 81.2 ± 0.9 | 83.3 ± 0.7 | 85.7 ± 0.9 | 86.6 ± 1.1 |
|  | Nearest class mean | **100.0 ± 0.0** | 80.6 ± 0.8 | 82.6 ± 0.7 | 83.8 ± 1.0 | 84.4 ± 0.6 |
|  | Linear SVM | **100.0 ± 0.0** | **82.7 ± 1.2** | **84.7 ± 0.8** | 86.1 ± 1.1 | **87.8 ± 1.5** |
|  | SRC | **100.0 ± 0.0** | 81.6 ± 0.8 | 83.9 ± 0.7 | **86.5 ± 1.1** | 87.7 ± 0.9 |

![Classifier comparison](figures/face_classifier_comparison.png)

**The classifier moves unsupervised features by up to 46 points.** On Extended Yale B, whitening + cosine raises PCA by 24–45 points and a linear SVM by 26–46, better in each of the 40 splits; KPCA gains as much (24–41 and 26–43). On Yale Faces the SVM adds 21 points to PCA (better in 20 of 20 splits). The cause is the one in 4.6: in PCA coordinates Euclidean distance weights every component by its variance, the first three components — the lighting — carry 72% of it, and so the nearest training image is the one under the most similar light. Whitening gives every component the same weight.

**LDA's advantage is mostly a 1-NN effect.** Gain of PCA + LDA over PCA with the same classifier, in points:

| Classifier | Yale Faces (5 train) | Ext. Yale B (5) | (10) | (20) | (30) |
|---|---|---|---|---|---|
| 1-NN, Euclidean | +16.6 | +37.4 | +35.7 | +28.3 | +24.4 |
| 1-NN, whitened + cosine | +13.3 | +0.5 | +1.2 | +1.0 | +1.7 |
| Linear SVM | +0.8 | −0.6 | +0.4 | +0.3 | +0.2 |

On Extended Yale B the nuisance is lighting, and it sits in a few high-variance components: whitening, which uses no labels, already removes LDA's advantage. On Yale Faces the nuisance — expression, glasses and three lighting directions, with 5 images per subject — is not confined to the top components, so labels are needed; but they can enter through the classifier instead of the projection. A linear SVM learns its own discriminative directions from the labels, and with it PCA alone comes within a point of PCA + LDA. LDA remains the most transparent way to see the class structure (the 2-D plot in 4.2) and the most compact representation ($C-1=27$ dimensions), but it is not the only route to the accuracy.

**KPCA still does not beat PCA.** With every classifier except nearest class mean, KPCA is 0.1–4.4 points below PCA, and KPCA + LDA 0–3.1 points below PCA + LDA: a better classifier does not uncover a nonlinear advantage. Nearest class mean prefers KPCA (28–61% vs 17–25% on Extended Yale B) but is far below every other classifier with both.

**Best results.** Highest mean over feature method and classifier (FaceNet excluded), against the best of Section 4.4:

| | Yale Faces (5 train) | Ext. Yale B (5) | (10) | (20) | (30) |
|---|---|---|---|---|---|
| Section 4.4: PCA + LDA, 1-NN | 91.0 | 74.8 | 87.5 | 94.1 | 96.9 |
| Best here | 96.1 | 83.5 | 92.5 | 97.0 | 98.3 |
| | PCA + LDA, SVM | PCA w/o top 3, SVM | PCA w/o top 3, SVM | PCA + LDA, SVM | PCA + LDA, SVM or SRC |

"Best here" is picked by test mean and is therefore slightly optimistic, but a fixed choice is nearly as good: PCA + LDA with a linear SVM beats PCA + LDA with 1-NN in 17 of 20 Yale splits (2 ties) and in all 40 Extended Yale B splits, by 1.4–7.5 points on average depending on the setting.

**The classifiers one by one.**

* *Linear SVM* is best or tied best (to one decimal) in 27 of the 30 (feature method, column) cells, including `PCA w/o top 3`, and never more than 0.4 points behind: the safest default.
* *1-NN with whitening + cosine* has nothing to train and stays within 3 points of the SVM on Extended Yale B (with PCA + LDA it is sometimes ahead). For Eigenfaces it is the cheapest large improvement.
* *Nearest class mean* matches 1-NN after LDA (−1.1 to +1.0 points) but fails on PCA features of Extended Yale B (17–25%): each subject's 5–30 training images were drawn under different lights, so without whitening the subject means differ mainly in lighting. After whitening it is within a point of the SVM (4.8).
* *SRC* gains about as much as whitening with 20 or more training images per subject, but less with 5 (PCA: 72.4% vs 82.0%): a face under a new light can only be assembled from enough images of the same person under other lights. It is also the slowest: on one Extended Yale B split with 30 training images per subject, choosing its hyper-parameters took 174 s, the SVM's 114 s, and the three nearest-neighbour rules together under 1 s. SRC is solved approximately with FISTA (Beck & Teboulle, 2009), 150 iterations per α, warm-started; 500 iterations change validation accuracy by 0–3 points in either direction.
* $C$ and α were often chosen at the small end of their grids; smaller values ($C=10^{-5}$, $\alpha=10^{-4}$) change validation accuracy by less than 1 point. For the SVM this is no accident: below about $C=10^{-3}$ its predictions no longer change at all (4.8).

**A pretrained network is not automatically better here.** FaceNet embeddings recognise every Yale test face with every classifier (20 of 20 splits), but reach only 80–88% on Extended Yale B. From 10 training images per subject on, every PCA, KPCA or LDA pipeline above that uses whitening or an SVM beats it (at 20: 86.1% vs 96.2–97.0% with the SVM). Its curve is nearly flat (1-NN: 80.4% → 86.3% from 5 to 30 images): the embedding is fixed, so more training images barely help, and extreme side lighting is probably rare in the web photos it was trained on. With 5 images per subject it beats Section 4.4's PCA + LDA (80.4% vs 74.8%) but not the best linear pipeline here (83.5%). Relative to 1-NN the classifier changes FaceNet by at most 2.3 points. Caveats: grey images, a Haar-box crop instead of landmark alignment, no fine-tuning.

### 4.8 Why the linear SVM wins

The linear SVM of 4.7 is not winning by its margin. On PCA features validation chose whitened features in 58 of 60 splits, $C\le10^{-3}$ in 44 and $C\le10^{-2}$ in 52 (KPCA: 55, 39, 47); at those values the SVM reduces exactly to a much simpler rule. [`experiments/why_svm.py`](experiments/why_svm.py) tests this; all tables are in [`experiments/results/why_svm.md`](experiments/results/why_svm.md).

**The small-C limit.** `LinearSVC` (LIBLINEAR) regularises the intercept as one more weight, $\min\tfrac12(\lVert w\rVert^2+b^2)+C\sum_i\max(0,1-y_i(w^Tx_i+b))$, so its dual is $w=\sum_i\alpha_iy_ix_i$, $b=\sum_i\alpha_iy_i$, $0\le\alpha_i\le C$, with $\alpha_i=C$ for every point inside the margin. For small enough $C$ every training image is inside the margin, so for the one-vs-rest problem of subject $c$, with whitened (zero-mean) features and $\bar x_c$ the subject's mean,

$$w_c=C\Bigl(\sum_{i\in c}x_i-\sum_{i\notin c}x_i\Bigr)=2Cn_c\,\bar x_c,\qquad b_c=C(2n_c-N).$$

With equally many training images per subject the decision is $\arg\max_c\bar x_c^{\,T}x$: correlation with each subject's mean whitened face, a **class-mean template**. The squared hinge loss (the `LinearSVC` default) has the same limit; Hastie et al. (2004, Section 3.1) describe the same start of the regularisation path for two balanced classes.

**It is exact on these data.** PCA, whitened, $k$ fixed at the value validation chose most often for the SVM, test accuracy, mean over the same splits:

| $C$ | Yale Faces (k = 30) | same prediction as template | training images inside the margin | Ext. Yale B, 20 train (k = 200) | same prediction as template | training images inside the margin |
|---|---|---|---|---|---|---|
| $10^{-6}$ – $10^{-3}$ | 95.2 | 100% | 100% | 96.6 | 100% | 100% |
| $10^{-2}$ | 95.2 | 100% | 100% | 96.6 | 99.5% | 87% |
| $10^{-1}$ | 94.8 | 96.8% | 69% | 96.0 | 97.3% | 41% |
| $1$ | 91.9 | 93.7% | 41% | 94.1 | 94.8% | 33% |
| template | 95.2 | – | – | 96.6 | – | – |

Up to $C=10^{-3}$ the cosine between $w_c$ and $\bar x_c$ is 1.000. Once images leave the margin and support vectors start to define the boundary, accuracy drops: with 5–30 images per subject, the most extreme images are a poor basis for it. Hastie et al. observe the same in a simulation with more dimensions than samples ("the most regularized models do the best here, not the maximal margin classifier").

**Two ingredients.** The template whitens and it averages. Test accuracy (%), full protocol of 4.4 with validation:

| Features | Classifier | Yale Faces (5 train) | Ext. Yale B (5) | (10) | (20) | (30) |
|---|---|---|---|---|---|---|
| PCA | 1-NN, Euclidean | 74.4 ± 5.3 | 37.4 ± 1.8 | 51.9 ± 1.7 | 65.8 ± 1.4 | 72.6 ± 1.5 |
|  | Class-mean template, not whitened | 68.4 ± 6.5 | 12.1 ± 1.8 | 14.3 ± 3.0 | 15.9 ± 1.1 | 15.3 ± 2.8 |
|  | 1-NN, whitened (Euclidean) | 75.9 ± 8.1 | 74.4 ± 2.1 | 84.5 ± 1.3 | 91.0 ± 1.1 | 93.5 ± 1.0 |
|  | Nearest class mean, whitened | 95.1 ± 2.9 | 82.4 ± 2.1 | 91.8 ± 1.0 | 96.5 ± 0.6 | 97.8 ± 0.7 |
|  | **Class-mean template, whitened** | **95.9 ± 2.1** | **83.0 ± 1.8** | **92.0 ± 1.3** | **96.8 ± 0.6** | **98.1 ± 0.6** |
|  | Linear SVM (4.7) | 95.3 ± 2.5 | 82.9 ± 2.1 | 92.0 ± 1.3 | 96.6 ± 0.6 | 98.1 ± 0.6 |
| KPCA | Class-mean template, whitened | 93.8 ± 4.4 | 80.5 ± 2.2 | 91.2 ± 0.8 | 96.1 ± 0.6 | 97.5 ± 0.8 |
|  | Linear SVM (4.7) | 93.8 ± 3.3 | 80.5 ± 2.2 | 91.1 ± 0.9 | 96.2 ± 0.9 | 97.4 ± 0.5 |

The template matches the tuned SVM (on average 0.0 to +0.6 points on PCA, within 0.1 on KPCA). Whitening is what matters on Extended Yale B: without it the subject means differ mainly in lighting, because each subject's training images were drawn under different lights, and the template falls to 12–16% (this is also why nearest class mean fails in 4.7). Averaging is what matters on Yale Faces: whitened 1-NN stays at 75.9%, the whitened template reaches 95.9%. On Extended Yale B averaging adds 5–9 points to whitened 1-NN.

**A per-component Fisher ratio.** In whitened coordinates the share of component $j$ in the template's scores is $\sum_c\bar x_{cj}^2/\sum_{c,l}\bar x_{cl}^2=r_j/\sum_lr_l$, with $r_j$ the between-subject share of that component's variance: the template weights every PCA direction by its own between/total ratio, a per-component version of LDA's criterion, computed by averaging. Share of the decision carried by components 1–3 (top row of the figure): Extended Yale B, 72.3% for Euclidean 1-NN, 1.5% whitened, 1.3% SVM, 1.7% LDA ($r_1,r_2,r_3=0.05,0.12,0.16$; median over the 200 components 0.07). Beyond the lighting, the SVM moves weight from the noisy tail (components 51–200: 75% of the whitened rule's decision, 41% of the SVM's) to the components in between, close to LDA. On Yale Faces the leading components carry identity ($r=0.53,0.70,0.41$) and the SVM gives the first 10 components 50% of its weight, whitening 33%.

![Where each rule looks, and the SVM against C](figures/face_why_svm.png)

So on these features SVM accuracy needs no SVM: whiten, average each subject's training images, correlate. That SVMs beat Eigenfaces with nearest neighbour was reported early (Phillips, 1998: 77–78% vs 54% identification on FERET, with an SVM on pairwise face differences); here the reason is this small-C limit.

## 5 Which method when

| Situation | Method | Why / caveats |
|---|---|---|
| No labels; roughly linear structure; compression, denoising, visualisation | **PCA** | Closed form, fast, interpretable components; projecting new data is one matrix product. |
| No labels; low-dimensional data on curved structure (rings, arcs, interactions); moderate $N$ | **KPCA** | Captures nonlinear structure, but costs an $N\times N$ eigendecomposition ($O(N^3)$), keeps the whole training set for projection, and is sensitive to the kernel and σ (tune on training data only). |
| Labelled classification with strong nuisance variation (lighting, expression) | **PCA + LDA**, or **PCA + linear SVM** | Both use the labels to suppress within-class variation: LDA in the projection (at most $C-1$ dimensions, easy to visualise), the SVM in the classifier. Either way, do not end with Euclidean 1-NN on raw PCA coordinates (4.7). |
| Comparing PCA (Eigenface) coordinates by distance | **Whiten, then cosine** | Euclidean distance is dominated by the highest-variance components, here the lighting; whitening adds 24–45 points on Extended Yale B and needs no labels (4.7). |
| $D\gg N$ (images) | PCA via the Gram matrix, then LDA | $S_W$ is singular in pixel space; the Gram trick keeps every eigenproblem $N\times N$. |
| Raw-pixel faces | Not KPCA (Gaussian) | Its useful width is near-linear; narrow widths follow lighting, not identity. |

Modern face recognition uses learned deep embeddings; Eigenfaces and Fisherfaces remain the clearest illustration of the linear algebra behind "learn a projection, then compare by distance". A pretrained embedding is not a drop-in improvement, though: under Extended Yale B's extreme lighting it stays at 80–88%, below whitened Eigenfaces (4.7).

## 6 What changed from the earlier version, and why

All notebooks were re-run and the data were audited. The previous face notebook reproduces its stored numbers exactly, so the problems below are in the design, not in execution.

| # | Problem | Effect | Fix |
|---|---|---|---|
| 1 | **Background leakage.** Full-frame Extended Yale B images, described in the old report as "cropped and aligned"; background strips alone identify the subject (100%). | The old ≈ 92% Extended Yale B results measured background recognition; PCA vs KPCA on them says nothing about faces. | Face crops (`tools/detect_faces.py`), frontal pose, 64 illuminations per subject. |
| 2 | **Yale Faces not cropped either** (320×243 with wall and shoulders; in a quick check, 1-NN on the 50-pixel side margins alone reached 59% vs 6.7% chance). | Nuisance signal in the features. | Per-image face crops. |
| 3 | **σ fixed at 5× the mean nearest-neighbour distance.** | KPCA ≈ PCA was largely built in (corr$(\tilde K,\tilde G)=0.995$). | σ multiplier chosen on validation; the kernel regime is measured (4.5). |
| 4 | **$k$ chosen on the test set** in most tables. | Optimistic numbers. | All hyper-parameters chosen on a validation split. |
| 5 | **LDA only in draft notebooks**, each on one split with 15 test images and best-on-test selection; one draft found KPCA+LDA 13 points *worse* than KPCA, another found PCA+LDA 0–27 points better than PCA. | Contradictory, noise-dominated conclusions. | LDA and KPCA+LDA in the main protocol with 10–20 splits and 45–1,372 test images per split. |
| 6 | **Comparison with Wang (2012).** Wang's 11.54% (KPCA) vs 23.08% (PCA) test error comes from 2 subjects and 26 test images — 3 vs 6 errors. | Not evidence of a general KPCA advantage; not comparable to a 28-subject benchmark. | Cited with this context. |
| 7 | **Memory.** All 16,128 frames were read as float64 (≈ 4.2 GB). On an 8 GB machine the notebook swapped heavily (≈ 23 minutes in our run). | Slow or failing runs. | uint8 storage, only the 1,792 frontal-pose images; the new notebook runs in ≈ 5 minutes. |
| 8 | **Pose naming.** `yaleB16` numbers poses P01–P09 instead of P00–P08. | Wrong pose for any per-pose selection. | Frontal pose = lowest index present. |
| 9 | **Duplicated code.** PCA and KPCA were implemented twice in the synthetic notebook and again in every face notebook. | Hard to read and maintain. | One implementation per method; the refactored synthetic notebook reproduces its previous numbers exactly. |
| 10 | **One classifier only.** Every face result ended with Euclidean 1-NN. | Understated PCA (by up to 46 points on Extended Yale B) and credited LDA with a gain that whitening or a linear SVM also delivers. | Section 4.7: four more classifiers and a pretrained network on the same splits. |

The three draft notebooks and an unrelated third-party PDF were removed from `archive/` (their content is merged here; they remain in the git history).

## 7 Is another dataset needed?

Not for the conclusions above: cropping the existing images reproduces the standard benchmark. Options for extending the lesson:

* **The official Cropped Extended Yale B** (38 subjects × 64 illuminations, 168×192 crops) adds 10 subjects. The UCSD download link now returns 404; a 58 MB copy is listed on [Academic Torrents](https://academictorrents.com/details/aad8bf8e6ee5d8a3bf46c7ab5adfacdd8ad36247). Cite Lee, Ho & Kriegman (2005) when using it.
* **Standard illumination protocol on the same data:** train on near-frontal lighting, test on the extreme-lighting subsets (from the azimuth/elevation in the file names). This tests extrapolation rather than interpolation of lighting.
* **LFW** (`sklearn.datasets.fetch_lfw_people`, a download of a few hundred MB): unconstrained photos, for showing where linear methods stop working.
* **AT&T / ORL**, already in `Datasets/att_faces` but not used: pose and expression with mild lighting.

## 8 Reproducing

See [README.md](README.md). Part 1 runs in under a minute, Part 2 in about five minutes on a laptop CPU. All splits are seeded.

The classifier comparison of Section 4.7 takes about 55 minutes with 4 processes on an 8-core laptop (`experiments/compare_classifiers.py`); the FaceNet rows need PyTorch and facenet-pytorch for `experiments/facenet_embeddings.py`, which are not project dependencies. `experiments/summarize.py` writes the tables and the figure. Section 4.8 (`experiments/why_svm.py`) takes about 2.5 minutes. The FaceNet weights are an old-format PyTorch pickle; the script loads them only if their SHA-256 matches the file that was inspected (it contains only tensors).

## References

* Turk, M. & Pentland, A. (1991). Eigenfaces for recognition. *Journal of Cognitive Neuroscience*, 3(1), 71–86.
* Belhumeur, P. N., Hespanha, J. P. & Kriegman, D. J. (1997). Eigenfaces vs. Fisherfaces: recognition using class specific linear projection. *IEEE TPAMI*, 19(7), 711–720.
* Schölkopf, B., Smola, A. & Müller, K.-R. (1998). Nonlinear component analysis as a kernel eigenvalue problem. *Neural Computation*, 10(5), 1299–1319.
* Georghiades, A. S., Belhumeur, P. N. & Kriegman, D. J. (2001). From few to many: illumination cone models for face recognition under variable lighting and pose. *IEEE TPAMI*, 23(6), 643–660.
* Lee, K.-C., Ho, J. & Kriegman, D. (2005). Acquiring linear subspaces for face recognition under variable lighting. *IEEE TPAMI*, 27(5), 684–698.
* Wang, Q. (2012). Kernel principal component analysis and its applications in face recognition and active shape models. *arXiv:1207.3538*.
* Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer.
* Wright, J., Yang, A. Y., Ganesh, A., Sastry, S. S. & Ma, Y. (2009). Robust face recognition via sparse representation. *IEEE TPAMI*, 31(2), 210–227.
* Phillips, P. J. (1998). Support vector machines applied to face recognition. *Advances in Neural Information Processing Systems 11* (NIPS 1998), 803–809.
* Hastie, T., Rosset, S., Tibshirani, R. & Zhu, J. (2004). The entire regularization path for the support vector machine. *Journal of Machine Learning Research*, 5, 1391–1415.
* Beck, A. & Teboulle, M. (2009). A fast iterative shrinkage-thresholding algorithm for linear inverse problems. *SIAM Journal on Imaging Sciences*, 2(1), 183–202.
* Schroff, F., Kalenichenko, D. & Philbin, J. (2015). FaceNet: a unified embedding for face recognition and clustering. *CVPR*, 815–823.
* Cao, Q., Shen, L., Xie, W., Parkhi, O. M. & Zisserman, A. (2018). VGGFace2: a dataset for recognising faces across pose and age. *IEEE FG*, 67–74.
