# Part 3 · Faces: does the kernel help?

*Series: Linear algebra for face recognition — [1 PCA](01-pca-is-an-eigenvalue-problem.md) · [2 Kernel PCA](02-kernel-pca.md) · 3 Faces: PCA vs KPCA · [4 Fisherfaces (LDA)](04-fisherfaces-lda.md)*

Parts 1 and 2 built PCA and Kernel PCA on toy data, where the right kernel turned a hopeless linear projection into a near-perfect one. Faces are the classic application of PCA ("Eigenfaces"), so the natural question is whether a Gaussian kernel improves them too. Before answering, there is a lesson about data that cost this project one full round of experiments.

Code: [`02_face_recognition.ipynb`](../02_face_recognition.ipynb), Sections 1, 3, 4 and 6.

## First, check what the classifier is looking at

The Extended Yale B copy used here contains **full frames** (192×168): the face, but also the lab, the subject's clothes and sometimes other people. Each subject was photographed in front of a different background. A quick test — 1-NN on raw pixels, 20 training images per subject, 5 random splits, frontal pose — on three views of the same images:

| Input | 1-NN accuracy (28 subjects, chance 3.6%) |
|---|---|
| Whole frame | 96.5 ± 0.5% |
| **Two 20-pixel strips of background at the image edges, no face** | **100.0 ± 0.0%** |
| Face crop only | 66.4 ± 0.7% |

![Full frames with the background strips marked, and the face crops](../figures/face_data_and_crops.png)

The background identifies the person perfectly. An earlier version of this study reported ≈ 92% for both PCA and KPCA on these full frames; those numbers measured *background* recognition, which is why every method looked equally good. All experiments below use 64×56 face crops (boxes from a Haar-cascade face detector), which reproduces the standard *Cropped* Extended Yale B benchmark: 28 subjects × 64 lighting directions.

The face-only task is genuinely hard, because illumination changes a face more than identity does:

![One subject under 12 of its 64 lighting directions](../figures/face_yaleB_illumination.png)

## Eigenfaces see the light

Fit PCA on 20 images per subject (560 images, 3,584 pixels — the Gram-matrix trick from Part 1 makes this a 560×560 eigenproblem). The mean face and the first eigenfaces:

![Mean face, eigenfaces, Fisherfaces and reconstructions](../figures/face_eigenfaces_fisherfaces.png)

Eigenfaces 1 and 2 are light from the left and from the right; eigenface 3 is light from above. The directions of largest pixel variance are lighting directions. In two dimensions the PCA projection of six people is a single cloud, organised by light rather than by person (left):

![PCA vs LDA projections of six subjects](../figures/face_pca_vs_lda_2d.png)

(The right panel is LDA, the subject of [Part 4](04-fisherfaces-lda.md).)

## PCA vs KPCA

Accuracy against the number of components, for PCA and for Gaussian KPCA at three kernel widths $\sigma=m\cdot\overline{d_{NN}}$ ($\overline{d_{NN}}$ = mean distance to the nearest training image; $m=5$ is the rule recommended by Wang, 2012):

![Accuracy vs number of components](../figures/face_accuracy_vs_components.png)

* KPCA with $m=5$ traces the PCA curve.
* Narrower kernels are clearly *worse*, not better.

With every hyper-parameter — $k$ and $m$ — chosen on a separate validation split, the test set touched once, and 1-NN with Euclidean distance as the classifier:

| Method | Yale Faces (5 train / subject) | Ext. Yale B (5) | (10) | (20) | (30) |
|---|---|---|---|---|---|
| PCA | 74.4 ± 5.3% | 37.4 ± 1.8% | 51.9 ± 1.7% | 65.8 ± 1.4% | 72.6 ± 1.5% |
| KPCA (Gaussian, $k$ and $m$ by validation) | 74.0 ± 6.1% | 37.1 ± 1.9% | 51.6 ± 1.7% | 65.7 ± 1.5% | 71.9 ± 1.7% |
| PCA without the top 3 components | 78.1 ± 4.3% | 68.1 ± 1.8% | 79.6 ± 1.6% | 87.1 ± 1.2% | 90.1 ± 0.9% |

Mean ± std of test accuracy over 20 (Yale) or 10 (Extended Yale B) random splits; 672–1,372 test images per Extended Yale B split. KPCA and PCA are within one point everywhere. The last row is a hint for Part 4: throwing away the three "lighting" eigenfaces is worth 17–31 points on Extended Yale B. All of these numbers end with 1-NN on Euclidean distance; [Part 4](04-fisherfaces-lda.md#does-the-classifier-matter) shows that changing only that last step, to a whitened cosine distance or a linear SVM, lifts PCA and KPCA by 24 to 46 points on Extended Yale B.

## Why the kernel does not help

Two complementary reasons.

**The width that works is the width at which the kernel is linear.** For $\sigma\gg d$, $e^{-d^2/2\sigma^2}\approx1-d^2/2\sigma^2$; after centring, the constant and squared-norm terms cancel and $\tilde K\approx\tilde G/\sigma^2$, the centred linear Gram matrix — i.e. PCA. Measured on the training images:

| $m$ | σ | median $k(x_i,x_j)$ | corr$(\tilde K,\tilde G)$ |
|---|---|---|---|
| 0.5 | 790 | 0.000 | 0.162 |
| 1 | 1,579 | 0.009 | 0.552 |
| 2 | 3,159 | 0.311 | 0.898 |
| 5 | 7,897 | 0.829 | 0.995 |
| 10 | 15,794 | 0.954 | 1.000 |

At $m=5$ the kernel matrix is a 0.995-correlated copy of the linear one. Validation picks $m=5$ in every Extended Yale B split with 20 or more training images per subject, and never $m=0.5$.

**Narrow kernels are local, and locality is wrong here.** A Gaussian kernel says "nearby in pixel space means similar". Under strong side light, the nearest images in pixel space are images with the *same lighting*, often of a different person. Making the kernel more local amplifies exactly that confusion; at $m=0.5$ the median kernel value between two training images is 0.000 and the embedding carries almost no structure.

Compare the toy problems of Part 2, where KPCA won: there, neighbours in input space shared the label, and the structure was low-dimensional and smooth. Raw-pixel faces under extreme lighting satisfy neither condition.

## Takeaways

* Audit the data before comparing models: a 20-pixel strip of background was a perfect "face recogniser".
* On cropped faces, Gaussian KPCA is at best equal to PCA; the width that ties is the width at which the kernel is linear.
* PCA's leading components encode illumination. Dropping the first three already helps a lot — a hint that the problem is *which* directions are kept, and how much weight they get, not linearity.

One fix is to tell the projection which images belong to the same person. That is LDA — [Part 4](04-fisherfaces-lda.md), which also tries a second fix: measuring distances differently.
