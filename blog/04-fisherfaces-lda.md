# Part 4 · Fisherfaces: letting the labels choose the projection

*Series: Linear algebra for face recognition — [1 PCA](01-pca-is-an-eigenvalue-problem.md) · [2 Kernel PCA](02-kernel-pca.md) · [3 Faces: PCA vs KPCA](03-faces-pca-vs-kpca.md) · 4 Fisherfaces (LDA)*

[Part 3](03-faces-pca-vs-kpca.md) ended with a diagnosis: PCA and Kernel PCA keep the directions of largest *variance*, and on faces under changing light the largest variance is the light. Neither method knows which images belong to the same person. Linear Discriminant Analysis does.

Code: [`02_face_recognition.ipynb`](../02_face_recognition.ipynb), Sections 2, 3 and 5.

## Two scatter matrices

Given features $z_i$ with labels, class means $\mu_c$ (with $n_c$ images) and global mean $\mu$:

$$S_W=\sum_c\sum_{i\in c}(z_i-\mu_c)(z_i-\mu_c)^T \quad\text{(within-person spread)},$$
$$S_B=\sum_c n_c(\mu_c-\mu)(\mu_c-\mu)^T \quad\text{(between-person spread)}.$$

A good projection $w$ makes the people far apart relative to how much each person varies:

$$J(w)=\frac{w^TS_Bw}{w^TS_Ww}.$$

## A generalised eigenproblem

$J$ is a ratio of quadratic forms (a generalised Rayleigh quotient). Setting its gradient to zero gives

$$S_Bw=\lambda\,S_Ww,$$

and at a solution $J(w)=\lambda$. So the best directions are the top generalised eigenvectors of the pair $(S_B,S_W)$ — the same spectral machinery as PCA, with $S_W$ playing the role of the metric. When $S_W$ is invertible this is the ordinary eigenproblem of $S_W^{-1}S_B$; numerically one solves the symmetric-definite form directly (`scipy.linalg.eigh(S_B, S_W)`).

Two rank facts decide how LDA is used in practice:

* **$\operatorname{rank}S_B\le C-1$.** $S_B$ is a sum of $C$ rank-one matrices whose vectors $\mu_c-\mu$ are linearly dependent (their weighted sum is zero). LDA therefore gives at most $C-1$ useful directions: 14 for Yale Faces, 27 for Extended Yale B.
* **$\operatorname{rank}S_W\le N-C$.** Each class contributes at most $n_c-1$ independent deviations. With $D=3{,}584$ pixels and a few hundred images, $S_W$ is singular in pixel space and the eigenproblem is ill-posed.

**Fisherfaces** (Belhumeur, Hespanha & Kriegman, 1997) fix the second problem with a two-step projection: PCA to $p\le N-C$ dimensions, where $S_W$ is invertible, then LDA to $C-1$ dimensions. The overall projection $W_{\text{PCA}}W_{\text{LDA}}$ maps pixels straight to the discriminant space; its columns, reshaped to images, are the Fisherfaces. Replacing PCA by Kernel PCA in the first step gives kernel Fisherfaces.

## What LDA sees

Fit on the same Extended Yale B split as in Part 3 (20 images per subject, PCA to $p=150$, then LDA to 27 dimensions). The middle row shows the first Fisherfaces next to the eigenfaces:

![Eigenfaces (top) and Fisherfaces (middle)](../figures/face_eigenfaces_fisherfaces.png)

Eigenfaces are smooth lighting patterns. Fisherfaces look like high-pass filtered faces: they weight eyes, nose, mouth and face outline — the regions where people differ — and are nearly blind to the slow brightness gradients that lighting produces. The two-dimensional projections make the difference concrete:

![PCA vs LDA projections of six subjects](../figures/face_pca_vs_lda_2d.png)

PCA's first two components are a lighting map in which six people overlap completely. LDA's first two discriminants already separate several of them.

## Results

Same protocol as Part 3: every hyper-parameter (PCA/KPCA dimension $p$ before LDA, kernel width) chosen on a validation split, test set used once, mean ± std over random splits.

| Method | Yale Faces (5 train / subject) | Ext. Yale B (5) | (10) | (20) | (30) |
|---|---|---|---|---|---|
| PCA (Eigenfaces) | 74.4 ± 5.3% | 37.4 ± 1.8% | 51.9 ± 1.7% | 65.8 ± 1.4% | 72.6 ± 1.5% |
| KPCA | 74.0 ± 6.1% | 37.1 ± 1.9% | 51.6 ± 1.7% | 65.7 ± 1.5% | 71.9 ± 1.7% |
| **PCA + LDA (Fisherfaces)** | **91.0 ± 4.6%** | **74.8 ± 2.4%** | **87.5 ± 1.3%** | **94.1 ± 1.4%** | **96.9 ± 0.9%** |
| KPCA + LDA | 87.9 ± 4.6% | 71.9 ± 3.2% | 86.4 ± 1.2% | 94.1 ± 1.0% | 96.9 ± 0.8% |

![Honest comparison across methods and training sizes](../figures/face_honest_comparison.png)

* **Fisherfaces win everywhere**: +17 points on Yale Faces, +24 to +37 points on Extended Yale B. The gain is largest when each person has only a few training images — exactly when PCA's lighting directions dominate.
* **The kernel adds nothing on top.** KPCA + LDA ties PCA + LDA with 20+ training images per subject and is slightly worse with fewer, as expected from Part 3: the kernel width that works is near-linear, and the extra tuning knob costs a little with little validation data.

![Accuracy vs the dimension before LDA](../figures/face_accuracy_vs_components.png)

The right panel above shows LDA's accuracy as a function of the PCA dimension $p$ kept before it: anything from about 75 to 300 works, so the method is not fragile.

## Why the labels matter

Part 3 showed that the problem with Eigenfaces is not linearity but *which* directions are kept. PCA ranks directions by total variance; on faces under changing light, the top of that ranking is illumination. LDA ranks directions by the ratio of between-person to within-person variance. Lighting changes a person's images a lot (large $w^TS_Ww$) without telling people apart (small $w^TS_Bw$), so lighting directions get a ratio near zero and are discarded — LDA learns to ignore lighting from the labels alone, without being told what lighting is.

That is also why a kernel cannot do the same job. A Gaussian kernel only knows distances in pixel space, and in pixel space two differently lit images of one person are far apart. No choice of σ changes that; information about *who is who* has to come from the labels.

## Limits

* At most $C-1$ discriminant directions, and LDA needs several images per person to estimate $S_W$.
* Linear in the PCA features: large pose changes remain hard.
* It separates the people it was trained on; new people need retraining (or a learned metric, which is where deep face embeddings took over).

## Series summary

| | PCA | KPCA | LDA |
|---|---|---|---|
| Matrix | covariance / Gram | centred kernel matrix | $S_W^{-1}S_B$ |
| Labels | no | no | yes |
| Strength | fast, linear structure | nonlinear low-dimensional structure | removes within-class nuisance variation |
| On faces under changing light | keeps lighting | = PCA at useful σ | keeps identity |

Linear algebra does all of the work: every method in this series is an eigenproblem, and the difference between them is only which matrix gets diagonalised.
