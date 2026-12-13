# Part 1 · PCA is an eigenvalue problem

*Series: Linear algebra for face recognition — 1 PCA · [2 Kernel PCA](02-kernel-pca.md) · [3 Faces: PCA vs KPCA](03-faces-pca-vs-kpca.md) · [4 Fisherfaces (LDA)](04-fisherfaces-lda.md)*

Principal Component Analysis is usually introduced as "find the directions of largest variance". Underneath that sentence is one of the cleanest results of linear algebra: the spectral theorem for symmetric matrices. This post derives PCA from that angle, shows the trick that makes it usable on images, and ends with the data on which it fails.

Code: [`01_pca_vs_kpca_synthetic.ipynb`](../01_pca_vs_kpca_synthetic.ipynb), Sections 1–3.

## From "maximum variance" to $Sw=\lambda w$

Put $N$ centred samples $\tilde x_i\in\mathbb{R}^D$ in the rows of $\tilde X$. Project every sample onto a unit vector $w$: the projections are $\tilde X w$ and their variance is

$$\operatorname{Var}(w) = \frac{1}{N-1}\,\|\tilde X w\|^2 = w^T S\, w,\qquad S=\frac{1}{N-1}\tilde X^T\tilde X .$$

Maximise $w^TSw$ subject to $w^Tw=1$. The Lagrangian $w^TSw-\lambda(w^Tw-1)$ has gradient $2Sw-2\lambda w$, so every stationary point satisfies

$$S\,w=\lambda\,w,$$

and at such a point the variance equals $w^TSw=\lambda$. The best direction is the eigenvector with the largest eigenvalue; the next best direction orthogonal to it is the second eigenvector, and so on. Because $S$ is symmetric and positive semi-definite, the spectral theorem guarantees real eigenvalues $\lambda_1\ge\dots\ge\lambda_D\ge0$ and an orthonormal eigenbasis — PCA is simply a rotation into that basis, followed by dropping the axes with small $\lambda$.

The notebook's first section is an interactive slider: rotate a projection axis and watch the projected variance trace a curve whose maximum sits exactly on the first eigenvector.

## A first example

Thirty points scattered along the line $x_2\approx0.5\,x_1$:

![Linear data with its two principal directions](../figures/synthetic_linear_pca.png)

The covariance eigenvalues are 10.19 and 0.074, so the first component carries 99.3% of the variance. Projecting onto it loses almost nothing: the data really are one-dimensional.

## The SVD view

Write the thin SVD $\tilde X=U\Sigma V^T$. Then

$$S=\frac{1}{N-1}V\Sigma^2V^T,$$

so the principal directions are the right singular vectors of the data matrix and $\lambda_m=\sigma_m^2/(N-1)$. Numerically this is how PCA is usually computed.

## The Gram-matrix trick

Faces make $S$ awkward: a 64×56 crop has $D=3{,}584$ pixels, so $S$ is $3{,}584\times3{,}584$, while we may have only a few hundred images. Look instead at the $N\times N$ **Gram matrix** $G=\tilde X\tilde X^T$, whose entries are inner products $\tilde x_i^T\tilde x_j$. If $Gu=\mu u$ then

$$S(\tilde X^Tu)=\frac{1}{N-1}\tilde X^T(\tilde X\tilde X^Tu)=\frac{\mu}{N-1}(\tilde X^Tu).$$

So $w=\tilde X^Tu/\sqrt{\mu}$ is a unit eigenvector of $S$ (its length is $\sqrt{u^TGu}=\sqrt\mu$), and the training projections are $\tilde Xw=\sqrt{\mu}\,u$. Two consequences carry the rest of the series:

1. **Small eigenproblems.** Eigenfaces solve an $N\times N$ problem, never a $D\times D$ one.
2. **Only inner products matter.** Every principal direction is a combination of the data points, and projecting a new point needs only its inner products with the training points. Part 2 replaces those inner products by a kernel.

## Where PCA fails

PCA can rotate and drop axes, nothing more. When the classes are separated by a curved boundary, every one-dimensional linear projection mixes them:

![PCA projections of rings, moons and XOR collapse the classes](../figures/synthetic_pca_fails.png)

Measured with 1-nearest-neighbour classification on the first principal component (20 random 70/30 splits):

| Data | 1-NN accuracy on PC1 |
|---|---|
| Concentric rings (3 classes) | 66 ± 7% |
| Two moons | 77 ± 5% |
| XOR clusters | 47 ± 7% (chance) |

On XOR the first component is almost exactly the $x_1$ axis (eigenvalues 8.95 vs 1.02), and both classes occupy the same range of $x_1$.

## Takeaways

* PCA = eigendecomposition of the covariance matrix; eigenvalues are variances along the eigenvectors.
* The same eigenvectors come from the much smaller Gram matrix, which needs only inner products between samples.
* Linear projections cannot unbend curved structure. [Part 2](02-kernel-pca.md) keeps the eigenproblem and changes the inner product.
