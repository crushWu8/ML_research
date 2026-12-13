# Part 2 · Kernel PCA: the same eigenproblem on a different matrix

*Series: Linear algebra for face recognition — [1 PCA](01-pca-is-an-eigenvalue-problem.md) · 2 Kernel PCA · [3 Faces: PCA vs KPCA](03-faces-pca-vs-kpca.md) · [4 Fisherfaces (LDA)](04-fisherfaces-lda.md)*

[Part 1](01-pca-is-an-eigenvalue-problem.md) ended with two facts: PCA only needs the inner products $x_i^Tx_j$, and linear projections cannot unbend curved data. Kernel PCA combines them: change the inner product, keep the eigenproblem.

Code: [`01_pca_vs_kpca_synthetic.ipynb`](../01_pca_vs_kpca_synthetic.ipynb), Sections 4–6.

## The kernel trick

Map every point with a nonlinear feature map $\phi(x)$ and run PCA on $\phi(x_1),\dots,\phi(x_N)$. By the Gram-matrix trick we never need $\phi$ itself, only

$$k(x_i,x_j)=\phi(x_i)^T\phi(x_j).$$

A concrete case: for $x\in\mathbb{R}^2$ the kernel $k(x,y)=(x^Ty)^2$ equals $\phi(x)^T\phi(y)$ with $\phi(x)=(x_1^2,\ \sqrt2\,x_1x_2,\ x_2^2)$. Computing $(x^Ty)^2$ is cheaper than building $\phi$, and for the Gaussian kernel $k(x,y)=\exp(-\|x-y\|^2/2\sigma^2)$ the feature space is infinite-dimensional, so the kernel is the only option.

## The algorithm

1. Kernel matrix $K_{ij}=k(x_i,x_j)$ on the training set.
2. Centre it in feature space (subtract the mean of the $\phi(x_i)$, using only kernel values):
   $\tilde K=K-\mathbf 1_NK-K\mathbf 1_N+\mathbf 1_NK\mathbf 1_N$, where $\mathbf 1_N$ is the $N\times N$ matrix of $1/N$.
3. Eigendecompose $\tilde Ku_m=\mu_mu_m$ and set $\alpha^{(m)}=u_m/\sqrt{\mu_m}$ (so the feature-space axis has unit length).
4. Project any point: $z_m(x)=\sum_i\alpha_i^{(m)}\tilde k(x,x_i)$, with $\tilde k$ centred using the *training* statistics.

With the linear kernel $k(x,y)=x^Ty$ this is exactly PCA. The price: an $N\times N$ eigenproblem ($O(N^3)$), and the whole training set must be kept to project new points.

## What the kernel buys

Three nonlinear toy problems, each with one PCA component vs one KPCA component:

![Rings: Gaussian KPCA](../figures/synthetic_kpca_rings.png)
![Moons: Gaussian KPCA](../figures/synthetic_kpca_moons.png)
![XOR: quadratic KPCA](../figures/synthetic_kpca_xor.png)

1-NN accuracy using only the first component, mean ± std over 20 stratified 70/30 splits. The Gaussian σ is chosen by 5-fold cross-validation on the training part of each split; the test part never influences it.

| Data | Kernel | PCA, k = 1 | KPCA, k = 1 |
|---|---|---|---|
| Rings | Gaussian, σ by CV | 66.4 ± 6.6% | **90.7 ± 7.6%** |
| Moons | Gaussian, σ by CV | 76.8 ± 5.3% | 79.0 ± 6.3% |
| XOR | $(x^Ty)^2$ | 46.8 ± 7.4% | **100.0 ± 0.0%** |

![1-NN accuracy vs number of components](../figures/synthetic_1nn_vs_k.png)

For XOR the first kernel component is the cross term $x_1x_2$, whose sign *is* the class. For rings it is essentially the radius.

## The kernel is a modelling decision

Two settings that look innocent change the outcome:

* **The constant in the polynomial kernel.** With $(x^Ty+1)^2$ instead of $(x^Ty)^2$, the feature map also contains $x_1$ and $x_2$. The large variance of $x_1$ leaks into the first component and XOR accuracy at $k=1$ falls from 100% to 86 ± 14%.
* **The Gaussian width.** On moons a hand-picked σ = 0.5 gives 70 ± 3%; σ chosen by cross-validation gives 79 ± 6%. Kernel PCA ranks components by variance *in feature space*, which is not the same as class separability.

The width also has two limits worth remembering for faces:

* $\sigma\to\infty$: $e^{-d^2/2\sigma^2}\approx1-d^2/2\sigma^2$. After centring, the constant and the squared-norm terms cancel and $\tilde K\approx\tilde G/\sigma^2$: **KPCA becomes PCA**.
* $\sigma\to0$: $K\to I$, every point is equally far from every other, and the components carry no structure.

## Clustering

The same projections fed to K-Means (adjusted Rand index, 1 = perfect):

| Data | K-Means on PCA | K-Means on KPCA | Spectral clustering (reference) |
|---|---|---|---|
| Rings | 0.13 | 0.55 | 0.31 |
| Moons | 0.22 | 0.38 | 0.74 |
| XOR | −0.01 | **1.00** | 0.25 |

![Clustering comparison](../figures/synthetic_clustering.png)

KPCA rescues clustering only when the kernel encodes exactly the right structure (XOR). Otherwise the clusters stay non-convex in the kernel space and K-Means still struggles.

## Takeaways

* KPCA is PCA on a centred kernel matrix; with a linear kernel it is PCA.
* The right kernel turns curved structure into variance that one component can capture.
* Kernel and width must be chosen on training data only; a large Gaussian width silently turns KPCA back into PCA.

Faces are next: thousands of pixels, hundreds of images, and strong lighting changes. [Part 3](03-faces-pca-vs-kpca.md) asks whether the kernel still helps.
