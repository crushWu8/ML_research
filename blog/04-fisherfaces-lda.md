# Part 4 · Fisherfaces: letting the labels choose the projection

*Series: Linear algebra for face recognition — [1 PCA](01-pca-is-an-eigenvalue-problem.md) · [2 Kernel PCA](02-kernel-pca.md) · [3 Faces: PCA vs KPCA](03-faces-pca-vs-kpca.md) · 4 Fisherfaces (LDA)*

[Part 3](03-faces-pca-vs-kpca.md) ended with a diagnosis: PCA and Kernel PCA keep the directions of largest *variance*, and on faces under changing light the largest variance is the light. Neither method knows which images belong to the same person. Linear Discriminant Analysis does.

Code: [`02_face_recognition.ipynb`](../02_face_recognition.ipynb), Sections 2, 3 and 5; the classifier comparison at the end is in [`experiments/`](../experiments/).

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

Same protocol as Part 3, including the classifier at the end (1-NN, Euclidean distance): every hyper-parameter (PCA/KPCA dimension $p$ before LDA, kernel width) chosen on a validation split, test set used once, mean ± std over random splits.

| Method | Yale Faces (5 train / subject) | Ext. Yale B (5) | (10) | (20) | (30) |
|---|---|---|---|---|---|
| PCA (Eigenfaces) | 74.4 ± 5.3% | 37.4 ± 1.8% | 51.9 ± 1.7% | 65.8 ± 1.4% | 72.6 ± 1.5% |
| KPCA | 74.0 ± 6.1% | 37.1 ± 1.9% | 51.6 ± 1.7% | 65.7 ± 1.5% | 71.9 ± 1.7% |
| **PCA + LDA (Fisherfaces)** | **91.0 ± 4.6%** | **74.8 ± 2.4%** | **87.5 ± 1.3%** | **94.1 ± 1.4%** | **96.9 ± 0.9%** |
| KPCA + LDA | 87.9 ± 4.6% | 71.9 ± 3.2% | 86.4 ± 1.2% | 94.1 ± 1.0% | 96.9 ± 0.8% |

![Honest comparison across methods and training sizes](../figures/face_honest_comparison.png)

* **With this classifier, Fisherfaces win everywhere**: +17 points on Yale Faces, +24 to +37 points on Extended Yale B. The gain is largest when each person has only a few training images — exactly when PCA's lighting directions dominate. How much of the gain is due to the 1-NN is the subject of [the last section](#does-the-classifier-matter).
* **The kernel adds nothing on top.** KPCA + LDA ties PCA + LDA with 20+ training images per subject and is slightly worse with fewer, as expected from Part 3: the kernel width that works is near-linear, and the extra tuning knob costs a little with little validation data.

![Accuracy vs the dimension before LDA](../figures/face_accuracy_vs_components.png)

The right panel above shows LDA's accuracy as a function of the PCA dimension $p$ kept before it: anything from about 75 to 300 works, so the method is not fragile.

## Why the labels matter

Part 3 showed that the problem with Eigenfaces is not linearity but *which* directions are kept. PCA ranks directions by total variance; on faces under changing light, the top of that ranking is illumination. LDA ranks directions by the ratio of between-person to within-person variance. Lighting changes a person's images a lot (large $w^TS_Ww$) without telling people apart (small $w^TS_Bw$), so lighting directions get a ratio near zero and are discarded — LDA learns to ignore lighting from the labels alone, without being told what lighting is.

That is also why a kernel cannot do the same job. A Gaussian kernel only knows distances in pixel space, and in pixel space two differently lit images of one person are far apart. No choice of σ changes that. Something has to tell the method which directions to ignore: here the labels do it. The next section shows a second way, which needs no labels and works surprisingly well on this dataset.

## Does the classifier matter?

Every number so far, in Part 3 and above, ends the same way: project the test face, then give it the label of the nearest training image in Euclidean distance (1-NN). That last step was never questioned. The comparison below keeps everything else (crops, splits, feature extractors, validation protocol) and swaps only the classifier, with each classifier's own settings also chosen on the validation split:

* **1-NN, whitened + cosine:** divide every coordinate by its standard deviation on the training set, then take the nearest training image by cosine similarity.
* **Nearest class mean:** the nearest per-person mean, Euclidean.
* **Linear SVM:** one-vs-rest, with its regularisation $C$ chosen on validation. Why it wins is the subject of [the next section](#why-does-the-linear-svm-win).
* **SRC** (sparse representation classification; Wright et al., 2009): write the test face $b$ as a sparse combination of all training faces $A$, $\min_x \tfrac12\lVert b-Ax\rVert^2+\alpha\lVert x\rVert_1$, and pick the person whose own coefficients reconstruct it with the smallest residual.

The three most instructive classifiers per feature method; bold is the best in each column (all five classifiers are in the figure, and in [Section 4.7 of the report](../REPORT.md#47-does-the-classifier-matter)):

| Features | Classifier | Yale Faces (5 train / subject) | Ext. Yale B (5) | (10) | (20) | (30) |
|---|---|---|---|---|---|---|
| PCA | 1-NN | 74.4 ± 5.3% | 37.4 ± 1.8% | 51.9 ± 1.7% | 65.8 ± 1.4% | 72.6 ± 1.5% |
| | whitened + cosine | 81.2 ± 6.5% | 82.0 ± 1.8% | 90.8 ± 0.8% | 95.2 ± 0.8% | 96.5 ± 0.7% |
| | linear SVM | 95.3 ± 2.5% | **82.9 ± 2.1%** | 92.0 ± 1.3% | 96.6 ± 0.6% | 98.1 ± 0.6% |
| KPCA | 1-NN | 74.0 ± 6.1% | 37.1 ± 1.9% | 51.6 ± 1.7% | 65.7 ± 1.5% | 71.9 ± 1.7% |
| | whitened + cosine | 79.2 ± 5.2% | 77.7 ± 2.1% | 88.4 ± 1.1% | 93.7 ± 1.0% | 95.7 ± 0.8% |
| | linear SVM | 93.8 ± 3.3% | 80.5 ± 2.2% | 91.1 ± 0.9% | 96.2 ± 0.9% | 97.4 ± 0.5% |
| PCA + LDA | 1-NN | 91.0 ± 4.6% | 74.8 ± 2.4% | 87.5 ± 1.3% | 94.1 ± 1.4% | 96.9 ± 0.9% |
| | whitened + cosine | 94.6 ± 4.0% | 82.5 ± 1.6% | 92.0 ± 1.1% | 96.2 ± 1.5% | 98.2 ± 0.5% |
| | linear SVM | **96.1 ± 2.7%** | 82.2 ± 2.1% | **92.4 ± 0.8%** | **97.0 ± 0.4%** | **98.3 ± 0.4%** |
| KPCA + LDA | 1-NN | 87.9 ± 4.6% | 71.9 ± 3.2% | 86.4 ± 1.2% | 94.1 ± 1.0% | 96.9 ± 0.8% |
| | whitened + cosine | 93.3 ± 4.4% | 79.9 ± 1.9% | 90.8 ± 1.0% | 96.2 ± 0.8% | 97.8 ± 0.6% |
| | linear SVM | 94.0 ± 3.1% | 79.9 ± 2.2% | 91.5 ± 0.9% | 96.4 ± 0.6% | 97.6 ± 0.6% |

![Same features and splits, different final classifier](../figures/face_classifier_comparison.png)

**Most of the Eigenface failure was the distance, not the projection.** On Extended Yale B, whitening lifts PCA from 37–73% to 82–97%, by 24 to 45 points and in every one of the 40 splits, without labels and without training anything. The reason is a line of linear algebra. In PCA coordinates the squared Euclidean distance is a sum over components, and component $j$ contributes on average in proportion to its variance $\lambda_j$. The first three components, the lighting, hold 72% of the pixel variance (with 20 training images per person), so the nearest training image is simply the one lit most similarly. Whitening divides coordinate $j$ by $\sqrt{\lambda_j}$ and gives every component the same weight; because PCA coordinates are uncorrelated on the training set, Euclidean distance after whitening is exactly the Mahalanobis distance of the training data. Part 3 removed the top three components and gained 17–31 points; whitening is the gentler version of the same idea, and gains more.

**LDA's big advantage is mostly a 1-NN effect.** Gain of PCA + LDA over PCA with the same classifier, in points:

| Classifier | Yale Faces (5 train / subject) | Ext. Yale B (5) | (10) | (20) | (30) |
|---|---|---|---|---|---|
| 1-NN | +16.6 | +37.4 | +35.7 | +28.3 | +24.4 |
| whitened + cosine | +13.3 | +0.5 | +1.2 | +1.0 | +1.7 |
| linear SVM | +0.8 | −0.6 | +0.4 | +0.3 | +0.2 |

On Extended Yale B the nuisance is lighting, and it sits in a few high-variance directions, so whitening, which uses no labels, already removes nearly all of LDA's advantage. On Yale Faces the nuisance (expression, glasses and three lighting directions, with only 5 images per person) is spread over many components, so labels are needed. But they can enter through the classifier instead of the projection: a linear SVM learns its own discriminative directions from the labels, and with it PCA alone comes within a point of PCA + LDA. Fisherfaces remain the clearest picture of the class structure (the 2-D plot above) and the most compact representation (27 numbers per face on Extended Yale B); they are just not the only route to the accuracy.

**The kernel still does not help.** With every classifier except nearest class mean, KPCA is 0.1 to 4.4 points below PCA, and KPCA + LDA 0 to 3.1 points below PCA + LDA. A better classifier does not uncover a nonlinear advantage.

**The best pipeline** is PCA + LDA followed by a linear SVM: 96.1% on Yale Faces and 82–98% on Extended Yale B, against 91.0% and 75–97% for Fisherfaces with 1-NN. It beats Fisherfaces + 1-NN in 17 of 20 Yale splits (2 ties) and in all 40 Extended Yale B splits. The other two classifiers are less useful. SRC catches up with whitening from 20 training images per person on, but falls behind with 5 (72.4% vs 82.0% on PCA): a face under a new light can only be assembled from enough images of the same person under other lights. Nearest class mean does as well as 1-NN after LDA but fails on PCA features (17–25% on Extended Yale B): each person's training images get their own random lights, so without whitening the distances between people's means are dominated by lighting. After whitening it becomes one of the best rules, as the next section shows.

**A pretrained network as a yardstick.** FaceNet (Schroff et al., 2015), an Inception-ResNet trained on VGGFace2, about 3.3 million web photos of 9,000 people (Cao et al., 2018), turns the same crops into fixed 512-dimensional embeddings, with no fine-tuning. It recognises every Yale test face (100% in all 20 splits) but reaches only 80–88% on Extended Yale B. From 10 training images per person on, every linear pipeline above that whitens or uses an SVM beats it (at 20 images with the SVM: 86.1% against 96–97%). Its curve is nearly flat, because the embedding is fixed and more training images barely help, and extreme side lighting is probably rare among web photos. The comparison is not entirely fair to it: grey images, a simple detector crop instead of landmark alignment, no fine-tuning.

## Why does the linear SVM win?

The textbook explanation of an SVM is its margin: of all the hyperplanes that separate one person from everyone else, it picks the one farthest from the training faces. On these faces that is not what happens. Look at the settings validation chose for the SVM on PCA features: whitened features in 58 of the 60 splits, and in 44 of them $C=10^{-4}$, the smallest cost in the grid. With such a small $C$ the margin plays no role, and the SVM turns into something much simpler.

**A tiny $C$ turns the SVM into a class-mean template.** scikit-learn's `LinearSVC` (built on LIBLINEAR) treats the intercept $b$ as one more weight, on a constant feature, so it is regularised too. For person $c$ the one-vs-rest SVM solves

$$\min_{w,b}\ \tfrac12\bigl(\lVert w\rVert^2+b^2\bigr)+C\sum_i\max\bigl(0,\ 1-y_i(w^Tx_i+b)\bigr),\qquad y_i=+1\text{ for person }c,\ -1\text{ otherwise},$$

and its dual gives $w=\sum_i\alpha_iy_ix_i$ and $b=\sum_i\alpha_iy_i$ with $0\le\alpha_i\le C$, where $\alpha_i=C$ for every training image inside the margin. When $C$ is tiny, $w$ and $b$ are tiny, so *every* training image is inside the margin and every $\alpha_i=C$. Whitened features have mean zero, so the images of everyone else sum to $-n_c\bar x_c$, where $\bar x_c$ is the mean of person $c$'s $n_c$ whitened training faces:

$$w_c=C\Bigl(\sum_{i\in c}x_i-\sum_{i\notin c}x_i\Bigr)=2Cn_c\,\bar x_c,\qquad b_c=C\,(2n_c-N).$$

With equally many training images per person, the factor $2Cn_c$ and the intercept are the same for everyone, and the SVM's decision becomes

$$\hat c(x)=\arg\max_c\ \bar x_c^{\,T}x:$$

correlate the whitened test face with each person's average whitened face. No margin, no support vectors, no optimisation. `LinearSVC`'s default squared hinge loss has the same limit, and [Hastie et al. (2004)](https://jmlr.org/papers/v5/hastie04a.html), Section 3.1, show the same start of the SVM's regularisation path for two balanced classes.

The data agree exactly. PCA features, whitened, $k$ fixed at the value validation chose most often (30 for Yale Faces, 200 for Extended Yale B with 20 training images per person), same splits as before:

| SVM cost $C$ | Yale Faces: accuracy | same prediction as the template | Ext. Yale B (20): accuracy | same prediction as the template |
|---|---|---|---|---|
| $10^{-6}$ to $10^{-3}$ | 95.2% | 100% | 96.6% | 100% |
| $10^{-2}$ | 95.2% | 100% | 96.6% | 99.5% |
| $10^{-1}$ | 94.8% | 96.8% | 96.0% | 97.3% |
| $1$ | 91.9% | 93.7% | 94.1% | 94.8% |
| class-mean template | 95.2% | – | 96.6% | – |

Up to $C=10^{-3}$ every training image lies inside the margin, every weight vector $w_c$ points along $\bar x_c$ (cosine 1.000 to three decimals), and the SVM predicts the template's answer for every test face. Only from about $C=0.1$ on do training images leave the margin, so that the boundary is set by the rest, the support vectors (at $C=1$, about a third of the training images). Only then does the margin shape the boundary, and accuracy goes *down*. With 5 to 30 images per person, the few most extreme images, such as the ones under the harshest light, are a poor basis for the boundary. Hastie et al. report the same in a simulation with more dimensions than training points: "the most regularized models do the best here, not the maximal margin classifier." Over the full protocol, with every hyper-parameter chosen on validation, the template matches the tuned SVM: on average 0.0 to 0.6 points better on PCA features and within 0.1 points on KPCA features.

**Why the template works: whitening and averaging.** It combines two ingredients, and each fixes one failure seen above (PCA features, full protocol):

| | Yale Faces (5 train / subject) | Ext. Yale B (5) | (10) | (20) | (30) |
|---|---|---|---|---|---|
| 1-NN (nearest single image) | 74.4% | 37.4% | 51.9% | 65.8% | 72.6% |
| class-mean template, not whitened | 68.4% | 12.1% | 14.3% | 15.9% | 15.3% |
| 1-NN, whitened | 75.9% | 74.4% | 84.5% | 91.0% | 93.5% |
| **class-mean template, whitened** | **95.9%** | **83.0%** | **92.0%** | **96.8%** | **98.1%** |
| linear SVM, $C$ chosen on validation | 95.3% | 82.9% | 92.0% | 96.6% | 98.1% |

* **Whitening** is what matters on Extended Yale B. Without it, people's average faces differ mainly in lighting, because each person's training images were drawn under different lights, and the template collapses to 12–16%.
* **Averaging** is what matters on Yale Faces. Whitening alone leaves 1-NN at 75.9%; matching against each person's average of 5 images (different expressions, glasses, lights) gives 95.9%. On Extended Yale B averaging adds another 5–9 points on top of whitening.

**In linear-algebra terms, the template weights every component by its Fisher ratio.** In whitened coordinates each component has variance 1, and the share of component $j$ in the template's scores (how much it moves them, summed over people) is

$$\text{share}_j=\frac{\sum_c\bar x_{cj}^2}{\sum_{c,l}\bar x_{cl}^2}=\frac{r_j}{\sum_l r_l},\qquad r_j=\frac{\text{between-person variance of component }j}{\text{total variance of component }j}.$$

That is a per-component version of the ratio LDA maximises (between over total variance ranks directions the same way as between over within), and averaging is what computes it. In a component that varies only within each person, every person's average is close to zero and the component drops out; in a component that tells people apart, the averages differ and the component counts. The top row of the figure shows where each rule puts its weight:

![Where each rule looks, and the SVM against C](../figures/face_why_svm.png)

* On Extended Yale B, Euclidean 1-NN puts 72% of its decision on components 1–3, the lighting. Their ratios are $r_1, r_2, r_3=0.05, 0.12, 0.16$ (component 1 varies 95% within each person), so the SVM gives them 1.3%. Beyond that, it moves weight from the noisy tail (components 51–200 carry 75% of the whitened rule's decision but 41% of the SVM's) to the identity components in between. Its curve is close to LDA's.
* On Yale Faces the leading components carry identity ($r=0.53, 0.70, 0.41$), and the SVM keeps more weight on its first 10 components than whitening does (50% vs 33%).

So the SVM, LDA and the template do the same job in different ways: weight each direction by how well it separates people. LDA rotates to the best directions by solving $S_Bw=\lambda S_Ww$. The template keeps the PCA directions and weights each by its own ratio, which needs nothing but class means.

**The practical lesson.** On these features you do not need an SVM to get SVM accuracy: whiten, average each person's training faces, and pick the person whose average correlates best with the test face. That is one matrix product, with no hyper-parameter besides $k$. The nearest whitened class mean, which compares distances instead of correlations, is within a point of both the template and the SVM. That SVMs beat Eigenfaces with nearest neighbour is an old observation ([Phillips, 1998](https://papers.nips.cc/paper/1609-support-vector-machines-applied-to-face-recognition), on FERET: 77–78% against 54% identification, with an SVM trained on differences between pairs of faces); on these data the reason turns out to be simple.

## Limits

* At most $C-1$ discriminant directions, and LDA needs several images per person to estimate $S_W$.
* Its large win over Eigenfaces is partly a win over Euclidean 1-NN: with whitening or a linear SVM, PCA comes within 2 points of it on Extended Yale B, and with an SVM within 1 point on Yale Faces.
* Linear in the PCA features: large pose changes remain hard.
* It separates the people it was trained on; new people need retraining (or a learned metric, which is where deep face embeddings took over, although, as above, an embedding trained on web photos does not automatically handle lab lighting).

## Series summary

| | PCA | KPCA | LDA |
|---|---|---|---|
| Matrix | covariance / Gram | centred kernel matrix | $S_W^{-1}S_B$ |
| Labels | no | no | yes |
| Strength | fast, linear structure | nonlinear low-dimensional structure | removes within-class nuisance variation |
| On faces under changing light | keeps lighting | = PCA at useful σ | keeps identity |
| Ext. Yale B, 1-NN (5 → 30 train / person) | 37.4 → 72.6% | 37.1 → 71.9% | 74.8 → 96.9% |
| … with a linear SVM instead | 82.9 → 98.1% | 80.5 → 97.4% | 82.2 → 98.3% |

Linear algebra does all of the work: every method in this series is an eigenproblem, and the difference between them is only which matrix gets diagonalised. The last comparison adds one more piece of linear algebra that matters just as much: the metric in which the resulting coordinates are compared.
