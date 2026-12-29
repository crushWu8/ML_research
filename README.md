# PCA, Kernel PCA and LDA — linear algebra for face recognition

Teaching material for a lesson on matrices / linear algebra in machine learning. It explains what PCA and Kernel PCA are, how they differ, where each helps, and then applies them — together with LDA (Fisherfaces) — to face recognition. Every method is implemented from scratch with NumPy (eigendecompositions, kernel centring, generalised eigenproblems).

## Files

| File | What it is |
|---|---|
| [01_pca_vs_kpca_synthetic.ipynb](01_pca_vs_kpca_synthetic.ipynb) | Part 1. PCA as an eigenvalue problem, the Gram-matrix and kernel tricks, PCA vs KPCA on linear / rings / moons / XOR data, 1-NN classification and K-Means clustering. Runs in under a minute, no datasets needed. |
| [02_face_recognition.ipynb](02_face_recognition.ipynb) | Part 2. A data check (background leakage), Eigenfaces, kernel Eigenfaces and Fisherfaces on Yale Faces and Extended Yale B, with every hyper-parameter chosen on a validation split. Runs in a few minutes. |
| [REPORT.md](REPORT.md) | Full write-up of both parts, including what changed from the earlier version and why. |
| [blog/](blog/) | The same story as a four-part blog series (PCA → KPCA → faces → LDA). |
| [experiments/](experiments/) | Does the final classifier matter? Part 2's features and splits with five classifiers (1-NN, whitened cosine 1-NN, nearest class mean, linear SVM, SRC) and a pretrained FaceNet (REPORT.md, Section 4.7); why the linear SVM wins (Section 4.8). Results and tables in `experiments/results/`. |
| [tools/detect_faces.py](tools/detect_faces.py) | Regenerates the face boxes in `Datasets/faceboxes_*.csv` (needs OpenCV; the notebooks do not). |
| [figures/](figures/) | Figures written by the notebooks and experiments and used by the report and blog. |

## Datasets

The notebooks read from `Datasets/` with relative paths; keep the layout:

```
Datasets/
├── yalefaces/                 # Yale Faces: 15 subjects x 11 images (GIF, 320x243)
├── yaleB_extended/            # Extended Yale B, full frames: 28 subjects x 9 poses x 64 lights (PGM, 192x168)
├── faceboxes_yalefaces.csv    # one face box per Yale image
├── faceboxes_yaleB.csv        # one face box per Extended Yale B subject (frontal pose)
└── att_faces/                 # AT&T / ORL faces — not used by the notebooks
```

Two things to know about this copy of Extended Yale B:

* It holds **full frames**, not the usual cropped faces. The background differs per subject and identifies the person almost perfectly on its own, so Part 2 crops every image to the face first (see the data check in the notebook).
* `yaleB16` numbers its poses P01–P09 instead of P00–P08; its P01 is the frontal pose. The loader handles this.

## Setup and run

Python ≥ 3.12.

```bash
python -m venv .venv
```

```bash
.venv/bin/pip install numpy scipy matplotlib pillow scikit-learn pandas altair ipykernel
```

Open the notebooks in Jupyter or VS Code and run all cells top to bottom, Part 1 first. To execute them headless:

```bash
.venv/bin/pip install nbconvert && .venv/bin/jupyter nbconvert --to notebook --execute --inplace 01_pca_vs_kpca_synthetic.ipynb 02_face_recognition.ipynb
```

To rerun the classifier comparison (optional; about 55 minutes with 4 processes, results go to `experiments/results/`):

```bash
.venv/bin/python experiments/compare_classifiers.py
```

```bash
.venv/bin/python experiments/summarize.py > experiments/results/summary.md && .venv/bin/python experiments/summarize.py --figure
```

Section 4.8, why the linear SVM wins (about 2.5 minutes; needs the comparison results above):

```bash
.venv/bin/python experiments/why_svm.py --ladder --c-path --weights && .venv/bin/python experiments/why_svm.py --summary --figure > experiments/results/why_svm.md
```

The FaceNet rows need PyTorch, which is not a project dependency; use a separate environment for the embedding step, then classify with the project environment:

```bash
python -m venv /tmp/facenet-venv && /tmp/facenet-venv/bin/pip install torch torchvision pillow numpy requests tqdm && /tmp/facenet-venv/bin/pip install --no-deps facenet-pytorch
```

```bash
/tmp/facenet-venv/bin/python experiments/facenet_embeddings.py && .venv/bin/python experiments/compare_classifiers.py --facenet
```

To regenerate the face boxes (optional):

```bash
.venv/bin/pip install "opencv-python-headless<4.11" && .venv/bin/python tools/detect_faces.py
```
