"""Does the final classifier matter? Compare classifiers on top of the face features of Part 2.

Everything except the last step is taken from 02_face_recognition.ipynb, by executing its own
code cells: the same face crops, the same seeded splits, the same five feature extractors
(PCA, PCA w/o top 3, KPCA, PCA+LDA, KPCA+LDA) and the same rule that every hyper-parameter is
chosen on the validation split. Only the classifier that the notebook fixes as 1-NN changes:

  nn        1-NN, Euclidean distance (the notebook's classifier; reproduces REPORT.md)
  wcos      1-NN after whitening (every feature scaled to unit variance), cosine similarity
  ncm       nearest class mean, Euclidean
  svm       linear SVM (one-vs-rest), C and feature scaling chosen on validation
  src       sparse representation classification (Wright et al., 2009), alpha chosen on validation

For each (feature method, classifier) pair the feature hyper-parameters (k, p, sigma multiplier)
and the classifier's own hyper-parameters are chosen jointly on validation.

Usage (from the repository root):
  python experiments/compare_classifiers.py --pilot          # timing on one split
  python experiments/compare_classifiers.py                  # full protocol -> experiments/results/
"""
import argparse
import json
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from joblib import Parallel, delayed
from scipy.spatial.distance import cdist
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"

CLASSIFIERS = ["nn", "wcos", "ncm", "svm", "src"]
# C ranges per scaling: with whitened features large C is both slow (LinearSVC barely converges)
# and worse on validation, with globally scaled features small C underfits (pilot on Ext. Yale B).
SVM_GRID = ([{"scale": "global", "C": c} for c in (1e-1, 1, 10, 100)]
            + [{"scale": "whiten", "C": c} for c in (1e-4, 1e-3, 1e-2, 1e-1)])
SRC_GRID = [{"alpha": a} for a in (1e-3, 1e-2, 5e-2)]

# (dataset, training images per subject, validation images per subject, seeds) as in REPORT.md 4.4
SETTINGS = [("yale", 5, 3, range(20))] + [("yaleB", n, 10, range(10)) for n in (5, 10, 20, 30)]


# ---------------------------------------------------------------------------------------------
# Notebook code: data loading, splits and feature extractors
# ---------------------------------------------------------------------------------------------
def load_notebook():
    """Execute the notebook cells that define the data, splits and methods; return their namespace."""
    os.chdir(ROOT)
    nb = json.load(open(ROOT / "02_face_recognition.ipynb"))
    ns = {}
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code" and any(k in src for k in ("FACE_SIZE =", "def crop_face", "def pca_fit")):
            exec(src, ns)
    return ns


# ---------------------------------------------------------------------------------------------
# Classifiers: each takes training features/labels and a list of arrays, returns predictions
# ---------------------------------------------------------------------------------------------
def _whiten(Ztr, others):
    mu, sd = Ztr.mean(axis=0), Ztr.std(axis=0)
    sd[sd < 1e-12 * sd.max()] = 1.0
    return (Ztr - mu) / sd, [(Z - mu) / sd for Z in others]


def _global_scale(Ztr, others):
    mu = Ztr.mean(axis=0)
    g = np.sqrt(((Ztr - mu) ** 2).sum(axis=1).mean())        # mean training vector has unit norm
    return (Ztr - mu) / g, [(Z - mu) / g for Z in others]


def _unit_rows(Z):
    n = np.linalg.norm(Z, axis=1, keepdims=True)
    return Z / np.where(n > 0, n, 1.0)


# Each classifier: (training features, labels, features to classify, list of its hyper-parameter
# settings) -> one prediction vector per setting.
def predict_nn(Ztr, ytr, Z, grid):
    return [ytr[np.argmin(cdist(Z, Ztr), axis=1)] for _ in grid]


def predict_wcos(Ztr, ytr, Z, grid):
    A, (B,) = _whiten(Ztr, [Z])
    return [ytr[np.argmax(_unit_rows(B) @ _unit_rows(A).T, axis=1)] for _ in grid]


def predict_ncm(Ztr, ytr, Z, grid):
    classes = np.unique(ytr)
    M = np.stack([Ztr[ytr == c].mean(axis=0) for c in classes])
    return [classes[np.argmin(cdist(Z, M), axis=1)] for _ in grid]


def predict_svm(Ztr, ytr, Z, grid):
    out = []
    for hp in grid:
        A, (B,) = (_whiten if hp["scale"] == "whiten" else _global_scale)(Ztr, [Z])
        out.append(LinearSVC(C=hp["C"], dual="auto", max_iter=20000).fit(A, ytr).predict(B))
    return out


def sparse_codes(A, B, alphas, max_iter=150, tol=1e-5):
    """FISTA for  min_x 0.5 ||b - x A||^2 + alpha ||x||_1  for every row b of B at once (rows of A
    are the atoms). Alphas are solved from large to small, each warm-started from the previous one.
    With 500 iterations the objective is within ~1e-4 of exact LARS solutions; 150 iterations
    change validation accuracy by 0-3 points (either way) at a third of the cost."""
    n, d = A.shape
    G = A @ A.T if d >= n / 2 else None              # else multiply through A: cheaper when d << n
    L = np.linalg.norm(A, 2) ** 2                    # Lipschitz constant of the gradient
    AB = B @ A.T
    x, codes = np.zeros((len(B), n)), {}
    for a in sorted(alphas, reverse=True):
        z, t = x.copy(), 1.0
        for it in range(max_iter):
            grad = (z @ G if G is not None else (z @ A) @ A.T) - AB
            x_new = z - grad / L
            x_new = np.sign(x_new) * np.maximum(np.abs(x_new) - a / L, 0.0)
            t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
            z = x_new + ((t - 1) / t_new) * (x_new - x)
            done = it % 10 == 9 and np.linalg.norm(x_new - x) <= tol * max(np.linalg.norm(x_new), 1e-12)
            x, t = x_new, t_new
            if done:
                break
        codes[a] = x
    return codes


def predict_src(Ztr, ytr, Z, grid):
    """Sparse representation classification (Wright et al., 2009): code each sample as a sparse
    combination of all training samples (unit-norm), then pick the class whose own coefficients
    reconstruct it with the smallest residual."""
    classes = np.unique(ytr)
    A, B = _unit_rows(Ztr), _unit_rows(Z)
    codes = sparse_codes(A, B, [hp["alpha"] for hp in grid])
    out = []
    for hp in grid:
        x = codes[hp["alpha"]]
        R = np.stack([np.linalg.norm(B - x[:, ytr == c] @ A[ytr == c], axis=1) for c in classes], axis=1)
        out.append(classes[np.argmin(R, axis=1)])
    return out


PREDICT = {"nn": predict_nn, "wcos": predict_wcos, "ncm": predict_ncm, "svm": predict_svm, "src": predict_src}
GRIDS = {"nn": [{}], "wcos": [{}], "ncm": [{}], "svm": SVM_GRID, "src": SRC_GRID}


# ---------------------------------------------------------------------------------------------
# One split: every feature method x every classifier, hyper-parameters chosen on validation
# ---------------------------------------------------------------------------------------------
def run_split(dataset, n_train, n_val, seed, classifiers=CLASSIFIERS, methods=None, embeddings=None):
    """embeddings: path of an .npz from facenet_embeddings.py; then the only 'feature method' is
    the pretrained network's embedding, with the same splits and classifiers."""
    ns = load_notebook()
    X, y = (ns["X_yale"], ns["y_yale"]) if dataset == "yale" else (ns["X_yb"], ns["y_yb"])
    tr, va, te = ns["split"](y, n_train, n_val, seed)
    if embeddings:
        npz = np.load(embeddings)
        E = npz["E_yale" if dataset == "yale" else "E_yb"]
        assert (npz["y_yale" if dataset == "yale" else "y_yb"] == y).all(), "embeddings out of order"
        methods = ["FaceNet"]
        candidates = lambda method: [({}, E[tr], [E[va], E[te]])]
    else:
        Xtr, Xva, Xte = (X[i].astype(float) for i in (tr, va, te))
        candidates = lambda method: ns["candidate_features"](method, Xtr, y[tr], [Xva, Xte])
    rows, timing = [], {c: 0.0 for c in classifiers}
    for method in methods or ns["METHODS"]:
        best = {c: None for c in classifiers}
        for f_hp, Ztr, (Zva, Zte) in candidates(method):
            for c in classifiers:
                t0 = time.perf_counter()
                for c_hp, p_va in zip(GRIDS[c], PREDICT[c](Ztr, y[tr], Zva, GRIDS[c])):
                    val = np.mean(p_va == y[va]) * 100
                    if best[c] is None or val > best[c][0]:   # ties keep the earlier (simpler) setting
                        best[c] = (val, f_hp, c_hp, Ztr, Zte)
                timing[c] += time.perf_counter() - t0
        for c in classifiers:                                  # test set: only the chosen setting
            val, f_hp, c_hp, Ztr, Zte = best[c]
            t0 = time.perf_counter()
            test = np.mean(PREDICT[c](Ztr, y[tr], Zte, [c_hp])[0] == y[te]) * 100
            timing[c] += time.perf_counter() - t0
            rows.append({"dataset": dataset, "n_train": n_train, "seed": seed, "method": method,
                         "classifier": c, "val": val, "test": test, "hp": {**f_hp, **c_hp}, "n_test": len(te)})
    return rows, timing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="time every classifier on one split")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--facenet", action="store_true",
                    help="classify pretrained FaceNet embeddings (run facenet_embeddings.py first)")
    args = ap.parse_args()
    emb = str(RESULTS / "facenet_embeddings.npz") if args.facenet else None

    if args.pilot:
        for dataset, n, nv in [("yale", 5, 3), ("yaleB", 30, 10)]:
            t0 = time.perf_counter()
            rows, timing = run_split(dataset, n, nv, 0)
            print(f"\n{dataset}, {n} train, seed 0: {time.perf_counter() - t0:.0f}s total; "
                  + ", ".join(f"{c} {t:.0f}s" for c, t in timing.items()))
            for r in rows:
                print(f"  {r['method']:14s} {r['classifier']:5s} val {r['val']:5.1f}  test {r['test']:5.1f}  {r['hp']}")
        return

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / ("facenet_classifiers.jsonl" if emb else "classifier_comparison.jsonl")
    tasks = [(d, n, nv, s) for d, n, nv, seeds in SETTINGS for s in seeds]
    t0 = time.perf_counter()
    with open(out, "w") as f:
        for i, (rows, _) in enumerate(Parallel(n_jobs=args.jobs, return_as="generator")(
                delayed(run_split)(*t, embeddings=emb) for t in tasks), start=1):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{i}/{len(tasks)} splits done ({time.perf_counter() - t0:.0f}s)", flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
