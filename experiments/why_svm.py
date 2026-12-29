"""Why does the linear SVM win on PCA and KPCA features? (REPORT.md 4.7, blog Part 4)

Validation picks whitened features and the smallest C of the grid (1e-4) in most splits. For a
small enough C every training image violates the margin, every dual coefficient sits at its
bound, and the one-vs-rest weight vector of person c becomes  w_c ∝ sum_i y_i x_i = 2 n_c mu_c
(whitened features are centred, classes are balanced): the SVM turns into "correlate the whitened
test face with each person's mean whitened face" (Hastie et al., 2004, Section 3.1). This script
tests that explanation in three ways.

  --ladder   Same protocol as compare_classifiers.py (crops, splits, validation), PCA and KPCA
             features, four extra classifiers that separate the two ingredients, whitening and
             averaging over a person's images:
               wnn    1-NN after whitening, Euclidean
               wncm   nearest class mean after whitening, Euclidean
               wmean  class-mean template after whitening: argmax_c <mu_c, x>  (the SVM's C -> 0 limit)
               gmean  the same template without whitening (globally scaled features)
             -> experiments/results/why_svm_ladder.jsonl
  --c-path   PCA, fixed k, whitened: linear SVM for C = 1e-6 ... 1. Test accuracy, agreement of
             its predictions with the template's, cosine between w_c and the template mu_c.
             -> experiments/results/why_svm_c_path.jsonl
  --weights  How much each PCA component contributes to each rule's decision (exact variance
             shares on the training set): Euclidean 1-NN, whitened 1-NN, SVM (C = 1e-4), LDA.
             -> experiments/results/why_svm_weights.npz
  --summary  Tables -> stdout (saved as experiments/results/why_svm.md); --figure also writes
             figures/face_why_svm.png

Usage (from the repository root):
  python experiments/why_svm.py --ladder --c-path --weights
  python experiments/why_svm.py --summary --figure > experiments/results/why_svm.md
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.spatial.distance import cdist
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_classifiers as cc  # noqa: E402

RESULTS = cc.RESULTS
ROOT = cc.ROOT
LADDER = ["wnn", "wncm", "wmean", "gmean"]
C_PATH = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
# Fixed k for --c-path and --weights: the value validation chose most often for the SVM
# (Yale Faces: 30, Extended Yale B with 20 training images per subject: 200).
FIXED = [("yale", 5, 3, range(20), 30), ("yaleB", 20, 10, range(10), 200)]


# ---------------------------------------------------------------------------------------------
# Extra classifiers (same signature as in compare_classifiers.py)
# ---------------------------------------------------------------------------------------------
def class_means(Ztr, ytr):
    classes = np.unique(ytr)
    return classes, np.stack([Ztr[ytr == c].mean(axis=0) for c in classes])


def predict_wnn(Ztr, ytr, Z, grid):
    A, (B,) = cc._whiten(Ztr, [Z])
    return [ytr[np.argmin(cdist(B, A), axis=1)] for _ in grid]


def predict_wncm(Ztr, ytr, Z, grid):
    A, (B,) = cc._whiten(Ztr, [Z])
    classes, M = class_means(A, ytr)
    return [classes[np.argmin(cdist(B, M), axis=1)] for _ in grid]


def predict_wmean(Ztr, ytr, Z, grid):
    A, (B,) = cc._whiten(Ztr, [Z])
    classes, M = class_means(A, ytr)
    return [classes[np.argmax(B @ M.T, axis=1)] for _ in grid]


def predict_gmean(Ztr, ytr, Z, grid):
    A, (B,) = cc._global_scale(Ztr, [Z])
    classes, M = class_means(A, ytr)
    return [classes[np.argmax(B @ M.T, axis=1)] for _ in grid]


def register():
    """Make the extra classifiers known to compare_classifiers.run_split (also in worker processes)."""
    cc.PREDICT.update(wnn=predict_wnn, wncm=predict_wncm, wmean=predict_wmean, gmean=predict_gmean)
    cc.GRIDS.update({c: [{}] for c in LADDER})


def ladder_split(dataset, n_train, n_val, seed):
    register()
    return cc.run_split(dataset, n_train, n_val, seed, classifiers=LADDER, methods=["PCA", "KPCA"])[0]


# ---------------------------------------------------------------------------------------------
# Fixed-k analyses
# ---------------------------------------------------------------------------------------------
def pca_split(dataset, n_train, n_val, seed, k):
    ns = cc.load_notebook()
    X, y = (ns["X_yale"], ns["y_yale"]) if dataset == "yale" else (ns["X_yb"], ns["y_yb"])
    tr, va, te = ns["split"](y, n_train, n_val, seed)
    Xtr, Xte = X[tr].astype(float), X[te].astype(float)
    mu, W, _ = ns["pca_fit"](Xtr)
    return ns, (Xtr - mu) @ W[:, :k], y[tr], (Xte - mu) @ W[:, :k], y[te]


def c_path_split(dataset, n_train, n_val, seed, k):
    _, Ztr, ytr, Zte, yte = pca_split(dataset, n_train, n_val, seed, k)
    A, (B,) = cc._whiten(Ztr, [Zte])
    classes, M = class_means(A, ytr)
    p_tmpl = classes[np.argmax(B @ M.T, axis=1)]
    p_wcos = cc.predict_wcos(Ztr, ytr, Zte, [{}])[0]
    out = {"dataset": dataset, "n_train": n_train, "seed": seed, "k": k,
           "template": np.mean(p_tmpl == yte) * 100, "wcos": np.mean(p_wcos == yte) * 100, "svm": []}
    for C in C_PATH:
        t0 = time.perf_counter()
        svm = LinearSVC(C=C, dual="auto", max_iter=20000).fit(A, ytr)
        p = svm.predict(B)
        w = svm.coef_
        cos = np.mean(np.sum(w * M, axis=1) / (np.linalg.norm(w, axis=1) * np.linalg.norm(M, axis=1)))
        margins = (np.where(ytr[:, None] == classes[None, :], 1, -1) * svm.decision_function(A))
        out["svm"].append({"C": C, "acc": np.mean(p == yte) * 100, "agree": np.mean(p == p_tmpl) * 100,
                           "cos": float(cos), "inside_margin": float(np.mean(margins < 1) * 100),
                           "seconds": time.perf_counter() - t0})
    return out


def shares(v):
    return v / v.sum()


def weights_split(dataset, n_train, n_val, seed, k):
    """Share of each PCA component in each rule's decision, exact on the training set:
       Euclidean 1-NN  E||z - z'||^2 = 2 sum_j lambda_j               -> lambda_j
       whitened 1-NN   every component has variance 1                -> 1
       SVM / template  Var(<w_c, x>) = sum_j w_cj^2 (whitened x)     -> sum_c w_cj^2
       LDA (1-NN)      E||V^T(z - z')||^2 = 2 sum_j lambda_j |V_j|^2 -> lambda_j |V_j|^2
       ratio           between-person / total variance of component j (sum_c mu_cj^2 is
                       proportional to it for balanced classes)"""
    ns, Ztr, ytr, _, _ = pca_split(dataset, n_train, n_val, seed, k)
    lam = Ztr.var(axis=0)
    A, _ = cc._whiten(Ztr, [])
    classes, M = class_means(A, ytr)
    w = LinearSVC(C=1e-4, dual="auto", max_iter=20000).fit(A, ytr).coef_
    V = ns["lda_fit"](Ztr, ytr)
    _, Mraw = class_means(Ztr, ytr)
    between = ((Mraw - Ztr.mean(axis=0)) ** 2).mean(axis=0)          # balanced classes
    return {"euclid": shares(lam), "whiten": shares(np.ones(k)), "template": shares((M ** 2).sum(axis=0)),
            "svm": shares((w ** 2).sum(axis=0)), "lda": shares(lam * (V ** 2).sum(axis=1)),
            "ratio": between / lam}


# ---------------------------------------------------------------------------------------------
# Summary and figure
# ---------------------------------------------------------------------------------------------
COLUMNS = [("yale", 5)] + [("yaleB", n) for n in (5, 10, 20, 30)]
NAMES = {"nn": "1-NN, Euclidean", "wnn": "1-NN, whitened (Euclidean)", "wcos": "1-NN, whitened + cosine",
         "ncm": "Nearest class mean", "gmean": "Class-mean template, not whitened",
         "wncm": "Nearest class mean, whitened", "wmean": "Class-mean template, whitened (SVM as C → 0)",
         "svm": "Linear SVM (C chosen on validation)"}
ORDER = ["nn", "wnn", "wcos", "ncm", "gmean", "wncm", "wmean", "svm"]


def load_rows():
    rows = [json.loads(l) for l in open(RESULTS / "classifier_comparison.jsonl")]
    rows = [r for r in rows if r["method"] in ("PCA", "KPCA") and r["classifier"] in ("nn", "wcos", "ncm", "svm")]
    return rows + [json.loads(l) for l in open(RESULTS / "why_svm_ladder.jsonl")]


def acc(rows, method, clf, d, n):
    return {r["seed"]: r["test"] for r in rows
            if r["method"] == method and r["classifier"] == clf and r["dataset"] == d and r["n_train"] == n}


def summary(figure):
    rows = load_rows()
    head = "| Features | Classifier | Yale (5) | Ext. Yale B (5) | (10) | (20) | (30) |\n|---|---|---|---|---|---|---|"
    print("## Ladder: test accuracy (%), mean ± std over splits\n\nSame splits and validation protocol as "
          "classifier_comparison.jsonl (its 1-NN, whitened cosine, nearest class mean and SVM rows are "
          "copied from there).\n\n" + head)
    for m in ("PCA", "KPCA"):
        for c in ORDER:
            cells = []
            for d, n in COLUMNS:
                v = np.array(list(acc(rows, m, c, d, n).values()))
                cells.append(f"{v.mean():.1f} ± {v.std():.1f}")
            print(f"| {m} | {NAMES[c]} | " + " | ".join(cells) + " |")

    print("\n## Template vs SVM, paired on the same splits: mean difference in points (template − SVM), "
          "wins / ties / losses of the template\n\n" + head)
    for m in ("PCA", "KPCA"):
        for other in ("svm", "wcos", "wncm"):
            cells = []
            for d, n in COLUMNS:
                a, b = acc(rows, m, "wmean", d, n), acc(rows, m, other, d, n)
                diff = np.array([a[s] - b[s] for s in a])
                cells.append(f"{diff.mean():+.1f} ({(diff > 1e-9).sum()}/{(abs(diff) <= 1e-9).sum()}/{(diff < -1e-9).sum()})")
            print(f"| {m} | template − {NAMES[other]} | " + " | ".join(cells) + " |")

    cp = [json.loads(l) for l in open(RESULTS / "why_svm_c_path.jsonl")]
    print("\n## Linear SVM against C (PCA, whitened, fixed k; test accuracy, mean over splits)\n")
    print("| Setting | C | accuracy (%) | same prediction as template (%) | cos(w_c, mu_c) | training images inside the margin (%) | seconds per fit |")
    print("|---|---|---|---|---|---|---|")
    for d, n, _, _, k in FIXED:
        sel = [r for r in cp if r["dataset"] == d and r["n_train"] == n]
        name = f"{'Yale Faces' if d == 'yale' else 'Ext. Yale B'} ({n} train), k = {k}"
        for i, C in enumerate(C_PATH):
            s = [r["svm"][i] for r in sel]
            print(f"| {name} | {C:g} | {np.mean([x['acc'] for x in s]):.1f} | {np.mean([x['agree'] for x in s]):.1f} | "
                  f"{np.mean([x['cos'] for x in s]):.3f} | {np.mean([x['inside_margin'] for x in s]):.0f} | "
                  f"{np.mean([x['seconds'] for x in s]):.1f} |")
        print(f"| {name} | template | {np.mean([r['template'] for r in sel]):.1f} | 100 | 1 | – | – |")
        print(f"| {name} | 1-NN, whitened + cosine | {np.mean([r['wcos'] for r in sel]):.1f} | – | – | – | – |")

    W = np.load(RESULTS / "why_svm_weights.npz")
    print("\n## Share of the decision carried by the first PCA components (%, mean over splits)\n")
    print("| Setting | Rule | components 1–3 | 1–10 | 1–50 |\n|---|---|---|---|---|")
    for d, n, _, _, k in FIXED:
        name = f"{'Yale Faces' if d == 'yale' else 'Ext. Yale B'} ({n} train), k = {k}"
        for key, label in [("euclid", "1-NN, Euclidean"), ("whiten", "1-NN, whitened"),
                           ("svm", "Linear SVM, C = 1e-4"), ("template", "Class-mean template"), ("lda", "PCA + LDA")]:
            v = W[f"{d}_{key}"].mean(axis=0) * 100
            print(f"| {name} | {label} | {v[:3].sum():.1f} | {v[:10].sum():.1f} | {v[:50].sum():.1f} |")
        r = W[f"{d}_ratio"].mean(axis=0)
        print(f"| {name} | between-person / total variance of components 1, 2, 3 | "
              f"{r[0]:.2f}, {r[1]:.2f}, {r[2]:.2f} | median over all {k}: {np.median(r):.2f} | max: {r.max():.2f} |")

    if figure:
        make_figure(cp, W)


def make_figure(cp, W):
    import matplotlib.pyplot as plt

    INK, MUTED = "#222222", "#666666"
    # Same classifier colours as face_classifier_comparison.png; LDA orange checked for
    # colour-blind separation from the red and blue.
    STYLE = [("euclid", "1-NN, Euclidean", "#4d4d4d", 1.5), ("whiten", "1-NN, whitened", "#2166ac", 1.5),
             ("lda", "PCA + LDA", "#d06b0b", 1.5), ("svm", "Linear SVM (C = 1e-4)", "#b2182b", 2.4)]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9))
    for col, (d, n, _, _, k) in enumerate(FIXED):
        name = "Yale Faces" if d == "yale" else "Extended Yale B"
        ax = axes[0, col]
        x = np.arange(1, k + 1)
        for key, label, color, lw in STYLE:
            v = np.cumsum(W[f"{d}_{key}"].mean(axis=0)) * 100
            ax.plot(x, v, color=color, lw=lw, label=f"{label}: {v[2]:.0f}%")
        ax.axvline(3, color=MUTED, ls=":", lw=1)
        ax.text(3.15, 101, "components 1–3", color=MUTED, fontsize=8.5, va="bottom")
        ax.set_xscale("log")
        ax.set_xlim(1, k)
        ax.set_ylim(0, 108)
        ax.set_xlabel("PCA component (1 = largest variance)", color=INK)
        ax.set_ylabel("cumulative share of the decision (%)", color=INK)
        ax.set_title(f"{name} ({n} train / subject, k = {k}): where each rule looks", color=INK, fontsize=11)
        ax.legend(title="share of components 1–3", title_fontsize=8.5, frameon=False, fontsize=8.5,
                  loc="upper left", bbox_to_anchor=(0, 0.93))

        ax = axes[1, col]
        sel = [r for r in cp if r["dataset"] == d and r["n_train"] == n]
        accs = np.array([[x["acc"] for x in r["svm"]] for r in sel])
        tmpl, wcos = np.mean([r["template"] for r in sel]), np.mean([r["wcos"] for r in sel])
        ax.errorbar(C_PATH, accs.mean(axis=0), yerr=accs.std(axis=0), color="#b2182b", marker="o", ms=5,
                    lw=2.4, capsize=2, label="Linear SVM (mean ± std over splits)")
        ax.axhline(tmpl, color=INK, ls="--", lw=1.2, label=f"Class-mean template, whitened: {tmpl:.1f}%")
        ax.axhline(wcos, color="#2166ac", ls=":", lw=1.4, label=f"1-NN, whitened + cosine: {wcos:.1f}%")
        lo = min(wcos, accs.mean(axis=0).min()) - 4
        ax.set_ylim(lo, 100)
        ax.set_xscale("log")
        ax.set_xlabel("SVM cost C (whitened PCA features)", color=INK)
        ax.set_ylabel("test accuracy (%)", color=INK)
        ax.set_title(f"{name}: small C turns the SVM into the template", color=INK, fontsize=11)
        ax.legend(frameon=False, fontsize=8.5, loc="center" if d == "yale" else "lower right")
    for a in axes.ravel():
        a.grid(alpha=0.3)
        a.tick_params(colors=MUTED)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.tight_layout()
    out = ROOT / "figures" / "face_why_svm.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(f"(figure written to {out.relative_to(ROOT)})", file=sys.stderr)


# ---------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ladder", action="store_true")
    ap.add_argument("--c-path", action="store_true")
    ap.add_argument("--weights", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--figure", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if args.ladder:
        tasks = [(d, n, nv, s) for d, n, nv, seeds in cc.SETTINGS for s in seeds]
        with open(RESULTS / "why_svm_ladder.jsonl", "w") as f:
            for i, rows in enumerate(Parallel(n_jobs=args.jobs, return_as="generator")(
                    delayed(ladder_split)(*t) for t in tasks), start=1):
                f.writelines(json.dumps(r) + "\n" for r in rows)
                f.flush()
                print(f"ladder: {i}/{len(tasks)} splits ({time.perf_counter() - t0:.0f}s)", flush=True)

    fixed = [(d, n, nv, s, k) for d, n, nv, seeds, k in FIXED for s in seeds]
    if args.c_path:
        with open(RESULTS / "why_svm_c_path.jsonl", "w") as f:
            for i, r in enumerate(Parallel(n_jobs=args.jobs, return_as="generator")(
                    delayed(c_path_split)(*t) for t in fixed), start=1):
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(f"c-path: {i}/{len(fixed)} splits ({time.perf_counter() - t0:.0f}s)", flush=True)

    if args.weights:
        res = Parallel(n_jobs=args.jobs)(delayed(weights_split)(*t) for t in fixed)
        out = {}
        for (d, *_), r in zip(fixed, res):
            for key, v in r.items():
                out.setdefault(f"{d}_{key}", []).append(v)
        np.savez(RESULTS / "why_svm_weights.npz", **{k: np.array(v) for k, v in out.items()})
        print(f"weights: done ({time.perf_counter() - t0:.0f}s)", flush=True)

    if args.summary:
        summary(args.figure)


if __name__ == "__main__":
    main()
