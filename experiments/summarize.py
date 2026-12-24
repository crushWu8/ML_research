"""Tables from experiments/results/*.jsonl: mean ± std test accuracy per (feature method, classifier),
and a paired comparison with the notebook's 1-NN on the same splits (wins / ties / losses, mean gain).

  python experiments/summarize.py > experiments/results/summary.md
  python experiments/summarize.py --figure      # -> figures/face_classifier_comparison.png
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
FIGURE = Path(__file__).resolve().parents[1] / "figures" / "face_classifier_comparison.png"
COLORS = {"nn": "#4d4d4d", "wcos": "#2166ac", "ncm": "#bababa", "svm": "#b2182b", "src": "#f4a582"}
NAMES = {"nn": "1-NN (Euclidean)", "wcos": "1-NN, whitened + cosine", "ncm": "Nearest class mean",
         "svm": "Linear SVM", "src": "SRC"}
COLS = [("yale", 5)] + [("yaleB", n) for n in (5, 10, 20, 30)]
COL_TITLE = {("yale", 5): "Yale (5)", **{("yaleB", n): f"Ext. Yale B ({n})" for n in (5, 10, 20, 30)}}


def load():
    acc = defaultdict(dict)            # (method, classifier, dataset, n) -> {seed: test accuracy}
    hps = defaultdict(list)
    for f in sorted(RESULTS.glob("*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            key = (r["method"], r["classifier"], r["dataset"], r["n_train"])
            acc[key][r["seed"]] = r["test"]
            hps[key].append(r["hp"])
    return acc, hps


def main():
    acc, hps = load()
    methods = list(dict.fromkeys(k[0] for k in acc))
    classifiers = [c for c in NAMES if any(k[1] == c for k in acc)]
    head = "| Features | Classifier | " + " | ".join(COL_TITLE[c] for c in COLS) + " |"
    sep = "|---|---|" + "---|" * len(COLS)

    print("## Test accuracy (%), mean ± std over splits\n")
    print("Hyper-parameters of features and classifier chosen on validation. Bold: best classifier "
          "for that feature method and column.\n")
    print(head); print(sep)
    for m in methods:
        best = {col: max(np.mean(list(acc[(m, c, *col)].values())) for c in classifiers if (m, c, *col) in acc)
                for col in COLS if any((m, c, *col) in acc for c in classifiers)}
        for c in classifiers:
            cells = []
            for col in COLS:
                a = np.array(list(acc.get((m, c, *col), {}).values()))
                if a.size == 0:
                    cells.append("–"); continue
                s = f"{a.mean():.1f} ± {a.std():.1f}"
                cells.append(f"**{s}**" if np.isclose(a.mean(), best[col]) else s)
            print(f"| {m} | {NAMES[c]} | " + " | ".join(cells) + " |")

    print("\n## Paired with 1-NN on the same splits: mean gain in points (wins / ties / losses)\n")
    print(head); print(sep)
    for m in methods:
        for c in classifiers:
            if c == "nn":
                continue
            cells = []
            for col in COLS:
                a, b = acc.get((m, c, *col), {}), acc.get((m, "nn", *col), {})
                seeds = sorted(set(a) & set(b))
                if not seeds:
                    cells.append("–"); continue
                d = np.array([a[s] - b[s] for s in seeds])
                cells.append(f"{d.mean():+.1f} ({(d > 1e-9).sum()}/{(np.abs(d) <= 1e-9).sum()}/{(d < -1e-9).sum()})")
            print(f"| {m} | {NAMES[c]} | " + " | ".join(cells) + " |")

    print("\n## Hyper-parameters chosen on validation (Extended Yale B, 20 train)\n")
    for m in methods:
        for c in classifiers:
            h = hps.get((m, c, "yaleB", 20))
            if h:
                keys = h[0].keys()
                print(f"* {m} / {NAMES[c]}: " + ", ".join(
                    f"{k} ∈ {sorted(set(x[k] for x in h), key=str)}" for k in keys) if keys else f"* {m} / {NAMES[c]}: –")


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    acc, _ = load()
    stat = lambda m, c, col: (np.mean(list(acc[(m, c, *col)].values())), np.std(list(acc[(m, c, *col)].values())))
    feats = ["PCA", "KPCA", "PCA+LDA", "KPCA+LDA", "FaceNet"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.4))
    axes = axes.ravel()

    ax = axes[0]                                                   # Yale Faces: grouped bars
    w = 0.16
    for j, c in enumerate(NAMES):
        ms, ss = zip(*(stat(m, c, ("yale", 5)) for m in feats))
        ax.bar(np.arange(len(feats)) + (j - 2) * w, ms, w, yerr=ss, capsize=2, color=COLORS[c], label=NAMES[c])
    ax.set_xticks(range(len(feats))); ax.set_xticklabels(feats, fontsize=9)
    ax.set_ylim(0, 105); ax.set_ylabel("test accuracy (%)"); ax.grid(axis="y", alpha=0.3)
    ax.set_title("Yale Faces (5 train / subject)")

    ns = [5, 10, 20, 30]                                           # Extended Yale B: accuracy vs training size
    for i, (ax, m) in enumerate(zip(axes[1:], feats), start=1):
        for c in NAMES:
            ms, ss = map(np.array, zip(*(stat(m, c, ("yaleB", n)) for n in ns)))
            ax.errorbar(ns, ms, yerr=ss, fmt="o-", capsize=3, color=COLORS[c], linewidth=2, markersize=5,
                        label=NAMES[c])
        ax.set_xticks(ns); ax.set_xlabel("training images per subject")
        ax.set_ylim(0, 105); ax.grid(True, alpha=0.3)
        if i == 3:
            ax.set_ylabel("test accuracy (%)")
        ax.set_title(f"Extended Yale B: {m}")
    plt.suptitle("Same features and splits, different final classifier "
                 "(all hyper-parameters chosen on validation; mean ± std over splits)", y=1.0)
    plt.tight_layout()
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.0), fontsize=10, frameon=False)
    plt.savefig(FIGURE, dpi=110, bbox_inches="tight")
    print(f"wrote {FIGURE}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true")
    figure() if ap.parse_args().figure else main()
