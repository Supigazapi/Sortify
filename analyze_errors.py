"""Error analysis: which classes get confused, and what do the mistakes look like?

Usage:  python analyze_errors.py --exp e2_finetune
Output: results/error_analysis/{misclassified_grid.png, confusion_pairs.csv,
        confidence_hist.png, misclassified.csv}
"""
import argparse
import csv
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from sortify import config


def main(exp_name):
    pred_file = config.EXPERIMENTS_DIR / exp_name / "test_predictions.csv"
    rows = list(csv.DictReader(open(pred_file)))
    wrong = [r for r in rows if r["true"] != r["pred"]]
    right = [r for r in rows if r["true"] == r["pred"]]
    out = config.RESULTS_DIR / "error_analysis"
    out.mkdir(parents=True, exist_ok=True)

    print(f"{len(wrong)} / {len(rows)} test images misclassified ({len(wrong)/len(rows):.1%})\n")
    pairs = Counter((r["true"], r["pred"]) for r in wrong)
    print("Most common confusions (true -> predicted):")
    with open(out / "confusion_pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true", "predicted", "count"])
        for (t, p), n in pairs.most_common():
            w.writerow([t, p, n])
            print(f"  {t:10s} -> {p:10s} {n}")

    # Save misclassified list with an empty 'pattern' column to fill in by hand
    with open(out / "misclassified.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "true", "pred", "confidence", "observed_pattern (fill in)"])
        for r in sorted(wrong, key=lambda r: -float(r["confidence"])):
            w.writerow([r["path"], r["true"], r["pred"], r["confidence"], ""])

    # Grid of misclassified images, most confident mistakes first
    wrong_sorted = sorted(wrong, key=lambda r: -float(r["confidence"]))[:24]
    cols = 6
    nrows = (len(wrong_sorted) + cols - 1) // cols
    fig, axes = plt.subplots(nrows, cols, figsize=(cols * 2.6, nrows * 2.6))
    for ax in axes.flat:
        ax.axis("off")
    for ax, r in zip(axes.flat, wrong_sorted):
        ax.imshow(Image.open(config.IMAGES_DIR / r["path"]))
        ax.set_title(f"true: {r['true']}\npred: {r['pred']} ({float(r['confidence']):.0%})",
                     fontsize=9, color="crimson")
    fig.suptitle(f"Misclassified test images ({exp_name}), most confident first")
    fig.tight_layout()
    fig.savefig(out / "misclassified_grid.png", dpi=110)
    plt.close(fig)

    # Is the model's confidence meaningful? Compare correct vs wrong predictions
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist([float(r["confidence"]) for r in right], bins=20, range=(0, 1), alpha=0.7, label="correct")
    ax.hist([float(r["confidence"]) for r in wrong], bins=20, range=(0, 1), alpha=0.7, label="wrong")
    ax.set_xlabel("confidence of predicted class"); ax.set_ylabel("images"); ax.legend()
    ax.set_title("Prediction confidence: correct vs. wrong")
    fig.tight_layout()
    fig.savefig(out / "confidence_hist.png", dpi=120)
    plt.close(fig)

    for thr in [0.5, 0.7, 0.9]:
        kept = [r for r in rows if float(r["confidence"]) >= thr]
        acc = sum(r["true"] == r["pred"] for r in kept) / max(len(kept), 1)
        print(f"confidence >= {thr}: {len(kept)/len(rows):.0%} of images, accuracy {acc:.1%}")
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default="e2_finetune", choices=list(config.EXPERIMENTS))
    main(parser.parse_args().exp)
