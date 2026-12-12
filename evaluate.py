"""Evaluate one trained experiment on the held-out TEST set.

Usage:  python evaluate.py --exp e2_finetune
Output (in results/experiments/<exp>/): metrics.json, classification_report.txt,
        confusion_matrix.png, test_predictions.csv

The test set is never used for training or for choosing the best epoch, so
these numbers are an honest estimate of performance on new images.
"""
import argparse
import csv
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score)

from sortify import config
from sortify.data import load_image, make_dataset, read_split


def measure_inference_ms(model, n=50):
    """Average time to classify ONE image (batch size 1) on this machine."""
    x = tf.random.uniform((1, config.IMG_SIZE, config.IMG_SIZE, 3), 0, 255)
    for _ in range(5):                 # warm-up runs are not timed
        model(x, training=False)
    start = time.perf_counter()
    for _ in range(n):
        model(x, training=False)
    return (time.perf_counter() - start) / n * 1000


def main(exp_name):
    out_dir = config.EXPERIMENTS_DIR / exp_name
    model_path = out_dir / "model.keras"
    model = tf.keras.models.load_model(model_path)

    paths, y_true = read_split("test")
    probs = model.predict(make_dataset("test"), verbose=1)
    y_pred = probs.argmax(axis=1)

    metrics = {
        "experiment": exp_name,
        "test_accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro"),
        "macro_recall": recall_score(y_true, y_pred, average="macro"),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "per_class_f1": dict(zip(config.CLASS_NAMES,
                                 f1_score(y_true, y_pred, average=None).tolist())),
        "num_test_images": len(y_true),
        "inference_ms_per_image_cpu": round(measure_inference_ms(model), 1),
        "model_size_mb": round(model_path.stat().st_size / 1e6, 1),
        "total_params": int(model.count_params()),
    }
    report = classification_report(y_true, y_pred, target_names=config.CLASS_NAMES, digits=3)
    print(f"\nTest accuracy {metrics['test_accuracy']:.4f} | macro F1 {metrics['macro_f1']:.4f} "
          f"| {metrics['inference_ms_per_image_cpu']} ms/image\n")
    print(report)

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    (out_dir / "classification_report.txt").write_text(report)

    # Per-image predictions, used later for error analysis
    with open(out_dir / "test_predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "true", "pred", "confidence"] + config.CLASS_NAMES)
        for p, t, pr, row in zip(paths, y_true, y_pred, probs):
            rel = str(p).split("images/")[-1]
            w.writerow([rel, config.CLASS_NAMES[t], config.CLASS_NAMES[pr], f"{row[pr]:.4f}"]
                       + [f"{v:.4f}" for v in row])

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=config.CLASS_NAMES).plot(
        ax=ax, cmap="Blues", colorbar=False, xticks_rotation=45)
    ax.set_title(f"{exp_name} (test acc {metrics['test_accuracy']:.1%})")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=120)
    plt.close(fig)
    print(f"Saved results to {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default="e2_finetune", choices=list(config.EXPERIMENTS))
    main(parser.parse_args().exp)
