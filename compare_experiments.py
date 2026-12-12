"""Collect the results of all experiments into one comparison table + charts.

Usage:  python compare_experiments.py
Output: results/comparison.md, results/comparison.csv, results/comparison.png,
        results/val_curves_all.png
"""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sortify import config


def load(exp_name):
    d = config.EXPERIMENTS_DIR / exp_name
    if not (d / "metrics.json").exists():
        return None
    info = json.loads((d / "train_info.json").read_text())
    metrics = json.loads((d / "metrics.json").read_text())
    history = json.loads((d / "history.json").read_text())
    return info, metrics, history


def main():
    rows, histories = [], {}
    for name in config.EXPERIMENTS:
        res = load(name)
        if res is None:
            print(f"(skipping {name}: not trained/evaluated yet)")
            continue
        info, m, h = res
        histories[name] = h
        # gap between train and val accuracy at the best epoch = sign of overfitting
        b = info["best_epoch"] - 1
        rows.append({
            "experiment": name,
            "changed_variable": info["variable"],
            "description": info["description"],
            "test_accuracy": round(m["test_accuracy"], 4),
            "macro_precision": round(m["macro_precision"], 4),
            "macro_recall": round(m["macro_recall"], 4),
            "macro_f1": round(m["macro_f1"], 4),
            "trash_f1": round(m["per_class_f1"]["trash"], 4),
            "best_val_accuracy": round(info["best_val_accuracy"], 4),
            "train_val_gap_at_best": round(h["accuracy"][b] - h["val_accuracy"][b], 4),
            "epochs_run": info["epochs_run"],
            "best_epoch": info["best_epoch"],
            "train_time_min": round(info["train_time_seconds"] / 60, 1),
            "params_M": round(m["total_params"] / 1e6, 2),
            "model_size_MB": m["model_size_mb"],
            "inference_ms_cpu": m["inference_ms_per_image_cpu"],
        })

    config.RESULTS_DIR.mkdir(exist_ok=True)
    with open(config.RESULTS_DIR / "comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    cols = ["experiment", "changed_variable", "test_accuracy", "macro_f1", "trash_f1",
            "train_val_gap_at_best", "epochs_run", "train_time_min", "params_M",
            "model_size_MB", "inference_ms_cpu"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    table = "\n".join(lines)
    (config.RESULTS_DIR / "comparison.md").write_text(
        "# Experiment comparison (test set, 379 images)\n\n" + table + "\n\n"
        "Training time and inference time were measured on a 4-vCPU machine without GPU.\n")
    print(table)

    # Bar chart: accuracy and macro F1 per experiment
    names = [r["experiment"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    x = range(len(names))
    axes[0].bar([i - 0.2 for i in x], [r["test_accuracy"] for r in rows], 0.4, label="accuracy")
    axes[0].bar([i + 0.2 for i in x], [r["macro_f1"] for r in rows], 0.4, label="macro F1")
    axes[0].set_ylim(0, 1); axes[0].set_title("Test performance"); axes[0].legend()
    axes[1].bar(x, [r["train_time_min"] for r in rows], color="tab:orange")
    axes[1].set_title("Training time (min, CPU)")
    axes[2].bar(x, [r["inference_ms_cpu"] for r in rows], color="tab:green")
    axes[2].set_title("Inference time per image (ms, CPU)")
    for ax in axes:
        ax.set_xticks(list(x)); ax.set_xticklabels(names, rotation=30, ha="right")
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "comparison.png", dpi=120)
    plt.close(fig)

    # Validation curves of all experiments on one plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, h in histories.items():
        axes[0].plot(range(1, len(h["val_accuracy"]) + 1), h["val_accuracy"], label=name)
        axes[1].plot(range(1, len(h["val_loss"]) + 1), h["val_loss"], label=name)
    axes[0].set_title("Validation accuracy"); axes[1].set_title("Validation loss")
    for ax in axes:
        ax.set_xlabel("epoch"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "val_curves_all.png", dpi=120)
    plt.close(fig)
    print(f"\nSaved comparison to {config.RESULTS_DIR}/")


if __name__ == "__main__":
    main()
