"""Robustness test: how does accuracy change when photo conditions change?

TrashNet photos are clean (one object, white background, good light). Real
photos are not. We simulate common real-world changes on the TEST set and
measure accuracy for each, without retraining.

Usage:  python robustness.py --exp e2_finetune [--exp baseline_cnn ...]
Output: results/robustness.csv, results/robustness.png, results/robustness_examples.png
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from sortify import config
from sortify.data import load_image, read_split

S = config.IMG_SIZE


def blur(x):
    k = np.ones((7, 7, 1, 1), np.float32) / 49.0           # 7x7 box blur per channel
    k = tf.constant(np.repeat(k, 3, axis=2))
    return tf.nn.depthwise_conv2d(x, k, [1, 1, 1, 1], "SAME")


def make_background(batch_size, seed=0):
    """Random coloured, noisy 'cluttered' backgrounds (e.g. table, floor, grass)."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(40, 200, (batch_size, 1, 1, 3))
    noise = rng.normal(0, 35, (batch_size, S // 8, S // 8, 3))
    noise = tf.image.resize(noise, (S, S)).numpy()
    return np.clip(base + noise, 0, 255).astype(np.float32)


def replace_background(x):
    """Replace near-white background pixels with a cluttered background."""
    whiteness = tf.reduce_min(x, axis=-1, keepdims=True)    # high when all channels bright
    mask = tf.cast(whiteness > 175, tf.float32)
    return mask * make_background(x.shape[0]) + (1 - mask) * x


CORRUPTIONS = {
    "clean": lambda x: x,
    "dark (x0.5)": lambda x: x * 0.5,
    "bright (+60)": lambda x: tf.clip_by_value(x + 60, 0, 255),
    "blur (7x7)": blur,
    "gaussian noise (σ=25)": lambda x: tf.clip_by_value(
        x + tf.random.stateless_normal(tf.shape(x), seed=(1, 2), stddev=25), 0, 255),
    "low resolution (56px)": lambda x: tf.image.resize(tf.image.resize(x, (56, 56)), (S, S)),
    "rotated 90°": lambda x: tf.image.rot90(x),
    "cluttered background": replace_background,
}


def load_test_images():
    paths, labels = read_split("test")
    images = tf.stack([load_image(p) for p in paths])
    return images, np.array(labels)


def main(exp_names):
    images, labels = load_test_images()
    results = {}
    for exp_name in exp_names:
        model = tf.keras.models.load_model(config.EXPERIMENTS_DIR / exp_name / "model.keras")
        results[exp_name] = {}
        for name, fn in CORRUPTIONS.items():
            preds = []
            for i in range(0, len(images), 64):
                batch = tf.cast(fn(images[i:i + 64]), tf.float32)
                preds.append(model.predict(batch, verbose=0).argmax(1))
            acc = float((np.concatenate(preds) == labels).mean())
            results[exp_name][name] = acc
            print(f"{exp_name:20s} {name:24s} {acc:.3f}")

    with open(config.RESULTS_DIR / "robustness.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition"] + exp_names)
        for name in CORRUPTIONS:
            w.writerow([name] + [f"{results[e][name]:.4f}" for e in exp_names])

    fig, ax = plt.subplots(figsize=(11, 4.5))
    width = 0.8 / len(exp_names)
    x = np.arange(len(CORRUPTIONS))
    for i, e in enumerate(exp_names):
        ax.bar(x + i * width, [results[e][c] for c in CORRUPTIONS], width, label=e)
    ax.set_xticks(x + width * (len(exp_names) - 1) / 2)
    ax.set_xticklabels(list(CORRUPTIONS), rotation=25, ha="right")
    ax.set_ylabel("test accuracy"); ax.set_ylim(0, 1); ax.grid(axis="y", alpha=0.3); ax.legend()
    ax.set_title("Robustness to changed photo conditions")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "robustness.png", dpi=120)
    plt.close(fig)

    # Show what each condition looks like on one example image
    fig, axes = plt.subplots(1, len(CORRUPTIONS), figsize=(2.3 * len(CORRUPTIONS), 2.6))
    sample = images[:1]
    for ax, (name, fn) in zip(axes, CORRUPTIONS.items()):
        ax.imshow(np.clip(fn(sample)[0].numpy(), 0, 255).astype("uint8"))
        ax.set_title(name, fontsize=8); ax.axis("off")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "robustness_examples.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", action="append", choices=list(config.EXPERIMENTS))
    args = parser.parse_args()
    main(args.exp or ["e2_finetune"])
