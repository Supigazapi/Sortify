"""Train one experiment (see EXPERIMENTS in sortify/config.py).

Usage:  python train.py --exp e2_finetune
Output: results/experiments/<exp>/model.keras, history.json, training_curves.png, train_info.json

Transfer-learning experiments train in two stages:
  Stage 1: backbone frozen, only the new classifier head learns (larger lr).
  Stage 2: top part of the backbone is unfrozen and fine-tuned (much smaller lr),
           so the pretrained features adapt to trash images without being destroyed.
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")  # save plots to files; no display needed (works on servers/Colab)
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from sortify import config
from sortify.data import make_dataset, read_split
from sortify.model import build_model, unfreeze_top


def class_weights():
    """Give rarer classes (e.g. 'trash') more weight in the loss so the model
    doesn't just ignore them:  weight_c = total / (num_classes * count_c)."""
    _, labels = read_split("train")
    counts = np.bincount(labels, minlength=config.NUM_CLASSES)
    return {i: counts.sum() / (config.NUM_CLASSES * c) for i, c in enumerate(counts)}


def compile_model(model, lr):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",   # integer labels 0..5, softmax output
        metrics=["accuracy"],
    )


def plot_history(history, stage1_epochs, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs = np.arange(1, len(history["loss"]) + 1)
    for ax, metric in zip(axes, ["accuracy", "loss"]):
        ax.plot(epochs, history[metric], label="train")
        ax.plot(epochs, history[f"val_{metric}"], label="validation")
        if stage1_epochs < len(epochs):
            ax.axvline(stage1_epochs + 0.5, color="gray", linestyle="--", label="start fine-tuning")
        ax.set_xlabel("epoch")
        ax.set_title(metric)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(exp_name):
    exp = config.EXPERIMENTS[exp_name]
    out_dir = config.EXPERIMENTS_DIR / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "model.keras"
    tf.keras.utils.set_random_seed(config.SEED)

    print(f"=== {exp_name}: {exp['description']} ===")
    train_ds = make_dataset("train", training=True, use_augmentation=exp["augment"])
    val_ds = make_dataset("val")
    weights = class_weights()

    model, backbone = build_model(exp)
    model.summary()

    def callbacks():
        return [
            # keep the weights from the epoch with the best validation accuracy
            tf.keras.callbacks.ModelCheckpoint(model_path, monitor="val_accuracy",
                                               save_best_only=True, verbose=1),
            # stop when validation loss stops improving (prevents overfitting)
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", restore_best_weights=True,
                                             patience=exp.get("patience", config.EARLY_STOP_PATIENCE)),
        ]

    start = time.time()
    # ---- Stage 1 -----------------------------------------------------------
    compile_model(model, exp["head_lr"])
    checkpoint, early_stop = callbacks()
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=exp["head_epochs"],
                   class_weight=weights, callbacks=[checkpoint, early_stop])
    history = {k: list(v) for k, v in h1.history.items()}
    stage1_epochs = len(history["loss"])

    # ---- Stage 2 (fine-tuning) ---------------------------------------------
    if backbone is not None and exp["fine_tune_epochs"] > 0:
        n_frozen = unfreeze_top(backbone, exp["unfreeze_frac"])
        print(f"\nFine-tuning: layers {n_frozen}..{len(backbone.layers)} of the backbone are trainable")
        compile_model(model, exp["fine_tune_lr"])   # must recompile after changing trainable
        _, early_stop2 = callbacks()
        h2 = model.fit(train_ds, validation_data=val_ds,
                       initial_epoch=stage1_epochs,
                       epochs=stage1_epochs + exp["fine_tune_epochs"],
                       class_weight=weights, callbacks=[checkpoint, early_stop2])
        for k, v in h2.history.items():
            history[k] += list(v)
    train_seconds = time.time() - start

    history = {k: [float(x) for x in v] for k, v in history.items()}
    best_epoch = int(np.argmax(history["val_accuracy"])) + 1
    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    with open(out_dir / "train_info.json", "w") as f:
        json.dump({
            "experiment": exp_name, **exp,
            "epochs_run": len(history["loss"]), "stage1_epochs": stage1_epochs,
            "best_epoch": best_epoch, "best_val_accuracy": max(history["val_accuracy"]),
            "train_time_seconds": round(train_seconds, 1),
            "total_params": int(model.count_params()),
            "hardware": "CPU, 4 vCPU (no GPU)",
            "tensorflow_version": tf.__version__,
        }, f, indent=2)
    plot_history(history, stage1_epochs, f"{exp_name}: {exp['description']}",
                 out_dir / "training_curves.png")
    print(f"\nDone in {train_seconds / 60:.1f} min. Best val_accuracy "
          f"{max(history['val_accuracy']):.4f} at epoch {best_epoch}. Saved to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default="e2_finetune", choices=list(config.EXPERIMENTS))
    main(parser.parse_args().exp)
