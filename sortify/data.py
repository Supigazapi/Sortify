"""Dataset preparation and tf.data input pipelines."""
import csv
import random
import shutil
import zipfile
from collections import defaultdict

import tensorflow as tf

from . import config


def extract_dataset():
    """Unzip TrashNet into data/images/<class>/ (skips macOS junk files)."""
    if config.IMAGES_DIR.exists() and any(config.IMAGES_DIR.iterdir()):
        print(f"Images already extracted at {config.IMAGES_DIR}")
        return
    print(f"Extracting {config.DATASET_ZIP} ...")
    with zipfile.ZipFile(config.DATASET_ZIP) as zf:
        for member in zf.namelist():
            parts = member.split("/")
            # Expected layout: dataset-resized/<class>/<name>.jpg
            if (len(parts) == 3 and parts[0] == "dataset-resized"
                    and parts[1] in config.CLASS_NAMES and parts[2].endswith(".jpg")):
                target = config.IMAGES_DIR / parts[1] / parts[2]
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    print("Done.")


def make_splits():
    """Stratified train/val/test split, saved as CSV files for reproducibility.

    "Stratified" means every class is split with the same proportions, which
    matters here because the 'trash' class is much smaller than the others.
    """
    rng = random.Random(config.SEED)
    splits = defaultdict(list)
    for label, name in enumerate(config.CLASS_NAMES):
        files = sorted((config.IMAGES_DIR / name).glob("*.jpg"))
        rng.shuffle(files)
        n_val = round(len(files) * config.VAL_FRACTION)
        n_test = round(len(files) * config.TEST_FRACTION)
        rows = [(f.relative_to(config.IMAGES_DIR).as_posix(), label) for f in files]
        splits["test"] += rows[:n_test]
        splits["val"] += rows[n_test:n_test + n_val]
        splits["train"] += rows[n_test + n_val:]

    config.SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        with open(config.SPLITS_DIR / f"{split}.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["path", "label"])
            writer.writerows(rows)
        print(f"{split:5s}: {len(rows)} images")


def read_split(split):
    """Return (list_of_full_paths, list_of_int_labels) for 'train'/'val'/'test'."""
    paths, labels = [], []
    with open(config.SPLITS_DIR / f"{split}.csv") as f:
        for row in csv.DictReader(f):
            paths.append(str(config.IMAGES_DIR / row["path"]))
            labels.append(int(row["label"]))
    return paths, labels


def load_image(path):
    """Read a JPEG and resize it to IMG_SIZE x IMG_SIZE. Pixel values stay in [0, 255];
    the model itself rescales them, so the web demo can feed raw pixels too."""
    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, (config.IMG_SIZE, config.IMG_SIZE))
    return image


# Data augmentation: random changes applied only to TRAINING images so the
# model sees slightly different versions every epoch and overfits less.
augment = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.15),
    tf.keras.layers.RandomZoom(0.15),
    tf.keras.layers.RandomTranslation(0.1, 0.1),
    tf.keras.layers.RandomBrightness(0.15, value_range=(0, 255)),
    tf.keras.layers.RandomContrast(0.15),
], name="augmentation")


def make_dataset(split, training=False, use_augmentation=True):
    """Build a batched, prefetched tf.data.Dataset for one split.
    Shuffling and augmentation are only applied when training=True."""
    paths, labels = read_split(split)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=config.SEED, reshuffle_each_iteration=True)
    ds = ds.map(lambda p, y: (load_image(p), y), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(config.BATCH_SIZE)
    if training and use_augmentation:
        ds = ds.map(lambda x, y: (augment(x, training=True), y),
                    num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)
