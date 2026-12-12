"""Classify your own photos with the deployed model (models/sortify.keras).

Usage:  python predict.py path/to/photo.jpg [more.jpg ...]
"""
import sys

import numpy as np
import tensorflow as tf

from sortify import config
from sortify.data import load_image


def main(paths):
    model = tf.keras.models.load_model(config.DEPLOY_MODEL_PATH)
    for path in paths:
        image = load_image(path)[tf.newaxis, ...]      # add batch dimension
        probs = model.predict(image, verbose=0)[0]
        top = np.argsort(probs)[::-1][:3]
        print(f"\n{path}")
        for i in top:
            print(f"  {config.CLASS_NAMES[i]:10s} {probs[i]:6.1%}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
