"""Model definitions.

1. simple_cnn      - a small CNN trained from scratch (our baseline).
2. mobilenetv2     - ImageNet-pretrained MobileNetV2 + new classifier head.
3. efficientnetb0  - ImageNet-pretrained EfficientNetB0 + new classifier head.

Every model takes raw pixels in [0, 255] and does its own rescaling, so the
scripts and the web demo can always feed the same input.
"""
import tensorflow as tf
from tensorflow.keras import layers

from . import config


def build_simple_cnn(dropout=0.4):
    """5 conv blocks (Conv 3x3 -> BatchNorm -> ReLU -> MaxPool), doubling the
    filters each time, then global average pooling and a softmax classifier.
    Kept deliberately small (~1M params) so it trains in reasonable time on a CPU."""
    inputs = tf.keras.Input(shape=(config.IMG_SIZE, config.IMG_SIZE, 3), name="image")
    x = layers.Rescaling(1.0 / 255, name="rescale")(inputs)        # -> [0, 1]
    for filters in [32, 64, 128, 256, 256]:
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D(name="pool")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    outputs = layers.Dense(config.NUM_CLASSES, activation="softmax", name="probs")(x)
    return tf.keras.Model(inputs, outputs, name="simple_cnn"), None


def build_transfer_model(arch, dropout=0.3):
    """Pretrained backbone (frozen at first) + GlobalAveragePooling + Dropout + Dense.

    Why transfer learning? TrashNet has only ~2,500 images, too few to train a
    deep CNN from scratch. The backbone already learned general visual features
    (edges, textures, shapes) from 1.28M ImageNet images; we reuse them and
    only learn how to map them to our 6 classes.
    """
    shape = (config.IMG_SIZE, config.IMG_SIZE, 3)
    inputs = tf.keras.Input(shape=shape, name="image")
    if arch == "mobilenetv2":
        # MobileNetV2 expects pixels in [-1, 1]
        x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="rescale")(inputs)
        backbone = tf.keras.applications.MobileNetV2(
            input_shape=shape, include_top=False, weights="imagenet")
    elif arch == "efficientnetb0":
        # Keras' EfficientNet includes its own rescaling/normalisation layers
        x = inputs
        backbone = tf.keras.applications.EfficientNetB0(
            input_shape=shape, include_top=False, weights="imagenet")
    else:
        raise ValueError(f"Unknown architecture: {arch}")

    backbone.trainable = False   # stage 1: only the new head is trained
    # training=False keeps BatchNorm layers in inference mode, even after we
    # unfreeze the backbone; recommended when fine-tuning on a small dataset.
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D(name="pool")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    outputs = layers.Dense(config.NUM_CLASSES, activation="softmax", name="probs")(x)
    return tf.keras.Model(inputs, outputs, name=arch), backbone


def build_model(exp):
    """Build the model described by an experiment config dict."""
    if exp["arch"] == "simple_cnn":
        return build_simple_cnn(exp["dropout"])
    return build_transfer_model(exp["arch"], exp["dropout"])


def unfreeze_top(backbone, fraction):
    """Stage 2: unfreeze the top `fraction` of the backbone's layers."""
    backbone.trainable = True
    n_frozen = int(len(backbone.layers) * (1 - fraction))
    for layer in backbone.layers[:n_frozen]:
        layer.trainable = False
    return n_frozen
