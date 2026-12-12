"""Choose the model for the app and export it to ONNX for the web demo.

Copies results/experiments/<exp>/model.keras to models/sortify.keras (used by
predict.py) and converts it to web/model/sortify.onnx. The browser runs the
ONNX file with onnxruntime-web, so no server/GPU is needed and the demo can be
hosted as a static site on Vercel.

Usage:  python export_onnx.py --exp e2_finetune
"""
import argparse
import json
import shutil

import numpy as np
import onnxruntime as ort
import tensorflow as tf
import tf2onnx

from sortify import config


def main(exp_name):
    config.MODELS_DIR.mkdir(exist_ok=True)
    shutil.copy(config.EXPERIMENTS_DIR / exp_name / "model.keras", config.DEPLOY_MODEL_PATH)
    print(f"Deployed model: {exp_name} -> {config.DEPLOY_MODEL_PATH}")
    model = tf.keras.models.load_model(config.DEPLOY_MODEL_PATH)
    config.WEB_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    spec = (tf.TensorSpec((None, config.IMG_SIZE, config.IMG_SIZE, 3), tf.float32, name="image"),)
    # Wrap in a tf.function so tf2onnx gets a clean graph with a named input.
    fn = tf.function(lambda x: model(x, training=False))
    tf2onnx.convert.from_function(fn, input_signature=spec, opset=17,
                                  output_path=str(config.ONNX_PATH))
    with open(config.WEB_MODEL_DIR / "labels.json", "w") as f:
        json.dump(config.CLASS_NAMES, f)
    with open(config.WEB_MODEL_DIR / "model_info.json", "w") as f:
        json.dump({"experiment": exp_name, **config.EXPERIMENTS[exp_name]}, f, indent=2)

    # Sanity check: ONNX and Keras should give (almost) identical outputs.
    x = np.random.uniform(0, 255, (2, config.IMG_SIZE, config.IMG_SIZE, 3)).astype(np.float32)
    sess = ort.InferenceSession(str(config.ONNX_PATH))
    onnx_out = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    keras_out = model.predict(x, verbose=0)
    print(f"Exported {config.ONNX_PATH} "
          f"({config.ONNX_PATH.stat().st_size / 1e6:.1f} MB), "
          f"max diff vs Keras = {np.abs(onnx_out - keras_out).max():.2e}")
    print("ONNX input name:", sess.get_inputs()[0].name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default="e2_finetune", choices=list(config.EXPERIMENTS))
    main(parser.parse_args().exp)
