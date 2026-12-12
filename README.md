# Sortify ♻️ — Deep Learning Trash Classifier

Sortify classifies a photo of a piece of waste into one of six categories —
**cardboard, glass, metal, paper, plastic, trash** — using a convolutional
neural network trained with **transfer learning**. It ships with a trained
model and a web demo that runs entirely in the browser and can be hosted for
free on Vercel.

| | |
|---|---|
| **Model** | MobileNetV2 (ImageNet-pretrained) + new classification head, fine-tuned (experiment E4) |
| **Dataset** | [TrashNet](https://github.com/garythung/trashnet) — 2,527 images, 6 classes |
| **Test accuracy** | **91.0%** (macro F1 0.887) on 379 held-out images |
| **Experiments** | 1 baseline + 5 experiments, all trained and evaluated in this repo |
| **Framework** | TensorFlow / Keras, exported to ONNX for the web |
| **Web demo** | [sortify-xi-two.vercel.app](https://sortify-xi-two.vercel.app): photo upload + real-time camera mode, runs in the browser with onnxruntime-web |

![Live camera mode](docs/demo_camera_screenshot.png)

---

## 1. Problem

Sorting waste correctly is essential for recycling, but people often get it
wrong. The goal is to automatically recognise the material of an item from a
single photo, which could power a smart bin or a recycling-helper app.

## 2. Dataset

[TrashNet](https://github.com/garythung/trashnet) (Thung & Yang, Stanford
CS229, 2016) contains photos of single objects on a white background, resized
to 512×384.

| Class | Images |
|---|---|
| paper | 594 |
| glass | 501 |
| plastic | 482 |
| metal | 410 |
| cardboard | 403 |
| trash | 137 |
| **total** | **2,527** |

The dataset is included in this repo as `data/dataset-resized.zip` (MIT
license, see `data/TRASHNET_LICENSE`). `prepare_data.py` extracts it and creates
a **stratified 70 / 15 / 15 split** (train / validation / test) with a fixed
random seed. The split is saved to `data/splits/*.csv`, so every run uses
exactly the same images.

Note the **class imbalance**: "trash" has ~4× fewer images than "paper". We
handle this with **class weights** in the loss (rarer classes count more).

## 3. Approach

### Why transfer learning?
2,500 images are far too few to train a deep CNN from scratch. Instead we take
**MobileNetV2**, which has already learned general visual features (edges,
textures, shapes) from 1.4 million ImageNet images, and adapt it to our task.
MobileNetV2 is also small (~2.3M parameters, ~9 MB), so it runs fast in a
browser.

### Architecture
```
input image (224×224×3, pixels 0–255)
  → Rescaling to [-1, 1]
  → MobileNetV2 backbone (pretrained, no top)      → 7×7×1280 feature map
  → GlobalAveragePooling2D                          → 1280 features
  → Dropout(0.3)
  → Dense(6, softmax)                               → class probabilities
```

### Training in two stages
1. **Train the head** (10 epochs, Adam, lr = 1e-3): the backbone is frozen, so
   only the new Dense layer learns. This quickly gets a good classifier without
   destroying the pretrained features.
2. **Fine-tune** (up to 20 epochs, lr = 1e-4 for the final model): the top 35%
   of the backbone's layers are unfrozen and trained with a 10× smaller
   learning rate so the features adapt to trash images. Early stopping on
   validation loss prevents overfitting. BatchNorm layers stay in inference
   mode, which is the standard recommendation when fine-tuning on a small
   dataset.

### Data augmentation
Training images are randomly flipped, rotated (±15%), zoomed, shifted, and
have their brightness and contrast changed. This makes the model robust to how
a photo is taken and reduces overfitting. Validation and test images are never
augmented.

### Other details
- Loss: sparse categorical cross-entropy (integer labels, softmax output)
- Optimizer: Adam; batch size 32; input 224×224
- Class weights to compensate for the small "trash" class
- Best checkpoint chosen by **validation** accuracy; the test set is only used for the final evaluation
- All hyperparameters and experiment definitions live in [`sortify/config.py`](sortify/config.py)

## 4. Results

All numbers below come from actual runs of the scripts in this repository.
The **test set** was never used for training or for picking the best epoch.

### Experiments
Each experiment changes **one variable** compared with an earlier one:

| ID | Experiment | Changed variable |
|---|---|---|
| Baseline | Small CNN (5 conv blocks, ~1M params) trained from scratch | – |
| E1 | MobileNetV2 pretrained, backbone frozen | Transfer learning (vs. baseline) |
| E2 | E1 + fine-tune top 35% of backbone, lr 1e-5 | Fine-tuning (vs. E1) |
| E3 | E2 without data augmentation | Data augmentation (vs. E2) |
| E4 | E2 with fine-tuning lr 1e-4 | Learning rate (vs. E2) |
| E5 | E2 with EfficientNetB0 backbone | Architecture (vs. E2) |

### Results on the test set (379 images)

| Experiment | Test acc. | Macro F1 | "trash" F1 | Train–val acc. gap | Epochs | Train time (CPU) | Params | CPU inference |
|---|---|---|---|---|---|---|---|---|
| Baseline CNN | 53.8% | 0.506 | 0.279 | 0.113 | 21 | 21.2 min | 0.98M | 27.5 ms |
| E1 frozen | 82.6% | 0.781 | 0.429 | −0.034 | 10 | 3.3 min | 2.27M | 142 ms |
| E2 fine-tune | 87.9% | 0.845 | 0.595 | 0.005 | 20 | 7.8 min | 2.27M | 144 ms |
| E3 no augmentation | 87.3% | 0.839 | 0.579 | 0.099 | 22 | 6.4 min | 2.27M | 138 ms |
| **E4 fine-tune lr 1e-4** | **91.0%** | **0.887** | **0.718** | 0.020 | 28 | 12.0 min | 2.27M | 160 ms |
| E5 EfficientNetB0 | 88.7% | 0.847 | 0.564 | 0.038 | 30 | 17.0 min | 4.06M | 261 ms |

Measured on a 4-vCPU machine without a GPU (TensorFlow 2.22). Full numbers:
[`results/comparison.csv`](results/comparison.csv); per-experiment curves,
confusion matrices and reports in [`results/experiments/`](results/experiments).

![Comparison](results/comparison.png)
![Validation curves](results/val_curves_all.png)

### Key findings
- **Transfer learning matters most** (+29 points, baseline → E1). With only
  1,769 training images the from-scratch CNN learns slowly and its validation
  loss is very unstable (see the blue curve); early stopping ended it at epoch
  21 while validation accuracy was still rising, so the baseline is a lower
  bound rather than the best a from-scratch CNN can do.
- **Fine-tuning helps** (+5.3 points, E1 → E2): adapting the top layers to
  trash images beats using frozen ImageNet features.
- **Augmentation mostly reduces overfitting** (E3 vs E2): test accuracy is
  similar (−0.5 points), but without augmentation the gap between training and
  validation accuracy grows from 0.5 to 9.9 points.
- **Learning rate is the most sensitive hyperparameter** (E4 vs E2): 1e-4
  instead of 1e-5 gives +3.2 points; 1e-5 was too small to adapt the backbone
  within 20 epochs. Its validation curve is noisier, as expected with a larger lr.
- **The bigger model is not the best choice here** (E5 vs E2): EfficientNetB0
  has the best validation loss and is the most robust to noise and blur
  (below), but on the test set it is behind E4 while being ~1.8× larger and
  ~1.6× slower. E4 was therefore chosen for the app.

### Final model (E4) per class

| Class | Precision | Recall | F1 |
|---|---|---|---|
| cardboard | 1.000 | 0.967 | 0.983 |
| glass | 0.944 | 0.893 | 0.918 |
| metal | 0.846 | 0.887 | 0.866 |
| paper | 0.924 | 0.955 | 0.939 |
| plastic | 0.880 | 0.917 | 0.898 |
| trash | 0.778 | 0.667 | 0.718 |

![Confusion matrix](results/experiments/e4_finetune_lr1e-4/confusion_matrix.png)
![Training curves](results/experiments/e4_finetune_lr1e-4/training_curves.png)

### Error analysis
34 of 379 test images are misclassified ([`results/error_analysis/`](results/error_analysis)).

![Misclassified](results/error_analysis/misclassified_grid.png)

Patterns visible in the mistakes:
- **Shiny / reflective surfaces → "metal"**: foil-like plastic wrappers, glass
  jars with metal lids and glossy snack bags are predicted as metal.
- **Transparent materials (glass ↔ plastic)**: clear glass jars and clear plastic
  look alike without texture cues (glass → plastic 4×, glass → metal 4×).
- **"trash" is a mixed class**: it contains multi-material packaging (snack
  bags, pouches, wrappers) that genuinely looks like plastic or metal, and it
  has the fewest examples. It has the lowest F1 (0.72).
- **Some labels are debatable**, e.g. a crumpled aluminium-like wrapper labelled
  plastic, which limits the accuracy any model can reach on this dataset.
- **Confidence is informative**: 81% of test images get confidence ≥ 0.9 and
  those are 97.1% correct, while low-confidence predictions are much less
  reliable. The app therefore says "Not sure" below 60% confidence.

### Robustness (simulated real-world conditions, test set)

| Condition | Baseline | E1 | **E4 (app)** | E5 |
|---|---|---|---|---|
| clean | 53.8% | 82.6% | 91.0% | 88.7% |
| dark (×0.5) | 34.3% | 78.6% | 86.8% | 86.0% |
| bright (+60) | 46.2% | 81.5% | 88.9% | 87.9% |
| blur (7×7) | 39.1% | 63.3% | 75.2% | 79.7% |
| gaussian noise (σ=25) | 26.1% | 54.1% | 51.7% | 69.1% |
| low resolution (56 px) | 44.3% | 69.7% | 78.6% | 81.8% |
| rotated 90° | 54.1% | 82.6% | 88.9% | 89.7% |
| cluttered background | 33.5% | 70.5% | 76.0% | 77.3% |

![Robustness](results/robustness.png)

The model handles lighting and rotation well, but accuracy drops with
**sensor noise** (−39 points), **blur** and **cluttered backgrounds** (−15
points). TrashNet only contains single objects on a white background, so
real-world photos will score lower than the test set. EfficientNetB0 is more
robust to noise and blur, which is a trade-off to consider if the app is used
with low-quality cameras.

### Computational cost of the deployed model
- Training: 12 min on a 4-vCPU CPU (a few minutes on a GPU)
- Size: 8.9 MB as ONNX (web), 2.27M parameters
- Inference: ~160 ms per image on CPU in Python; in the browser it runs locally
  with WebAssembly, so the server cost is zero and it scales to any number of
  users (it is just a static website).

## 5. Project structure

```
sortify/
├── data/
│   ├── dataset-resized.zip     # TrashNet images (included)
│   └── splits/                 # train/val/test CSVs (created by prepare_data.py)
├── sortify/                    # Python package
│   ├── config.py               # paths + hyperparameters
│   ├── data.py                 # extraction, splitting, tf.data pipeline, augmentation
│   └── model.py                # MobileNetV2 transfer-learning model
├── prepare_data.py             # step 1: extract + split
├── train.py                    # step 2: train one experiment (--exp NAME)
├── evaluate.py                 # step 3: test metrics, confusion matrix, inference time
├── run_all_experiments.sh      # runs every experiment + comparison
├── compare_experiments.py      # comparison table + charts
├── analyze_errors.py           # misclassified images, confusion pairs, confidence
├── robustness.py               # accuracy under blur/noise/lighting/background changes
├── export_onnx.py              # pick a model for the app + export to ONNX
├── predict.py                  # classify your own images from the command line
├── models/sortify.keras        # deployed model (E4, included)
├── results/                    # all metrics, tables and plots
├── docs/user_testing.md        # user testing plan + templates
└── web/                        # static web demo (deploy this folder to Vercel)
    ├── index.html, app.js, style.css
    └── model/sortify.onnx, labels.json
```

## 6. How to run

### Locally (CPU or GPU)
```bash
git clone https://github.com/Supigazapi/sortify.git
cd sortify
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python prepare_data.py                          # extract dataset + make splits
python predict.py my_photo.jpg                  # use the included trained model

# reproduce the experiments
python train.py --exp e4_finetune_lr1e-4        # ~12 min on a CPU, a few min on a GPU
python evaluate.py --exp e4_finetune_lr1e-4
./run_all_experiments.sh                        # all 6 experiments (~1.5 h on CPU)
python analyze_errors.py --exp e4_finetune_lr1e-4
python robustness.py --exp e4_finetune_lr1e-4 --exp e5_efficientnetb0
python export_onnx.py --exp e4_finetune_lr1e-4  # updates models/ and web/model/
```
Experiment names are defined in `sortify/config.py`. Results can differ
slightly between machines (random initialisation, GPU vs CPU).

### Google Colab
Create a new notebook, set *Runtime → Change runtime type → GPU*, then run:
```python
!git clone https://github.com/Supigazapi/sortify.git
%cd sortify
!pip install -q tf2onnx onnxruntime
!python prepare_data.py
!python train.py --exp e4_finetune_lr1e-4
!python evaluate.py --exp e4_finetune_lr1e-4
```

### Web demo
Live at **https://sortify-xi-two.vercel.app**. The demo in `web/` is a plain
static site: the browser downloads the ~9 MB ONNX model once and classifies
images locally with [onnxruntime-web](https://onnxruntime.ai/docs/tutorials/web/).
No image or video ever leaves the device.

It has two modes:
- **Upload photo:** click, drag-and-drop or paste an image.
- **Live camera:** real-time classification of the camera feed (rear camera on
  phones). Only the region inside the on-screen 4:3 guide box is classified,
  matching the 4:3 TrashNet photos. The model runs at most every 150 ms, and the
  probabilities are smoothed with an exponential moving average over frames so
  the label doesn't flicker. Inference time per frame is shown on screen
  (about 50 ms on a laptop CPU in Chrome).

In both modes, predictions below 60% confidence are shown as "Not sure".
The camera needs HTTPS (Vercel provides it) or `localhost`.

Run it locally:
```bash
cd web
python -m http.server 8000     # then open http://localhost:8000
```

Deploy to Vercel:
1. Push this repo to GitHub.
2. On [vercel.com](https://vercel.com) → **Add New… → Project** → import the repo.
3. Set **Root Directory** to `web`, Framework Preset **Other**, no build command.
4. Click **Deploy**.

(Or with the CLI: `npm i -g vercel && cd web && vercel --prod`.)

## 7. Limitations and future work
- **Dataset bias:** TrashNet photos all have a plain white background, one
  object and similar lighting, taken by the dataset authors. Accuracy drops on
  cluttered backgrounds (76%) and noisy images (52%), so real-world accuracy
  will be lower than 91%. Collecting local, varied photos (or adding a dataset
  such as TACO) is the most important next step.
- **Small, mixed "trash" class:** fewest images and the most varied, so it is
  the hardest class (F1 0.72).
- **One object per photo:** the system classifies the whole image; several
  items need object detection.
- **Categories ≠ local bin rules:** the six material classes need to be mapped
  to the recycling rules of the place where the app is used.
- **Future work:** noise/blur augmentation (where EfficientNetB0 did better),
  longer and more stable baseline training, test-time augmentation, and
  user testing with real waste items (`docs/user_testing.md`).

## 8. References
- M. Yang and G. Thung, *Classification of Trash for Recyclability Status*, CS229 Project Report, Stanford, 2016.
- M. Sandler et al., *MobileNetV2: Inverted Residuals and Linear Bottlenecks*, CVPR 2018.
- [Keras transfer learning & fine-tuning guide](https://keras.io/guides/transfer_learning/)

## License
Code: MIT (see `LICENSE`). Dataset: TrashNet, MIT (see `data/TRASHNET_LICENSE`).
