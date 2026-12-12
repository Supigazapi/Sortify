"""Central place for paths, shared settings and the experiment definitions.

Every experiment in the report is defined in EXPERIMENTS below, so it is easy
to see exactly what changed between runs (one variable at a time).
"""
from pathlib import Path

# ---- Paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATASET_ZIP = DATA_DIR / "dataset-resized.zip"
IMAGES_DIR = DATA_DIR / "images"          # extracted images: images/<class>/<file>.jpg
SPLITS_DIR = DATA_DIR / "splits"          # train.csv / val.csv / test.csv
RESULTS_DIR = ROOT / "results"
EXPERIMENTS_DIR = RESULTS_DIR / "experiments"   # one folder per experiment
MODELS_DIR = ROOT / "models"
WEB_MODEL_DIR = ROOT / "web" / "model"

DEPLOY_MODEL_PATH = MODELS_DIR / "sortify.keras"   # the model chosen for the app
ONNX_PATH = WEB_MODEL_DIR / "sortify.onnx"

# ---- Classes (alphabetical, so label indices are stable) -------------------
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
NUM_CLASSES = len(CLASS_NAMES)

# ---- Shared settings -------------------------------------------------------
IMG_SIZE = 224          # ImageNet models were pretrained on 224x224 images
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
SEED = 42
BATCH_SIZE = 32
EARLY_STOP_PATIENCE = 6  # stop if val_loss hasn't improved for this many epochs
# (the from-scratch baseline uses 10: its validation loss is noisy in early epochs)

# ---- Experiments -----------------------------------------------------------
# Each experiment changes ONE thing compared with the experiment it is compared to.
#   arch           : "simple_cnn" | "mobilenetv2" | "efficientnetb0"
#   head_epochs    : stage 1 epochs (for simple_cnn: the only stage, all layers train)
#   head_lr        : stage 1 learning rate
#   fine_tune_epochs / fine_tune_lr : stage 2 (unfreeze top of pretrained backbone)
#   unfreeze_frac  : fraction of backbone layers (from the top) unfrozen in stage 2
#   augment        : use data augmentation on training images
#   dropout        : dropout rate before the final Dense layer
_TRANSFER = dict(arch="mobilenetv2", head_epochs=10, head_lr=1e-3,
                 fine_tune_epochs=20, fine_tune_lr=1e-5, unfreeze_frac=0.35,
                 augment=True, dropout=0.3)

EXPERIMENTS = {
    "baseline_cnn": dict(
        description="Baseline: small CNN trained from scratch",
        variable="-",
        arch="simple_cnn", head_epochs=40, head_lr=1e-3,
        fine_tune_epochs=0, fine_tune_lr=None, unfreeze_frac=0.0,
        augment=True, dropout=0.4, patience=10),
    "e1_frozen": dict(
        _TRANSFER, fine_tune_epochs=0,
        description="MobileNetV2 pretrained, backbone frozen (feature extraction)",
        variable="Transfer learning (vs. baseline)"),
    "e2_finetune": dict(
        _TRANSFER,
        description="MobileNetV2 pretrained + fine-tuning top 35% (lr 1e-5)",
        variable="Fine-tuning (vs. E1)"),
    "e3_no_augment": dict(
        _TRANSFER, augment=False,
        description="Same as E2 but without data augmentation",
        variable="Data augmentation (vs. E2)"),
    "e4_finetune_lr1e-4": dict(
        _TRANSFER, fine_tune_lr=1e-4,
        description="Same as E2 but fine-tuning lr 1e-4",
        variable="Learning rate (vs. E2)"),
    "e5_efficientnetb0": dict(
        _TRANSFER, arch="efficientnetb0",
        description="EfficientNetB0 pretrained + fine-tuning top 35% (lr 1e-5)",
        variable="Architecture (vs. E2)"),
}
