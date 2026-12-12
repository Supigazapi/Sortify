#!/usr/bin/env bash
# Train + evaluate every experiment, then build the comparison table.
# On a 4-core CPU this takes roughly 1.5-2 hours; on a Colab GPU ~15 minutes.
set -e
for exp in e2_finetune e1_frozen e3_no_augment e4_finetune_lr1e-4 baseline_cnn e5_efficientnetb0; do
  python train.py --exp "$exp"
  python evaluate.py --exp "$exp"
done
python compare_experiments.py || true
