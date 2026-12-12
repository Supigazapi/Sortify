# Experiment comparison (test set, 379 images)

| experiment | changed_variable | test_accuracy | macro_f1 | trash_f1 | train_val_gap_at_best | epochs_run | train_time_min | params_M | model_size_MB | inference_ms_cpu |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline_cnn | - | 0.5383 | 0.5061 | 0.2787 | 0.1133 | 21 | 21.2 | 0.98 | 11.9 | 27.5 |
| e1_frozen | Transfer learning (vs. baseline) | 0.8259 | 0.7811 | 0.4286 | -0.0339 | 10 | 3.3 | 2.27 | 9.7 | 142.0 |
| e2_finetune | Fine-tuning (vs. E1) | 0.8786 | 0.8452 | 0.5946 | 0.0053 | 20 | 7.8 | 2.27 | 24.7 | 144.1 |
| e3_no_augment | Data augmentation (vs. E2) | 0.8734 | 0.8392 | 0.5789 | 0.0991 | 22 | 6.4 | 2.27 | 24.7 | 138.0 |
| e4_finetune_lr1e-4 | Learning rate (vs. E2) | 0.9103 | 0.887 | 0.7179 | 0.0198 | 28 | 12.0 | 2.27 | 24.7 | 160.0 |
| e5_efficientnetb0 | Architecture (vs. E2) | 0.8865 | 0.8469 | 0.5641 | 0.0379 | 30 | 17.0 | 4.06 | 43.4 | 261.4 |

Training time and inference time were measured on a 4-vCPU machine without GPU.
