"""Step 1: extract TrashNet and create reproducible train/val/test splits.

Usage:  python prepare_data.py
"""
from sortify.data import extract_dataset, make_splits

if __name__ == "__main__":
    extract_dataset()
    make_splits()
