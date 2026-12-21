"""
FreshLens AI — dataset integrity check.

The training crash ("Unknown image file format. One of JPEG, PNG, GIF, BMP
required.") means at least one file under data/raw/Unified_Dataset is not a
file tf.image.decode_image can read — a non-image file with an image-like
name (Thumbs.db, desktop.ini, .ipynb_checkpoints), a genuinely corrupted
image, or an unsupported format (e.g. WEBP, TIFF, HEIC).

This script tries to decode every single file the exact same way train.py
does, and reports which ones fail — so you know precisely what to remove
before training.

Usage
-----
    python check_dataset.py                 # just report bad files
    python check_dataset.py --delete         # report AND delete the bad files
    python check_dataset.py --move-to quarantine/   # move bad files there instead of deleting
"""

import argparse
import shutil
from pathlib import Path

import tensorflow as tf

from src import config


def try_decode(path: Path) -> bool:
    """Return True if this file decodes cleanly, exactly like the training pipeline does."""
    try:
        raw = tf.io.read_file(str(path))
        image = tf.image.decode_image(raw, channels=3, expand_animations=False)
        # Force evaluation (decode_image can be lazy about raising errors otherwise)
        _ = image.shape
        if image.shape.rank != 3:
            return False
        return True
    except Exception:
        return False


def parse_args():
    parser = argparse.ArgumentParser(description="Find files that break the training pipeline.")
    parser.add_argument("--delete", action="store_true", help="Delete bad files after reporting them.")
    parser.add_argument("--move-to", default=None,
                         help="Instead of deleting, move bad files into this folder "
                              "(keeps <fruit>/<quality> subfolders so you can inspect them).")
    return parser.parse_args()


def main():
    args = parse_args()

    bad_files = []
    total = 0

    for fruit in config.SELECTED_FRUITS:
        for quality in ["fresh", "rotten"]:
            folder = config.DATASET_PATH / fruit / quality
            if not folder.exists():
                print(f"WARNING: folder not found, skipping: {folder}")
                continue

            for path in sorted(folder.iterdir()):
                if not path.is_file():
                    continue
                total += 1
                if not try_decode(path):
                    bad_files.append(path)

    print(f"\nChecked {total} files.")
    print(f"Bad files (won't decode): {len(bad_files)}")

    if not bad_files:
        print("Dataset is clean — training should run without this error.")
        return

    for p in bad_files:
        print(f"  BAD: {p}")

    if args.delete:
        for p in bad_files:
            p.unlink()
        print(f"\nDeleted {len(bad_files)} bad files.")
    elif args.move_to:
        dest_root = Path(args.move_to)
        for p in bad_files:
            rel = p.relative_to(config.DATASET_PATH)
            dest = dest_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(dest))
        print(f"\nMoved {len(bad_files)} bad files to {dest_root}/")
    else:
        print("\nNothing removed. Re-run with --delete or --move-to <folder> to clean them up.")


if __name__ == "__main__":
    main()