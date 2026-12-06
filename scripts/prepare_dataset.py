"""Validate COIL-100 images and create deterministic angle-based manifests."""

import argparse
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from src.data.coil100 import TEST_ANGLES, VAL_ANGLES, index_dataset, split_by_angle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root")
    parser.add_argument("--output", default="data/splits")
    args = parser.parse_args()
    root = args.root or ("coil-100/coil-100" if Path("coil-100/coil-100").exists() else "data/raw")
    frame = index_dataset(root)
    corrupt = []
    for path in frame.path:
        try:
            with Image.open(path) as img:
                img.verify()
        except (OSError, UnidentifiedImageError):
            corrupt.append(path)
    if corrupt:
        raise RuntimeError(f"Found {len(corrupt)} corrupt images: {corrupt[:5]}")
    if frame.object_id.nunique() != 100 or len(frame) != 7200:
        raise RuntimeError(
            f"Expected 7,200 images and 100 objects, got {len(frame)} / {frame.object_id.nunique()}"
        )
    expected_angles = set(range(0, 360, 5))
    for object_id, images in frame.groupby("object_id"):
        if len(images) != 72 or set(images.angle) != expected_angles:
            raise RuntimeError(
                f"Object {object_id} does not have the expected 72 distinct rotations"
            )
    for path in frame.path:
        with Image.open(path) as img:
            if img.size != (128, 128):
                raise RuntimeError(f"Unexpected image dimensions in {path}: {img.size}")
    train, val, test = split_by_angle(frame, TEST_ANGLES, VAL_ANGLES)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    # train_pool records the required 60/12 development/test split; train.csv
    # removes the angle-stratified validation subset before any optimizer sees it.
    development_pool = frame[~frame.angle.isin(TEST_ANGLES)].reset_index(drop=True)
    development_pool.to_csv(out / "train_pool.csv", index=False)
    for name, part in (("train", train), ("validation", val), ("test", test)):
        part.to_csv(out / f"{name}.csv", index=False)
    print(
        f"Verified {len(frame)} images. train={len(train)} validation={len(val)} test={len(test)}"
    )


if __name__ == "__main__":
    main()
