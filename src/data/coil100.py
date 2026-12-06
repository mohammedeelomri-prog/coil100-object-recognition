"""COIL-100 filename parsing, deterministic angle splits, and PyTorch datasets."""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
from PIL import Image

NAME_RE = re.compile(r"^obj(?P<object>\d+)__(?P<angle>\d+)\.png$", re.IGNORECASE)
TEST_ANGLES = tuple(range(0, 360, 30))
VAL_ANGLES = tuple(range(5, 360, 30))


def index_dataset(root: str | Path) -> pd.DataFrame:
    """Return a validated index of all COIL-100 PNGs in *root*."""
    root = Path(root)
    rows = []
    for path in sorted(root.rglob("*.png")):
        match = NAME_RE.match(path.name)
        if match:
            obj, angle = int(match["object"]), int(match["angle"])
            rows.append(
                {"path": str(path.resolve()), "object_id": obj, "label": obj - 1, "angle": angle}
            )
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise FileNotFoundError(f"No COIL-100 files found under {root}")
    if frame["path"].duplicated().any() or frame.duplicated(["object_id", "angle"]).any():
        raise ValueError("Duplicate image or (object, angle) pair found")
    return frame


def split_by_angle(
    frame: pd.DataFrame,
    test_angles: Iterable[int] = TEST_ANGLES,
    validation_angles: Iterable[int] = VAL_ANGLES,
) -> tuple[pd.DataFrame, ...]:
    """Partition each object's rotations into disjoint train, validation, and test sets."""
    test_angles, validation_angles = set(test_angles), set(validation_angles)
    if test_angles & validation_angles:
        raise ValueError("Validation and test angles must not overlap")
    test = frame[frame.angle.isin(test_angles)].copy()
    val = frame[frame.angle.isin(validation_angles)].copy()
    train = frame[~frame.angle.isin(test_angles | validation_angles)].copy()
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


class Coil100Dataset:
    """Image dataset backed by a COIL-100 index DataFrame."""

    def __init__(
        self, frame: pd.DataFrame, image_size: int = 128, augmentation: bool = False
    ) -> None:
        import torch
        from torchvision import transforms

        self.frame = frame.reset_index(drop=True)
        ops = [transforms.Resize((image_size, image_size))]
        if augmentation:
            ops = [
                transforms.RandomResizedCrop(image_size, scale=(0.92, 1.0), ratio=(0.95, 1.05)),
                transforms.RandomAffine(degrees=8, translate=(0.04, 0.04)),
                transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
            ]
        ops += [transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)]
        if augmentation:
            ops += [
                transforms.Lambda(lambda x: x + torch.randn_like(x).mul_(0.015)),
                transforms.RandomErasing(p=0.15, scale=(0.02, 0.08), ratio=(0.3, 3.3)),
            ]
        self.transform = transforms.Compose(ops)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        with Image.open(row.path) as image:
            image = image.convert("RGB")
            tensor = self.transform(image)
        return tensor, int(row.label), int(row.angle)
