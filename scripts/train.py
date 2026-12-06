"""Train a configured architecture without consulting the test split."""

import argparse

import pandas as pd
import yaml
from torch.utils.data import DataLoader

from src.data.coil100 import Coil100Dataset
from src.models.architectures import build_model
from src.training.engine import train_model
from src.utils.reproducibility import get_device, seed_everything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="custom_cnn")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument(
        "--feature-extraction",
        action="store_true",
        help="Freeze the pretrained backbone and train only its classifier",
    )
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--max-val-batches", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as config_file:
        cfg = yaml.safe_load(config_file)
    data, train = cfg["data"], cfg["training"]
    seed_everything(train["seed"])
    device = get_device()
    tr = pd.read_csv(f"{data['splits_dir']}/train.csv")
    va = pd.read_csv(f"{data['splits_dir']}/validation.csv")
    if args.max_val_batches:
        # Keep a compact but class-stratified validation sample for quick mode.
        va = va.groupby("label", sort=True).head(1).reset_index(drop=True)
    train_dl = DataLoader(
        Coil100Dataset(tr, data["image_size"], data["augmentation"]),
        batch_size=data["batch_size"],
        shuffle=True,
        num_workers=data["num_workers"],
    )
    val_dl = DataLoader(
        Coil100Dataset(va, data["image_size"]),
        batch_size=data["batch_size"],
        num_workers=data["num_workers"],
    )
    model = build_model(
        args.model, pretrained=args.pretrained, freeze_backbone=args.feature_extraction
    )
    out = f"{train['output_dir']}/{args.model}"
    _, hist = train_model(
        model,
        train_dl,
        val_dl,
        device=device,
        epochs=args.epochs or train["epochs"],
        output_dir=out,
        lr=train["learning_rate"],
        weight_decay=train["weight_decay"],
        optimizer_name=train["optimizer"],
        patience=train["patience"],
        max_train_batches=args.max_train_batches,
        max_val_batches=args.max_val_batches,
        resume=args.resume,
    )
    print(
        f"device={device}; epochs={len(hist)}; best_val_accuracy={max(r['val_accuracy'] for r in hist):.4f}"
    )


if __name__ == "__main__":
    main()
