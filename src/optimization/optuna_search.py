"""Optuna search entry point; optimization uses validation data only."""

from __future__ import annotations

from pathlib import Path

import optuna
import pandas as pd
from torch.utils.data import DataLoader

from src.data.coil100 import Coil100Dataset
from src.models.architectures import build_model
from src.training.engine import train_model
from src.utils.reproducibility import get_device, seed_everything


def optimize(model_name: str, trials: int = 20, epochs: int = 8):
    """Search learning rate, weight decay, batch size, and optimizer on validation accuracy."""
    train_df = pd.read_csv("data/splits/train.csv")
    val_df = pd.read_csv("data/splits/validation.csv")
    device = get_device()

    def objective(trial):
        seed_everything(42)
        batch = trial.suggest_categorical("batch_size", [32, 64, 128])
        augmentation = trial.suggest_categorical("augmentation", [False, True])
        train_dl = DataLoader(
            Coil100Dataset(train_df, augmentation=augmentation),
            batch_size=batch,
            shuffle=True,
            num_workers=0,
        )
        val_dl = DataLoader(Coil100Dataset(val_df), batch_size=batch, num_workers=0)
        model_options = {}
        if model_name == "custom_cnn":
            model_options["dropout"] = trial.suggest_float("dropout", 0.1, 0.6)
        model = build_model(model_name, pretrained=False, **model_options)

        def report_epoch(row):
            trial.report(row["val_accuracy"], row["epoch"])
            if trial.should_prune():
                raise optuna.TrialPruned()

        _, history = train_model(
            model,
            train_dl,
            val_dl,
            device=device,
            epochs=epochs,
            output_dir=f"experiments/optuna/{trial.number}",
            lr=trial.suggest_float("lr", 1e-5, 5e-3, log=True),
            weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
            optimizer_name=trial.suggest_categorical("optimizer", ["adamw", "adam", "sgd"]),
            patience=3,
            epoch_callback=report_epoch,
        )
        score = max(row["val_accuracy"] for row in history)
        return score

    study = optuna.create_study(direction="maximize", pruner=optuna.pruners.MedianPruner())
    study.optimize(objective, n_trials=trials)
    Path("reports/metrics").mkdir(parents=True, exist_ok=True)
    study.trials_dataframe().to_csv("reports/metrics/optuna_trials.csv", index=False)
    return study.best_params, study.best_value
