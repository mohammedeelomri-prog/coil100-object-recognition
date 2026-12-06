"""Run the configured quick, standard, or full model set serially."""

import argparse
import subprocess
import sys

import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["quick", "standard", "full"], default="quick")
    args = parser.parse_args()
    with open("configs/training.yaml", encoding="utf-8") as config_file:
        mode = yaml.safe_load(config_file)["modes"][args.mode]
    for name in mode["models"]:
        command = [sys.executable, "scripts/train.py", "--model", name]
        command.extend(["--epochs", str(mode["epochs"])])
        if mode.get("max_train_batches"):
            command.extend(["--max-train-batches", str(mode["max_train_batches"])])
        if mode.get("max_val_batches"):
            command.extend(["--max-val-batches", str(mode["max_val_batches"])])
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
