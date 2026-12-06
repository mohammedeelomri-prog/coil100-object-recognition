"""CLI for validation-only Optuna hyperparameter search."""

import argparse

from src.optimization.optuna_search import optimize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="custom_cnn")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    params, score = optimize(args.model, args.trials, args.epochs)
    print(f"best validation accuracy={score:.4f}; params={params}")


if __name__ == "__main__":
    main()
