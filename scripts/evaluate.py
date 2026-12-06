"""Evaluate a trained model once on the held-out test angles."""

import argparse
import json
import resource
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.coil100 import Coil100Dataset
from src.evaluation.metrics import classification_metrics
from src.models.architectures import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="custom_cnn")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--history")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test = pd.read_csv("data/splits/test.csv")
    loader = DataLoader(Coil100Dataset(test), batch_size=64, num_workers=0)
    model = build_model(args.model).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state.get("model", state))
    model.eval()
    truth, pred, angles, top5 = [], [], [], []
    elapsed = samples = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        for images, labels, batch_angles in loader:
            started = time.perf_counter()
            logits = model(images.to(device))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed += time.perf_counter() - started
            samples += len(labels)
            top5_idx = logits.topk(5, dim=1).indices.cpu()
            top5.extend(
                [
                    int(label in choices)
                    for label, choices in zip(labels.tolist(), top5_idx.tolist())
                ]
            )
            pred.extend(logits.argmax(1).cpu().tolist())
            truth.extend(labels.tolist())
            angles.extend(batch_angles.tolist())
    metrics = classification_metrics(truth, pred, angles, top5)
    metrics["parameters"] = sum(p.numel() for p in model.parameters())
    metrics["checkpoint_size_bytes"] = Path(args.checkpoint).stat().st_size
    metrics["inference_seconds_total"] = elapsed
    metrics["inference_ms_per_image"] = 1000 * elapsed / max(samples, 1)
    metrics["peak_cuda_memory_bytes"] = (
        torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    )
    metrics["peak_process_memory_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    history_path = (
        Path(args.history) if args.history else Path("checkpoints") / args.model / "history.json"
    )
    metrics["history_path"] = str(history_path) if history_path.exists() else None
    metrics["training_time_seconds"] = (
        sum(row["epoch_seconds"] for row in json.loads(history_path.read_text()))
        if history_path.exists()
        else None
    )
    Path("reports/metrics").mkdir(parents=True, exist_ok=True)
    Path(f"reports/metrics/{args.model}_test.json").write_text(json.dumps(metrics, indent=2))
    predictions = test.copy()
    predictions["y_true"] = truth
    predictions["y_pred"] = pred
    predictions["correct"] = predictions.y_true == predictions.y_pred
    predictions.to_csv(f"reports/metrics/{args.model}_predictions.csv", index=False)
    print(
        json.dumps(
            {k: metrics[k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
