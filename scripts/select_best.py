"""Choose the best available checkpoint by validation accuracy only."""

import json
from pathlib import Path


def main():
    records = []
    for history_path in sorted(Path("checkpoints").glob("*/history.json")):
        history = json.loads(history_path.read_text())
        if not history:
            continue
        best = max(history, key=lambda row: row["val_accuracy"])
        records.append(
            {
                "architecture": history_path.parent.name,
                "best_val_accuracy": best["val_accuracy"],
                "best_epoch": best["epoch"],
                "checkpoint": str(history_path.parent / "best.pt"),
            }
        )
    if not records:
        raise SystemExit("No validation histories found; train at least one architecture first.")
    records.sort(key=lambda item: item["best_val_accuracy"], reverse=True)
    Path("reports/metrics").mkdir(parents=True, exist_ok=True)
    Path("reports/metrics/validation_selection.json").write_text(json.dumps(records, indent=2))
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
