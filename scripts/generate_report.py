"""Render a comparison table and plots from actual experiment metric files."""

import json
from pathlib import Path

import matplotlib
import pandas as pd
import seaborn as sns
from PIL import Image, ImageDraw
from sklearn.metrics import confusion_matrix

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    files = sorted(Path("reports/metrics").glob("*_test.json"))
    if not files:
        raise SystemExit(
            "No final test metrics found; run evaluation after selecting a model on validation data."
        )
    rows = []
    for path in files:
        data = json.loads(path.read_text())
        rows.append(
            {
                "Architecture": path.stem.removesuffix("_test"),
                "Accuracy": data["accuracy"],
                "Precision": data["precision_macro"],
                "Recall": data["recall_macro"],
                "F1-Score": data["f1_macro"],
                "Top-5 Accuracy": data.get("top5_accuracy"),
                "Parameters": data.get("parameters"),
                "Training Time (s)": data.get("training_time_seconds"),
                "Inference Time (ms/image)": data.get("inference_ms_per_image"),
                "Checkpoint Size (bytes)": data.get("checkpoint_size_bytes"),
            }
        )
    frame = pd.DataFrame(rows).sort_values("Accuracy", ascending=False)
    frame.to_csv("reports/metrics/model_comparison.csv", index=False)
    Path("reports/figures").mkdir(parents=True, exist_ok=True)
    frame.set_index("Architecture")[["Accuracy", "F1-Score"]].plot.bar(figsize=(10, 5))
    plt.ylabel("Score")
    plt.title("COIL-100 held-out test performance")
    plt.tight_layout()
    plt.savefig("reports/figures/model_comparison.png", dpi=150)
    plt.close()
    ax = frame.plot.scatter(x="Parameters", y="Accuracy", figsize=(7, 5))
    ax.set_xscale("log")
    ax.set_title("Accuracy versus parameter count")
    plt.tight_layout()
    plt.savefig("reports/figures/accuracy_vs_parameters.png", dpi=150)
    plt.close()
    if frame["Inference Time (ms/image)"].notna().any():
        ax = frame.plot.scatter(x="Inference Time (ms/image)", y="Accuracy", figsize=(7, 5))
        ax.set_title("Accuracy versus inference latency")
        plt.tight_layout()
        plt.savefig("reports/figures/accuracy_vs_inference_time.png", dpi=150)
        plt.close()
    angle_rows = []
    for path in files:
        data = json.loads(path.read_text())
        angle_rows.extend(
            {
                "Architecture": path.stem.removesuffix("_test"),
                "Angle": int(angle),
                "Accuracy": score,
            }
            for angle, score in data.get("accuracy_by_angle", {}).items()
        )
    if angle_rows:
        angles = pd.DataFrame(angle_rows).pivot(
            index="Angle", columns="Architecture", values="Accuracy"
        )
        angles.plot(marker="o", figsize=(11, 5))
        plt.ylabel("Accuracy")
        plt.tight_layout()
        plt.savefig("reports/figures/accuracy_by_angle.png", dpi=150)
        plt.close()
    for path in files:
        model_name = path.stem.removesuffix("_test")
        metrics = json.loads(path.read_text())
        history_path = (
            Path(metrics["history_path"])
            if metrics.get("history_path")
            else (Path("checkpoints") / model_name / "history.json")
        )
        if history_path.exists():
            history = pd.read_json(history_path)
            fig, axes = plt.subplots(1, 2, figsize=(11, 4))
            history.plot(x="epoch", y=["train_loss", "val_loss"], ax=axes[0])
            axes[0].set_title(f"Loss — {model_name}")
            history.plot(x="epoch", y=["train_accuracy", "val_accuracy"], ax=axes[1])
            axes[1].set_title(f"Accuracy — {model_name}")
            fig.tight_layout()
            fig.savefig(f"reports/figures/{model_name}_training_curves.png", dpi=150)
            plt.close(fig)
        predictions_path = Path("reports/metrics") / f"{model_name}_predictions.csv"
        if predictions_path.exists():
            predictions = pd.read_csv(predictions_path)
            matrix = confusion_matrix(predictions.y_true, predictions.y_pred, labels=range(100))
            fig, ax = plt.subplots(figsize=(12, 10))
            sns.heatmap(matrix, cmap="mako", ax=ax)
            ax.set(title=f"Confusion matrix — {model_name}", xlabel="Prediction", ylabel="Truth")
            fig.tight_layout()
            fig.savefig(f"reports/figures/{model_name}_confusion_matrix.png", dpi=150)
            plt.close(fig)
            for correct in (True, False):
                examples = predictions[predictions.correct == correct].head(8)
                if examples.empty:
                    continue
                canvas = Image.new("RGB", (4 * 220, 2 * 175), "white")
                draw = ImageDraw.Draw(canvas)
                for idx, row in enumerate(examples.itertuples()):
                    image = Image.open(row.path).convert("RGB").resize((190, 130))
                    x, y = (idx % 4) * 220, (idx // 4) * 175
                    canvas.paste(image, (x, y))
                    draw.text(
                        (x, y + 132), f"true {row.y_true + 1} / pred {row.y_pred + 1}", fill="black"
                    )
                kind = "correct" if correct else "errors"
                canvas.save(f"reports/figures/{model_name}_{kind}.png")
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
