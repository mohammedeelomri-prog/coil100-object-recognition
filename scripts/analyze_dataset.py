"""Generate exploratory data analysis tables and plots for COIL-100."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image

from src.data.coil100 import index_dataset


def main():
    root = Path("coil-100/coil-100")
    if not root.exists():
        root = Path("data/raw")
    out = Path("reports/figures")
    out.mkdir(parents=True, exist_ok=True)
    frame = index_dataset(root)
    dims, means, broken, hashes = [], [], [], {}
    descriptors = []
    pixel_samples = []
    for row in frame.itertuples():
        try:
            with Image.open(row.path) as im:
                im = im.convert("RGB")
                dims.append(im.size)
                means.append(np.asarray(im).mean(axis=(0, 1)))
                descriptors.append(
                    (
                        row.object_id,
                        row.angle,
                        np.asarray(im.resize((12, 12)).convert("L"), dtype=np.float32).ravel(),
                    )
                )
                pixel_samples.append(np.asarray(im.resize((16, 16)), dtype=np.uint8).reshape(-1, 3))
                hashes.setdefault(im.tobytes(), []).append(row.path)
        except OSError:
            broken.append(row.path)
    frame["width"] = [w for w, h in dims]
    frame["height"] = [h for w, h in dims]
    frame["mean_r"] = [x[0] for x in means]
    frame["mean_g"] = [x[1] for x in means]
    frame["mean_b"] = [x[2] for x in means]
    (Path("reports/metrics")).mkdir(parents=True, exist_ok=True)
    summary = {
        "images": len(frame),
        "classes": frame.object_id.nunique(),
        "dimensions": sorted(set(dims)),
        "corrupt_images": len(broken),
        "exact_duplicate_groups": sum(len(v) > 1 for v in hashes.values()),
        "angles": sorted(frame.angle.unique().tolist()),
    }
    pd.Series(summary, dtype=object).to_json("reports/metrics/eda_summary.json", indent=2)
    frame.groupby("object_id").size().rename("images").to_csv("reports/metrics/class_counts.csv")
    # Average low-resolution grayscale descriptors over each object's views,
    # then compare objects by cosine similarity as a coarse visual diagnostic.
    object_vectors = np.stack(
        [np.mean([d[2] for d in descriptors if d[0] == obj], axis=0) for obj in range(1, 101)]
    )
    normalized = object_vectors / np.maximum(
        np.linalg.norm(object_vectors, axis=1, keepdims=True), 1e-8
    )
    similarities = normalized @ normalized.T
    pd.DataFrame(similarities, index=range(1, 101), columns=range(1, 101)).to_csv(
        "reports/metrics/object_visual_similarity.csv"
    )
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(14, 4))
    frame.groupby("object_id").size().plot.bar(ax=ax, color="#3973ac")
    ax.set(title="Images per object", xlabel="Object", ylabel="Images")
    fig.tight_layout()
    fig.savefig(out / "class_distribution.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4))
    frame.angle.value_counts().sort_index().plot.bar(ax=ax, color="#4d9970")
    ax.set(title="Rotation angle distribution", xlabel="Angle (degrees)", ylabel="Images")
    fig.tight_layout()
    fig.savefig(out / "angle_distribution.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(10, 10, figsize=(15, 15))
    for obj, ax in enumerate(axes.flat, start=1):
        path = frame[frame.object_id == obj].iloc[0].path
        ax.imshow(Image.open(path))
        ax.set_title(str(obj), fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "object_gallery.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 6, figsize=(16, 3))
    for ax, angle in zip(axes, range(0, 360, 60)):
        path = frame[(frame.object_id == 1) & (frame.angle == angle)].iloc[0].path
        ax.imshow(Image.open(path))
        ax.set_title(f"{angle}°")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "rotation_examples.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(frame[["mean_r", "mean_g", "mean_b"]], bins=30, ax=ax)
    ax.set(title="Distribution of per-image mean RGB values")
    fig.tight_layout()
    fig.savefig(out / "color_distribution.png", dpi=150)
    plt.close(fig)
    sampled_pixels = np.concatenate(pixel_samples, axis=0)
    fig, ax = plt.subplots(figsize=(9, 5))
    for channel, color in enumerate(("red", "green", "blue")):
        sns.histplot(
            sampled_pixels[:, channel],
            bins=32,
            stat="density",
            element="step",
            fill=False,
            label=color,
            ax=ax,
        )
    ax.set(
        title="Sampled pixel-value distribution by RGB channel",
        xlabel="Pixel intensity",
        ylabel="Density",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "pixel_color_distribution.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(similarities, cmap="mako", vmin=0, vmax=1, xticklabels=10, yticklabels=10, ax=ax)
    ax.set(
        title="Cosine similarity of per-object coarse grayscale descriptors",
        xlabel="Object ID",
        ylabel="Object ID",
    )
    fig.tight_layout()
    fig.savefig(out / "object_similarity.png", dpi=150)
    plt.close(fig)
    print(summary)


if __name__ == "__main__":
    main()
