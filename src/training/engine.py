"""Generic training loop with validation, early stopping, and checkpoints."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from torch import nn


def train_model(
    model,
    train_loader,
    val_loader,
    *,
    device,
    epochs: int,
    output_dir: str | Path,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    optimizer_name: str = "adamw",
    patience: int = 7,
    max_train_batches: int | None = None,
    max_val_batches: int | None = None,
    resume: bool = False,
    epoch_callback=None,
):
    """Train a model; select checkpoints solely by validation accuracy."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    if optimizer_name.lower() == "sgd":
        optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    elif optimizer_name.lower() == "adam":
        optimizer = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history, best, stale = [], -1.0, 0
    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(log_dir=str(output_dir / "tensorboard"))
    start_epoch = 0
    last_checkpoint = output_dir / "last.pt"
    if resume and last_checkpoint.exists():
        saved = torch.load(last_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start_epoch = saved["epoch"]
        best = saved["best_val_accuracy"]
        stale = saved["stale"]
        history = saved["history"]
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
    for epoch in range(start_epoch, epochs):
        started = time.perf_counter()
        model.train()
        loss_sum = correct = count = 0
        for step, (images, labels, *_) in enumerate(train_loader):
            if max_train_batches is not None and step >= max_train_batches:
                break
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            count += labels.size(0)
        train_loss, train_acc = loss_sum / max(count, 1), correct / max(count, 1)
        model.eval()
        val_loss_sum = val_correct = val_count = 0
        with torch.inference_mode():
            for val_step, (images, labels, *_) in enumerate(val_loader):
                if max_val_batches is not None and val_step >= max_val_batches:
                    break
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                loss = criterion(logits, labels)
                val_loss_sum += loss.item() * labels.size(0)
                val_correct += (logits.argmax(1) == labels).sum().item()
                val_count += labels.size(0)
        val_loss, val_acc = val_loss_sum / max(val_count, 1), val_correct / max(val_count, 1)
        scheduler.step(val_acc)
        row = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_accuracy": train_acc,
            "val_accuracy": val_acc,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "epoch_seconds": time.perf_counter() - started,
            "train_samples": count,
            "validation_samples": val_count,
        }
        history.append(row)
        writer.add_scalar("loss/train", train_loss, epoch + 1)
        writer.add_scalar("loss/validation", val_loss, epoch + 1)
        writer.add_scalar("accuracy/train", train_acc, epoch + 1)
        writer.add_scalar("accuracy/validation", val_acc, epoch + 1)
        writer.add_scalar("learning_rate", row["learning_rate"], epoch + 1)
        if val_acc > best:
            best, stale = val_acc, 0
            torch.save(
                {"model": model.state_dict(), "epoch": epoch + 1, "val_accuracy": val_acc},
                output_dir / "best.pt",
            )
        else:
            stale += 1
        (output_dir / "history.json").write_text(json.dumps(history, indent=2))
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch + 1,
                "best_val_accuracy": best,
                "stale": stale,
                "history": history,
            },
            last_checkpoint,
        )
        if stale >= patience:
            break
        if epoch_callback is not None:
            epoch_callback(row)
    writer.close()
    return model, history
