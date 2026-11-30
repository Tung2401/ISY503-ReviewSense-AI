"""Train and validate regularised TextCNN V3; deliberately never load the held-out test split."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import re
import subprocess
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from src.common.data_loader import load_train_val
from src.common.metrics import evaluate_predictions
from src.common.utils import get_device, set_seed
from .model import TextCNN
from .preprocessing import build_vocab, make_dataset

ROOT = Path(__file__).resolve().parents[4]
HISTORY_FIELDS = ["epoch", "train_loss", "val_loss", "train_accuracy",
                  "val_accuracy", "val_macro_f1", "val_roc_auc", "seconds"]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def run_epoch(model, loader, criterion, device, optimizer=None, threshold=.5):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    scores = []
    with torch.set_grad_enabled(training):
        for ids, labels in loader:
            ids, labels = ids.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(ids)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite training/validation loss")
            if training:
                loss.backward()
                optimizer.step()
            probs = logits.detach().sigmoid()
            total_loss += loss.item() * labels.numel()
            correct += ((probs >= threshold) == labels.bool()).sum().item()
            count += labels.numel()
            if not training:
                scores.extend(probs.cpu().tolist())
    return total_loss / count, correct / count, np.asarray(scores)


def validation_metrics(model, loader, criterion, device, frame, threshold):
    loss, _, scores = run_epoch(model, loader, criterion, device, threshold=threshold)
    metrics = evaluate_predictions(
        frame["label"].to_numpy(), (scores >= threshold).astype(int), scores,
        categories=frame["category"].tolist(),
    )
    return loss, metrics


def save_figures(history, metrics, out):
    epochs = [row["epoch"] for row in history]
    fig, ax = plt.subplots()
    ax.plot(epochs, [row["train_loss"] for row in history], label="Train")
    ax.plot(epochs, [row["val_loss"] for row in history], label="Validation")
    ax.set(xlabel="Epoch", ylabel="BCE loss", title="TextCNN V3 learning curves")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "loss_curve.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots()
    for key, label in [("train_accuracy", "Train accuracy"),
                       ("val_accuracy", "Validation accuracy"),
                       ("val_macro_f1", "Validation macro F1")]:
        ax.plot(epochs, [row[key] for row in history], label=label)
    ax.set(xlabel="Epoch", ylabel="Score", ylim=(0, 1.02), title="TextCNN V3 performance")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "performance_curve.png", dpi=160)
    plt.close(fig)

    matrix = np.asarray(metrics["confusion_matrix"])
    fig, ax = plt.subplots()
    ax.imshow(matrix, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Negative", "Positive"],
           yticklabels=["Negative", "Positive"], xlabel="Predicted",
           ylabel="Actual", title="Validation confusion matrix")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().with_name("config.yaml"))
    parser.add_argument("--run", default="v3")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch cap, e.g. smoke run")
    args = parser.parse_args()
    if not re.fullmatch(r"v3(?:[-_][A-Za-z0-9][A-Za-z0-9_-]*)?", args.run):
        parser.error("Use v3 or a v3-prefixed run name (e.g. v3-smoke); V1 and V2 are protected")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if (args.threads < 1 or cfg["epochs"] < 1 or cfg["patience"] < 1
            or cfg["batch_size"] < 1 or cfg["max_length"] < max(cfg["kernel_sizes"])
            or min(cfg["kernel_sizes"]) < 1 or not 0 <= cfg["dropout"] < 1
            or not 0 < cfg["threshold"] < 1 or cfg["learning_rate"] <= 0
            or not 0 <= cfg["embedding_dropout"] < 1 or cfg["weight_decay"] < 0
            or cfg["optimizer"] != "AdamW" or cfg["pooling"] != "max_mean"):
        parser.error("Invalid training configuration")
    torch.set_num_threads(args.threads)
    set_seed(cfg["seed"])
    device = get_device(args.device)

    out = ROOT / "results/textcnn" / args.run
    artifacts = ROOT / "artifacts/textcnn" / args.run
    if any(folder.exists() and any(p.name != "README.md" for p in folder.iterdir())
           for folder in (out, artifacts)):
        parser.error("Run already exists; choose a new --run name to preserve results")
    train, val = load_train_val()
    vocab = build_vocab(train["review_text"], cfg["vocab_size"])
    train_set = make_dataset(train, vocab, cfg["max_length"])
    val_set = make_dataset(val, vocab, cfg["max_length"])
    generator = torch.Generator().manual_seed(cfg["seed"])
    train_loader = DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=True,
                              generator=generator, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=cfg["batch_size"], shuffle=False,
                            num_workers=0)
    model = TextCNN(len(vocab), cfg["embedding_dim"], cfg["kernel_sizes"],
                    cfg["filters"], cfg["dropout"], cfg["embedding_dropout"]).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                                  weight_decay=cfg["weight_decay"])

    out.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    manifest = hashlib.sha256((ROOT / "data/processed/split_manifest.csv").read_bytes()).hexdigest()
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                           cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    metadata = dict(cfg, model="textcnn", version="v3", run=args.run, device=str(device),
                    cpu_threads=args.threads, actual_vocab_size=len(vocab),
                    trainable_parameters=sum(p.numel() for p in model.parameters()),
                    dataset_manifest_sha256=manifest, git_commit=revision,
                    python=platform.python_version(),
                    package_versions={p: importlib.metadata.version(p) for p in
                        ("torch", "numpy", "pandas", "scikit-learn", "PyYAML", "matplotlib")})
    write_json(out / "config.json", metadata)
    write_json(artifacts / "config.json", metadata)
    write_json(artifacts / "vocab.json", vocab)
    checkpoint = artifacts / "best_model.pt"

    print(f"TextCNN {args.run} | {device} | train={len(train)} val={len(val)} "
          f"| vocab={len(vocab)} | parameters={metadata['trainable_parameters']}", flush=True)
    best_f1, best_epoch, stale, history = -1.0, 0, 0, []
    start = perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        t = perf_counter()
        train_loss, train_acc, _ = run_epoch(
            model, train_loader, criterion, device, optimizer, cfg["threshold"])
        val_loss, metrics = validation_metrics(
            model, val_loader, criterion, device, val, cfg["threshold"])
        row = dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss,
                   train_accuracy=train_acc, val_accuracy=metrics["accuracy"],
                   val_macro_f1=metrics["macro_f1"], val_roc_auc=metrics["roc_auc"],
                   seconds=perf_counter() - t)
        history.append(row)
        with (out / "training_history.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
            writer.writeheader()
            writer.writerows(history)
        improved = metrics["macro_f1"] > best_f1
        if improved:
            best_f1, best_epoch, stale = metrics["macro_f1"], epoch, 0
            torch.save(model.state_dict(), checkpoint)
        else:
            stale += 1
        print(f"Epoch {epoch:02d}/{cfg['epochs']} | train loss {train_loss:.4f} "
              f"| val loss {val_loss:.4f} | val acc {metrics['accuracy']:.4f} "
              f"| val F1 {metrics['macro_f1']:.4f} | {row['seconds']:.1f}s"
              f"{' | best checkpoint' if improved else ''}", flush=True)
        if stale >= cfg["patience"]:
            print("Early stopping: validation macro F1 did not improve.", flush=True)
            break

    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    val_loss, metrics = validation_metrics(
        model, val_loader, criterion, device, val, cfg["threshold"])
    report = dict(model="textcnn", version="v3", run=args.run, split="validation",
                  dataset_manifest_sha256=manifest, best_epoch=best_epoch,
                  epochs_completed=len(history), val_loss=val_loss,
                  training_seconds=perf_counter() - start, metrics=metrics)
    write_json(out / "metrics.json", report)
    save_figures(history, metrics, out)
    print(f"Best epoch: {best_epoch} | val accuracy: {metrics['accuracy']:.4f} "
          f"| val macro F1: {metrics['macro_f1']:.4f}", flush=True)
    print(f"Results: {out}\nCheckpoint: {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
