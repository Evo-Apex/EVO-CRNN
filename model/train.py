from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from .charset import CHARSET, NUM_CLASSES
from .crnn import CRNN
from .dataset import OCRCTCDataset, ctc_collate_fn
from .metrics import compute_metrics, greedy_decode_logits, levenshtein_distance


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_loader(
    manifest: Path,
    data_root: Path,
    batch_size: int,
    num_workers: int,
    input_height: int,
    input_width: int,
    channels: int,
    augment: bool,
    color_augment: bool,
    shuffle: bool,
    pin_memory: bool,
) -> DataLoader:
    dataset = OCRCTCDataset(
        manifest_path=manifest,
        data_root=data_root,
        input_height=input_height,
        input_width=input_width,
        channels=channels,
        augment=augment,
        color_augment=color_augment,
    )
    kwargs = {}
    if num_workers > 0:
        kwargs.update(
            persistent_workers=True,
            prefetch_factor=2,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=ctc_collate_fn,
        pin_memory=pin_memory,
        drop_last=False,
        **kwargs,
    )


def train_epoch(
    model: CRNN,
    loader: DataLoader,
    optimizer: AdamW,
    ctc_loss: nn.CTCLoss,
    device: torch.device,
    use_amp: bool,
) -> float:
    model.train()
    total_loss = 0.0
    total_items = 0
    amp_enabled = use_amp and device.type == "cuda"

    for batch in loader:
        images = batch["images"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)
        target_lengths = batch["target_lengths"].to(device, non_blocking=True)
        batch_size = images.shape[0]

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=amp_enabled,
        ):
            logits = model(images)
        logits = logits.float()
        log_probs = F.log_softmax(logits, dim=2)
        input_lengths = torch.full(
            (batch_size,), logits.shape[0], dtype=torch.long, device=device
        )
        loss = ctc_loss(log_probs, targets, input_lengths, target_lengths)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite CTC loss: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += float(loss.detach().cpu()) * batch_size
        total_items += batch_size
    return total_loss / max(total_items, 1)


@torch.no_grad()
def evaluate(
    model: CRNN,
    loader: DataLoader,
    ctc_loss: nn.CTCLoss,
    device: torch.device,
    use_amp: bool,
    collect_predictions: bool = False,
) -> tuple[dict, list[dict]]:
    model.eval()
    total_loss = 0.0
    total_items = 0
    references: list[str] = []
    hypotheses: list[str] = []
    fields: list[str] = []
    predictions: list[dict] = []
    amp_enabled = use_amp and device.type == "cuda"

    for batch in loader:
        images = batch["images"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)
        target_lengths = batch["target_lengths"].to(device, non_blocking=True)
        batch_size = images.shape[0]

        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=amp_enabled,
        ):
            logits = model(images)
        logits = logits.float()
        log_probs = F.log_softmax(logits, dim=2)
        input_lengths = torch.full(
            (batch_size,), logits.shape[0], dtype=torch.long, device=device
        )
        loss = ctc_loss(log_probs, targets, input_lengths, target_lengths)
        decoded = greedy_decode_logits(logits)

        references.extend(batch["texts"])
        hypotheses.extend(decoded)
        fields.extend(batch["fields"])
        total_loss += float(loss.detach().cpu()) * batch_size
        total_items += batch_size

        if collect_predictions:
            for i in range(batch_size):
                ref = batch["texts"][i]
                hyp = decoded[i]
                predictions.append(
                    {
                        "id": batch["ids"][i],
                        "field": batch["fields"][i],
                        "crop": batch["crops"][i],
                        "reference": ref,
                        "prediction": hyp,
                        "exact": ref == hyp,
                        "edit_distance": levenshtein_distance(ref, hyp),
                    }
                )

    metrics = compute_metrics(references, hypotheses, fields)
    metrics["loss"] = total_loss / max(total_items, 1)
    return metrics, predictions


def make_scheduler(
    optimizer: AdamW,
    epochs: int,
    warmup_epochs: int,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    def factor(epoch: int) -> float:
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=factor)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train small CRNN + CTC on HUD OCR crops")
    parser.add_argument("--data-dir", type=Path, default=Path("out/hud_ocr_crops"))
    parser.add_argument("--splits-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/crnn_ctc"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--input-height", type=int, default=32)
    parser.add_argument("--input-width", type=int, default=96)
    parser.add_argument("--channels", type=int, choices=(1, 2), default=2)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--color-augment", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but torch.cuda.is_available() is false")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data_dir = args.data_dir.expanduser().resolve()
    splits_dir = (args.splits_dir or (data_dir / "splits")).expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    pin_memory = device.type == "cuda"
    train_loader = build_loader(
        splits_dir / "train.jsonl",
        data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        input_height=args.input_height,
        input_width=args.input_width,
        channels=args.channels,
        augment=True,
        color_augment=args.color_augment,
        shuffle=True,
        pin_memory=pin_memory,
    )
    val_loader = build_loader(
        splits_dir / "val.jsonl",
        data_dir,
        batch_size=args.batch_size,
        num_workers=max(1, args.num_workers // 2),
        input_height=args.input_height,
        input_width=args.input_width,
        channels=args.channels,
        augment=False,
        color_augment=False,
        shuffle=False,
        pin_memory=pin_memory,
    )
    test_loader = build_loader(
        splits_dir / "test.jsonl",
        data_dir,
        batch_size=args.batch_size,
        num_workers=max(1, args.num_workers // 2),
        input_height=args.input_height,
        input_width=args.input_width,
        channels=args.channels,
        augment=False,
        color_augment=False,
        shuffle=False,
        pin_memory=pin_memory,
    )

    model = CRNN(
        num_classes=NUM_CLASSES,
        in_channels=args.channels,
        rnn_hidden=args.hidden_size,
        dropout=args.dropout,
    ).to(device)
    param_count = count_parameters(model)
    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True, reduction="mean")
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = make_scheduler(optimizer, args.epochs, args.warmup_epochs)

    start_epoch = 1
    best_val_exact = -1.0
    best_val_loss = float("inf")
    stale_epochs = 0
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_val_exact = float(checkpoint.get("best_val_exact", -1.0))
        best_val_loss = float(checkpoint.get("best_val_loss", float("inf")))
        stale_epochs = int(checkpoint.get("stale_epochs", 0))

    run_config = {
        "data_dir": str(data_dir),
        "splits_dir": str(splits_dir),
        "output_dir": str(output_dir),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "charset": CHARSET,
        "num_classes": NUM_CLASSES,
        "parameters": param_count,
        "input_channels": args.channels,
        "input_height": args.input_height,
        "input_width": args.input_width,
        "cnn_channels": list(model.channels),
        "hidden_size": args.hidden_size,
        "dropout": args.dropout,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "amp": not args.no_amp,
        "color_augment": args.color_augment,
        "seed": args.seed,
    }
    (output_dir / "config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(run_config, ensure_ascii=False, indent=2), flush=True)

    history: list[dict] = []
    metrics_path = output_dir / "metrics.jsonl"
    use_amp = not args.no_amp
    started = time.perf_counter()

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_started = time.perf_counter()
        train_loss = train_epoch(
            model, train_loader, optimizer, ctc_loss, device, use_amp
        )
        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        val_metrics, _ = evaluate(model, val_loader, ctc_loss, device, use_amp)
        epoch_metrics = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": train_loss,
            "val": val_metrics,
            "epoch_seconds": round(time.perf_counter() - epoch_started, 3),
        }
        history.append(epoch_metrics)
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(epoch_metrics, ensure_ascii=False) + "\n")

        val_exact = float(val_metrics["exact_rate"])
        val_loss = float(val_metrics["loss"])
        improved = (
            val_exact > best_val_exact + 1e-9
            or (
                abs(val_exact - best_val_exact) <= 1e-9
                and val_loss < best_val_loss - 1e-9
            )
        )
        if improved:
            best_val_exact = val_exact
            best_val_loss = val_loss
            stale_epochs = 0
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_exact": best_val_exact,
                "best_val_loss": best_val_loss,
                "stale_epochs": stale_epochs,
                "charset": CHARSET,
                "num_classes": NUM_CLASSES,
                "input_channels": args.channels,
                "input_height": args.input_height,
                "input_width": args.input_width,
                "cnn_channels": list(model.channels),
                "hidden_size": args.hidden_size,
                "dropout": args.dropout,
                "model_kwargs": {
                    "num_classes": NUM_CLASSES,
                    "in_channels": args.channels,
                    "channels": list(model.channels),
                    "rnn_hidden": args.hidden_size,
                    "dropout": args.dropout,
                },
            }
            torch.save(checkpoint, output_dir / "best.pt")
        else:
            stale_epochs += 1
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_exact": best_val_exact,
                "best_val_loss": best_val_loss,
                "stale_epochs": stale_epochs,
                "charset": CHARSET,
                "num_classes": NUM_CLASSES,
                "input_channels": args.channels,
                "input_height": args.input_height,
                "input_width": args.input_width,
                "cnn_channels": list(model.channels),
                "hidden_size": args.hidden_size,
                "dropout": args.dropout,
                "model_kwargs": {
                    "num_classes": NUM_CLASSES,
                    "in_channels": args.channels,
                    "channels": list(model.channels),
                    "rnn_hidden": args.hidden_size,
                    "dropout": args.dropout,
                },
            }
            torch.save(checkpoint, output_dir / "last.pt")

        print(
            f"epoch {epoch:03d}/{args.epochs} "
            f"train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_exact={val_exact:.4f} "
            f"val_cer={val_metrics['cer']:.4f} "
            f"lr={current_lr:.2e} time={epoch_metrics['epoch_seconds']:.2f}s",
            flush=True,
        )
        if stale_epochs >= args.patience:
            print(f"early stopping after {stale_epochs} stale epochs", flush=True)
            break

    best_checkpoint = torch.load(output_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    best_epoch = int(best_checkpoint["epoch"])
    test_metrics, test_predictions = evaluate(
        model, test_loader, ctc_loss, device, use_amp, collect_predictions=True
    )
    with (output_dir / "test_predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row in test_predictions:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "best_epoch": best_epoch,
        "best_val_exact": best_val_exact,
        "best_val_loss": best_val_loss,
        "test": test_metrics,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "parameters": param_count,
        "device": str(device),
        "best_checkpoint": str(output_dir / "best.pt"),
        "test_predictions": str(output_dir / "test_predictions.jsonl"),
    }
    (output_dir / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
