from __future__ import annotations

import argparse
import copy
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
from .conv_ctc import ConvCTC
from .crnn import CRNN
from .dataset import OCRCTCDataset, ctc_collate_fn
from .metrics import compute_metrics, greedy_decode_logits, levenshtein_distance
from .preprocess_crop import INPUT_MODES, default_mode_for_channels, input_channels_for_mode


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model_arch(arch: str, in_channels: int, hidden_size: int, dropout: float) -> nn.Module:
    if arch == "crnn":
        return CRNN(
            num_classes=NUM_CLASSES,
            in_channels=in_channels,
            rnn_hidden=hidden_size,
            dropout=dropout,
        )
    if arch == "conv_ctc":
        return ConvCTC(
            num_classes=NUM_CLASSES,
            in_channels=in_channels,
            dropout=dropout,
        )
    raise ValueError(f"Unsupported arch={arch!r}")


def build_loader(
    manifest: Path,
    data_root: Path,
    batch_size: int,
    num_workers: int,
    input_height: int,
    input_width: int,
    channels: int,
    input_mode: str,
    augment: bool,
    color_augment: bool,
    glare_augment: bool,
    cache_images: bool,
    shuffle: bool,
    pin_memory: bool,
    extra_manifests: list[tuple[Path, Path]] | None = None,
) -> DataLoader:
    dataset = OCRCTCDataset(
        manifest_path=manifest,
        data_root=data_root,
        input_height=input_height,
        input_width=input_width,
        channels=channels,
        input_mode=input_mode,
        augment=augment,
        color_augment=color_augment,
        glare_augment=glare_augment,
        cache_images=cache_images,
        extra_manifests=extra_manifests,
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


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    for ema_p, p in zip(ema_model.parameters(), model.parameters()):
        ema_p.mul_(decay).add_(p, alpha=1.0 - decay)
    for ema_b, b in zip(ema_model.buffers(), model.buffers()):
        ema_b.copy_(b)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: AdamW,
    ctc_loss: nn.CTCLoss,
    device: torch.device,
    use_amp: bool,
    ema_model: nn.Module | None = None,
    ema_decay: float = 0.0,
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
        if ema_model is not None and ema_decay > 0.0:
            update_ema(ema_model, model, ema_decay)

        total_loss += float(loss.detach().cpu()) * batch_size
        total_items += batch_size
    return total_loss / max(total_items, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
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
    parser = argparse.ArgumentParser(description="Train compact CRNN or ConvCTC on HUD OCR crops")
    parser.add_argument("--data-dir", type=Path, default=Path("out/hud_ocr_crops"))
    parser.add_argument("--splits-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/crnn_ctc"))
    parser.add_argument("--arch", choices=("crnn", "conv_ctc"), default="crnn")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--input-height", type=int, default=32)
    parser.add_argument("--input-width", type=int, default=96)
    parser.add_argument("--channels", type=int, choices=(1, 2), default=2)
    parser.add_argument("--input-mode", choices=INPUT_MODES, default=None)
    parser.add_argument("--extra-train-manifest", type=Path, default=None)
    parser.add_argument("--extra-train-root", type=Path, default=None)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--ema-decay", type=float, default=0.0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--color-augment", action="store_true")
    parser.add_argument("--glare-augment", action="store_true")
    parser.add_argument("--cache-images", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--init-from", type=Path, default=None, help="Load model weights for incremental fine-tuning")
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

    input_mode = args.input_mode or default_mode_for_channels(args.channels)
    channels = input_channels_for_mode(input_mode)

    data_dir = args.data_dir.expanduser().resolve()
    splits_dir = (args.splits_dir or (data_dir / "splits")).expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    extra_train: list[tuple[Path, Path]] = []
    if args.extra_train_manifest is not None:
        extra_manifest = args.extra_train_manifest.expanduser().resolve()
        extra_root = (
            args.extra_train_root.expanduser().resolve()
            if args.extra_train_root is not None
            else extra_manifest.parent
        )
        extra_train.append((extra_manifest, extra_root))

    pin_memory = device.type == "cuda"
    eval_workers = max(1, args.num_workers // 2) if args.num_workers > 0 else 0
    train_loader = build_loader(
        splits_dir / "train.jsonl",
        data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        input_height=args.input_height,
        input_width=args.input_width,
        channels=channels,
        input_mode=input_mode,
        augment=True,
        color_augment=args.color_augment,
        glare_augment=args.glare_augment,
        cache_images=args.cache_images,
        shuffle=True,
        pin_memory=pin_memory,
        extra_manifests=extra_train,
    )
    val_loader = build_loader(
        splits_dir / "val.jsonl",
        data_dir,
        batch_size=args.batch_size,
        num_workers=eval_workers,
        input_height=args.input_height,
        input_width=args.input_width,
        channels=channels,
        input_mode=input_mode,
        augment=False,
        color_augment=False,
        glare_augment=False,
        cache_images=args.cache_images,
        shuffle=False,
        pin_memory=pin_memory,
    )
    test_loader = build_loader(
        splits_dir / "test.jsonl",
        data_dir,
        batch_size=args.batch_size,
        num_workers=eval_workers,
        input_height=args.input_height,
        input_width=args.input_width,
        channels=channels,
        input_mode=input_mode,
        augment=False,
        color_augment=False,
        glare_augment=False,
        cache_images=args.cache_images,
        shuffle=False,
        pin_memory=pin_memory,
    )

    model = build_model_arch(args.arch, channels, args.hidden_size, args.dropout).to(device)
    param_count = count_parameters(model)
    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True, reduction="mean")
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = make_scheduler(optimizer, args.epochs, args.warmup_epochs)

    start_epoch = 1
    best_val_exact = -1.0
    best_val_loss = float("inf")
    stale_epochs = 0
    if args.init_from is not None:
        init_ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        model.load_state_dict(init_ckpt["model_state_dict"])
    elif args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_val_exact = float(checkpoint.get("best_val_exact", -1.0))
        best_val_loss = float(checkpoint.get("best_val_loss", float("inf")))
        stale_epochs = int(checkpoint.get("stale_epochs", 0))

    ema_model: nn.Module | None = None
    if args.ema_decay > 0.0:
        ema_model = copy.deepcopy(model).to(device)
        ema_model.eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

    run_config = {
        "data_dir": str(data_dir),
        "splits_dir": str(splits_dir),
        "output_dir": str(output_dir),
        "arch": args.arch,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "charset": CHARSET,
        "num_classes": NUM_CLASSES,
        "parameters": param_count,
        "input_mode": input_mode,
        "input_channels": channels,
        "input_height": args.input_height,
        "input_width": args.input_width,
        "train_samples": len(train_loader.dataset),
        "val_samples": len(val_loader.dataset),
        "test_samples": len(test_loader.dataset),
        "extra_train_manifest": str(args.extra_train_manifest) if args.extra_train_manifest else None,
        "init_from": str(args.init_from) if args.init_from else None,
        "cnn_channels": list(model.channels),
        "hidden_size": int(getattr(model, "rnn_hidden", 0)),
        "dropout": args.dropout,
        "ema_decay": args.ema_decay,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "amp": not args.no_amp,
        "color_augment": args.color_augment,
        "glare_augment": args.glare_augment,
        "cache_images": args.cache_images,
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

    def build_ckpt_payload(epoch_num: int, eval_module: nn.Module) -> dict:
        model_kwargs = {
            "num_classes": NUM_CLASSES,
            "in_channels": channels,
            "channels": list(model.channels),
            "dropout": args.dropout,
        }
        if args.arch == "crnn":
            model_kwargs["rnn_hidden"] = args.hidden_size
        return {
            "epoch": epoch_num,
            "arch": args.arch,
            "model_state_dict": eval_module.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_exact": best_val_exact,
            "best_val_loss": best_val_loss,
            "stale_epochs": stale_epochs,
            "charset": CHARSET,
            "num_classes": NUM_CLASSES,
            "input_mode": input_mode,
            "input_channels": channels,
            "input_height": args.input_height,
            "input_width": args.input_width,
            "cnn_channels": list(model.channels),
            "hidden_size": int(getattr(model, "rnn_hidden", 0)),
            "dropout": args.dropout,
            "model_kwargs": model_kwargs,
        }

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_started = time.perf_counter()
        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            ctc_loss,
            device,
            use_amp,
            ema_model=ema_model,
            ema_decay=args.ema_decay,
        )
        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        eval_target = ema_model if ema_model is not None else model
        val_metrics, _ = evaluate(eval_target, val_loader, ctc_loss, device, use_amp)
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
            torch.save(build_ckpt_payload(epoch, eval_target), output_dir / "best.pt")
        else:
            stale_epochs += 1
            torch.save(build_ckpt_payload(epoch, eval_target), output_dir / "last.pt")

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
    eval_target = ema_model if ema_model is not None else model
    eval_target.load_state_dict(best_checkpoint["model_state_dict"])
    best_epoch = int(best_checkpoint["epoch"])
    test_metrics, test_predictions = evaluate(
        eval_target, test_loader, ctc_loss, device, use_amp, collect_predictions=True
    )
    with (output_dir / "test_predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row in test_predictions:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "arch": args.arch,
        "input_mode": input_mode,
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
