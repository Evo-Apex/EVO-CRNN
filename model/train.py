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
from torch.utils.data import DataLoader, WeightedRandomSampler

from .charset import CHARSET, NUM_CLASSES, num_classes_for_charset, resolve_charset
from .conv_ctc import ConvCTC
from .conv_ctc_v2 import ConvCTCv2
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


def build_model_arch(
    arch: str,
    in_channels: int,
    hidden_size: int,
    dropout: float,
    num_classes: int = NUM_CLASSES,
    use_border_stem: bool = False,
    stem_channels: int = 4,
) -> nn.Module:
    if arch == "crnn":
        return CRNN(
            num_classes=num_classes,
            in_channels=in_channels,
            rnn_hidden=hidden_size,
            dropout=dropout,
        )
    if arch == "conv_ctc":
        return ConvCTC(
            num_classes=num_classes,
            in_channels=in_channels,
            dropout=dropout,
        )
    if arch == "conv_ctc_v2":
        return ConvCTCv2(
            num_classes=num_classes,
            in_channels=in_channels,
            dropout=dropout,
            use_border_stem=use_border_stem,
            stem_channels=stem_channels,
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
    charset: str = CHARSET,
    balance_domains: bool = False,
    neg_ratio: float = 0.0,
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
        charset=charset,
        neg_ratio=neg_ratio,
    )
    kwargs: dict = {}
    if num_workers > 0:
        kwargs.update(
            persistent_workers=True,
            prefetch_factor=2,
        )
    sampler = None
    if balance_domains and shuffle:
        doms = [str(r.get("domain") or "hud_top") for r in dataset.rows]
        pos_counts: dict[str, int] = {}
        for d in doms:
            if d != "real_neg":
                pos_counts[d] = pos_counts.get(d, 0) + 1
        if len(pos_counts) > 1 or ("real_neg" in doms and pos_counts):
            max_c = max(pos_counts.values()) if pos_counts else 1
            # 仅对正样本稀有域做温和开方重加权 真实负样本保持自然权重 1.0 防稀释正样本
            dom_w = {d: min(5.0, math.sqrt(max_c / max(c, 1))) for d, c in pos_counts.items()}
            dom_w["real_neg"] = 1.0
            sample_weights = torch.tensor([dom_w.get(d, 1.0) for d in doms], dtype=torch.double)
            sampler = WeightedRandomSampler(sample_weights, num_samples=len(doms), replacement=True)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(shuffle and sampler is None),
        sampler=sampler,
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
    valid_loss_weight: float = 0.0,
    focal_gamma: float = 0.0,
    loss_clamp: float = 0.0,
) -> float:
    model.train()
    total_loss = 0.0
    total_items = 0
    amp_enabled = use_amp and device.type == "cuda"
    has_valid_head = hasattr(model, "valid_head") and valid_loss_weight > 0.0
    ctc_per_sample = nn.CTCLoss(blank=0, zero_infinity=True, reduction="none")

    for batch in loader:
        images = batch["images"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)
        target_lengths = batch["target_lengths"].to(device, non_blocking=True)
        valid_labels = batch["valid_labels"].to(device, non_blocking=True)
        ctc_masks = batch["ctc_masks"].to(device, non_blocking=True)
        batch_size = images.shape[0]

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=amp_enabled,
        ):
            if has_valid_head:
                logits, valid_logits = model(images, return_valid=True)
            else:
                logits = model(images)
                valid_logits = None
        logits = logits.float()
        log_probs = F.log_softmax(logits, dim=2)
        input_lengths = torch.full(
            (batch_size,), logits.shape[0], dtype=torch.long, device=device
        )
        # Support Option B negative/transition crops cleanly:
        # - Positive crops (target_length > 0, ctc_mask = 1): standard CTCLoss
        # - Pure empty/glare negatives (target_length == 0, ctc_mask = 1): all-<blank> NLL
        # - Clipped/faded transition negatives (ctc_mask = 0): CTC masked off so prototypes stay pure
        pos_sel = (target_lengths > 0) & (ctc_masks > 0.5)
        blank_sel = (target_lengths == 0) & (ctc_masks > 0.5)
        ctc_terms: list[torch.Tensor] = []
        if pos_sel.any():
            # Rebuild packed targets for selected positive items
            if pos_sel.all():
                pos_losses = ctc_per_sample(log_probs, targets, input_lengths, target_lengths)
                if loss_clamp > 0.0:
                    pos_losses = pos_losses.clamp(max=loss_clamp)
                if focal_gamma > 0.0:
                    fw = torch.clamp(1.0 - torch.exp(-pos_losses.detach()), min=1e-4).pow(focal_gamma)
                    pos_losses = fw * pos_losses
                ctc_terms.append(pos_losses.sum())
            else:
                offset = 0
                sel_targets = []
                sel_idx = []
                tl_cpu = target_lengths.detach().cpu().tolist()
                ps_cpu = pos_sel.detach().cpu().tolist()
                for bi, (tl, keep) in enumerate(zip(tl_cpu, ps_cpu)):
                    if keep:
                        sel_targets.append(targets[offset : offset + tl])
                        sel_idx.append(bi)
                    offset += tl
                idx_t = torch.tensor(sel_idx, dtype=torch.long, device=device)
                packed_t = torch.cat(sel_targets, dim=0)
                pos_losses = ctc_per_sample(
                    log_probs[:, idx_t, :],
                    packed_t,
                    input_lengths[idx_t],
                    target_lengths[idx_t],
                )
                if loss_clamp > 0.0:
                    pos_losses = pos_losses.clamp(max=loss_clamp)
                if focal_gamma > 0.0:
                    fw = torch.clamp(1.0 - torch.exp(-pos_losses.detach()), min=1e-4).pow(focal_gamma)
                    pos_losses = fw * pos_losses
                ctc_terms.append(pos_losses.sum())
        if blank_sel.any():
            # Exact CTC loss for empty target "" is -sum_t log P(blank_t)
            blank_nll = -log_probs[:, blank_sel, 0].sum(dim=0)
            if loss_clamp > 0.0:
                blank_nll = blank_nll.clamp(max=loss_clamp)
            ctc_terms.append(blank_nll.sum())

        n_ctc = float(pos_sel.sum().item() + blank_sel.sum().item())
        if ctc_terms and n_ctc > 0:
            loss_ctc = sum(ctc_terms) / n_ctc
        else:
            loss_ctc = logits.sum() * 0.0

        loss = loss_ctc
        if valid_logits is not None:
            loss_valid = F.binary_cross_entropy_with_logits(valid_logits.float(), valid_labels)
            loss = loss + valid_loss_weight * loss_valid

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss: {loss.item()}")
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
    charset: str = CHARSET,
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
        decoded = greedy_decode_logits(logits, charset=charset)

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
    parser.add_argument("--arch", choices=("crnn", "conv_ctc", "conv_ctc_v2"), default="crnn")
    parser.add_argument("--charset", default="v1", help="Charset preset ('v1', 'v2') or custom alphabet string")
    parser.add_argument("--use-border-stem", action="store_true", help="Enable in-graph 3ch BorderChromaStem (conv_ctc_v2)")
    parser.add_argument("--stem-channels", type=int, default=4, help="Output channels of BorderChromaStem")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--min-epochs", type=int, default=0, help="Disable early stopping before this epoch (0=auto 65%% of epochs)")
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--focal-gamma", type=float, default=0.0, help="Optional Focal-CTC exponent for Round-2 hard-example refinement (e.g. 0.5)")
    parser.add_argument("--loss-clamp", type=float, default=0.0, help="Optional per-sample CTC loss clamp to guard against noisy labels (e.g. 4.5)")
    parser.add_argument("--input-height", type=int, default=32)
    parser.add_argument("--input-width", type=int, default=96)
    parser.add_argument("--channels", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--input-mode", choices=INPUT_MODES, default=None)
    parser.add_argument("--extra-train-manifest", type=Path, action="append", default=None)
    parser.add_argument("--extra-train-root", type=Path, default=None)
    parser.add_argument("--real-neg-manifest", type=Path, action="append", default=None, help="Real non-digit negative manifest(s) strictly from train split")
    parser.add_argument("--hard-manifest", type=Path, action="append", default=None, help="Hard-example manifest(s) oversampled during training")
    parser.add_argument("--hard-repeat", type=int, default=4, help="Repeat factor for hard-example mining manifests")
    parser.add_argument("--neg-ratio", type=float, default=0.0, help="Option B synthetic empty/clipped negative crop ratio")
    parser.add_argument("--valid-loss-weight", type=float, default=0.25, help="BCE weight for auxiliary valid_crop head")
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--ema-decay", type=float, default=0.0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--color-augment", action="store_true")
    parser.add_argument("--glare-augment", action="store_true")
    parser.add_argument("--cache-images", action="store_true")
    parser.add_argument("--balance-domains", action="store_true", help="Gentle sqrt domain balancing for multi-screen V2 training")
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
    charset = resolve_charset(args.charset)
    num_classes = num_classes_for_charset(charset)

    data_dir = args.data_dir.expanduser().resolve()
    splits_dir = (args.splits_dir or (data_dir / "splits")).expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    extra_train: list[tuple[Path, Path]] = []
    for raw_extra in args.extra_train_manifest or ():
        extra_manifest = raw_extra.expanduser().resolve()
        extra_root = (
            args.extra_train_root.expanduser().resolve()
            if args.extra_train_root is not None
            else extra_manifest.parent
        )
        extra_train.append((extra_manifest, extra_root))
    for raw_neg in args.real_neg_manifest or ():
        neg_manifest = raw_neg.expanduser().resolve()
        n_rows = [
            json.loads(line)
            for line in neg_manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for r in n_rows:
            if str(r.get("split", "")).lower() in ("val", "test"):
                raise ValueError(f"Leakage guard: val/test row found in real-neg manifest {neg_manifest}")
        extra_train.append((neg_manifest, neg_manifest.parent))
    for raw_hard in args.hard_manifest or ():
        hard_manifest = raw_hard.expanduser().resolve()
        # Honor per-row `hard_weight` (1..5) if present in hard-book JSONL; fallback to --hard-repeat
        h_rows = [
            json.loads(line)
            for line in hard_manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for r in h_rows:
            if str(r.get("split", "")).lower() in ("val", "test"):
                raise ValueError(f"Leakage guard: val/test row found in hard manifest {hard_manifest}")
        if h_rows and any("hard_weight" in r for r in h_rows):
            expanded_path = output_dir / f"_expanded_{hard_manifest.name}"
            with expanded_path.open("w", encoding="utf-8") as hf:
                for r in h_rows:
                    rep = max(1, min(6, int(r.get("hard_weight", args.hard_repeat))))
                    for _ in range(rep):
                        hf.write(json.dumps(r, ensure_ascii=False) + "\n")
            extra_train.append((expanded_path, hard_manifest.parent))
        else:
            for _ in range(max(1, int(args.hard_repeat))):
                extra_train.append((hard_manifest, hard_manifest.parent))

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
        charset=charset,
        balance_domains=args.balance_domains,
        neg_ratio=args.neg_ratio,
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
        charset=charset,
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
        charset=charset,
    )

    if args.arch == "conv_ctc_v2" and int(args.input_height) != 32:
        raise ValueError(f"conv_ctc_v2 requires input_height==32, got {args.input_height}")
    model = build_model_arch(
        args.arch,
        channels,
        args.hidden_size,
        args.dropout,
        num_classes=num_classes,
        use_border_stem=args.use_border_stem,
        stem_channels=args.stem_channels,
    ).to(device)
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
        src_state = init_ckpt["model_state_dict"]
        dst_state = model.state_dict()
        compatible = {}
        for k, v in src_state.items():
            if k in dst_state and dst_state[k].shape == v.shape:
                compatible[k] = v
            elif k in dst_state and k.startswith("classifier.") and v.shape[0] < dst_state[k].shape[0]:
                # Transfer shared prefix class weights when expanding charset (e.g. v1 14 -> v2 16).
                merged = dst_state[k].clone()
                merged[: v.shape[0]] = v
                compatible[k] = merged
        model.load_state_dict(compatible, strict=False)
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
        "charset": charset,
        "num_classes": num_classes,
        "parameters": param_count,
        "input_mode": input_mode,
        "input_channels": channels,
        "input_height": args.input_height,
        "input_width": args.input_width,
        "train_samples": len(train_loader.dataset),
        "val_samples": len(val_loader.dataset),
        "test_samples": len(test_loader.dataset),
        "extra_train_manifest": [str(p) for p in args.extra_train_manifest] if args.extra_train_manifest else None,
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
            "num_classes": num_classes,
            "in_channels": channels,
            "channels": list(model.channels),
            "dropout": args.dropout,
        }
        if args.arch == "crnn":
            model_kwargs["rnn_hidden"] = args.hidden_size
        elif args.arch == "conv_ctc_v2":
            model_kwargs["use_border_stem"] = bool(args.use_border_stem)
            model_kwargs["stem_channels"] = int(args.stem_channels)
        return {
            "epoch": epoch_num,
            "arch": args.arch,
            "model_state_dict": eval_module.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_exact": best_val_exact,
            "best_val_loss": best_val_loss,
            "stale_epochs": stale_epochs,
            "charset": charset,
            "num_classes": num_classes,
            "input_mode": input_mode,
            "input_channels": channels,
            "input_height": args.input_height,
            "input_width": args.input_width,
            "cnn_channels": list(model.channels),
            "hidden_size": int(getattr(model, "rnn_hidden", 0)),
            "dropout": args.dropout,
            "model_kwargs": model_kwargs,
        }

    min_epochs = int(args.min_epochs) if args.min_epochs > 0 else (int(0.65 * args.epochs) if args.epochs >= 25 else 0)
    best_val_score = -1e9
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
            valid_loss_weight=args.valid_loss_weight if args.arch == "conv_ctc_v2" else 0.0,
            focal_gamma=float(args.focal_gamma),
            loss_clamp=float(args.loss_clamp),
        )
        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        eval_target = ema_model if ema_model is not None else model
        val_metrics, _ = evaluate(eval_target, val_loader, ctc_loss, device, use_amp, charset=charset)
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
        # Continuous composite score: breaks +-1 sample discrete ties cleanly toward lower val_loss
        val_score = val_exact - 0.15 * val_loss
        improved = val_score > best_val_score + 1e-7
        if improved:
            best_val_score = val_score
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
        if epoch >= min_epochs and stale_epochs >= args.patience:
            print(f"early stopping after {stale_epochs} stale epochs (min_epochs={min_epochs})", flush=True)
            break

    best_checkpoint = torch.load(output_dir / "best.pt", map_location=device, weights_only=False)
    eval_target = ema_model if ema_model is not None else model
    eval_target.load_state_dict(best_checkpoint["model_state_dict"])
    best_epoch = int(best_checkpoint["epoch"])
    test_metrics, test_predictions = evaluate(
        eval_target, test_loader, ctc_loss, device, use_amp, collect_predictions=True, charset=charset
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
