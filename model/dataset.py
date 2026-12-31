from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .augment import (
    augment_color_bgr,
    augment_glare_bgr,
    augment_readable_hard_bgr,
    make_synthetic_negative_bgr,
)
from .charset import CHARSET, encode_text, resolve_charset
from .preprocess_crop import (
    crop_bgr_to_tensor,
    default_mode_for_channels,
    input_channels_for_mode,
)


class OCRCTCDataset(Dataset):
    """Manifest-backed dataset for 1-channel or 2-channel HUD OCR crops."""

    def __init__(
        self,
        manifest_path: str | Path,
        data_root: str | Path,
        input_height: int = 32,
        input_width: int = 96,
        channels: int = 2,
        input_mode: str | None = None,
        augment: bool = False,
        color_augment: bool = False,
        glare_augment: bool = False,
        cache_images: bool = False,
        extra_manifests: list[tuple[str | Path, str | Path]] | None = None,
        charset: str = CHARSET,
        neg_ratio: float = 0.0,
        return_clean_view: bool = False,
    ) -> None:
        resolved_mode = input_mode or default_mode_for_channels(channels)
        resolved_channels = input_channels_for_mode(resolved_mode)
        if input_mode is not None and channels != resolved_channels:
            channels = resolved_channels
        self.manifest_path = Path(manifest_path)
        self.data_root = Path(data_root)
        self.input_height = int(input_height)
        self.input_width = int(input_width)
        self.input_mode = resolved_mode
        self.channels = int(channels)
        self.charset = resolve_charset(charset)
        self.neg_ratio = float(max(0.0, min(0.4, neg_ratio)))
        self.augment = bool(augment)
        self.color_augment = bool(color_augment)
        self.glare_augment = bool(glare_augment)
        self.return_clean_view = bool(return_clean_view)

        entries: list[tuple[dict, Path]] = []
        primary_rows = [
            json.loads(line)
            for line in self.manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        entries.extend((row, self.data_root) for row in primary_rows)
        for extra_manifest, extra_root in extra_manifests or ():
            extra_path = Path(extra_manifest)
            extra_base = Path(extra_root)
            extra_rows = [
                json.loads(line)
                for line in extra_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            entries.extend((row, extra_base) for row in extra_rows)

        if not entries:
            raise ValueError(f"Empty dataset manifest: {manifest_path}")
        self.entries = entries
        self.rows = [row for row, _ in entries]
        self._cached_bgr: list[np.ndarray] | None = None
        if cache_images:
            cached: list[np.ndarray] = []
            for row, base_root in entries:
                crop_path = Path(row["crop"])
                img_path = crop_path if crop_path.is_absolute() else (base_root / crop_path)
                bgr = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise FileNotFoundError(f"Unable to read crop: {img_path}")
                cached.append(bgr)
            self._cached_bgr = cached

    def __len__(self) -> int:
        return len(self.entries)

    def _prepare_bgr(
        self,
        bgr: np.ndarray,
        *,
        shift_xy: tuple[float, float] | None = None,
    ) -> np.ndarray:
        if self.augment:
            if self.color_augment and random.random() < 0.80:
                bgr = augment_color_bgr(bgr)
            if self.glare_augment and random.random() < 0.22:
                bgr = augment_glare_bgr(bgr)
            if random.random() < 0.75:
                alpha = random.uniform(0.80, 1.25)
                beta = random.uniform(-18.0, 18.0)
                bgr = cv2.convertScaleAbs(bgr, alpha=alpha, beta=beta)
            if random.random() < 0.15:
                bgr = cv2.GaussianBlur(bgr, (3, 3), 0)
            if random.random() < 0.25:
                noise = np.random.normal(0.0, random.uniform(1.0, 4.0), bgr.shape)
                bgr = np.clip(bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        return crop_bgr_to_tensor(
            bgr,
            height=self.input_height,
            width=self.input_width,
            input_mode=self.input_mode,
            augment_shift=(self.augment and shift_xy is None),
            shift_xy=shift_xy,
        )

    def __getitem__(self, index: int) -> dict:
        row, base_root = self.entries[index]
        if self._cached_bgr is not None:
            bgr = self._cached_bgr[index]
        else:
            crop_path = Path(row["crop"])
            img_path = crop_path if crop_path.is_absolute() else (base_root / crop_path)
            bgr = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Unable to read crop: {img_path}")

        valid_label = float(row.get("valid_label", 1.0))
        ctc_mask = float(row.get("ctc_mask", 1.0))
        text = str(row.get("text", ""))
        is_real_neg = (valid_label < 0.5) or (text == "")
        if is_real_neg:
            # 真实非数字负样本保持空串与原始标签 不触发正样本扰动与二次覆盖
            valid_label = 0.0
            text = ""
        elif self.augment and self.neg_ratio > 0.0 and random.random() < self.neg_ratio:
            valid_label = 0.0
            if random.random() < 0.72:
                # 空栏炫光与暗水印负样本监督全空白加合法概率零
                bgr = make_synthetic_negative_bgr(bgr, "empty")
                text = ""
                ctc_mask = 1.0
            else:
                # 严重截断过渡负样本仅监督合法概率零 屏蔽 CTC 保护字符原型
                bgr = make_synthetic_negative_bgr(bgr, "clipped")
                text = ""
                ctc_mask = 0.0
        elif self.augment and random.random() < 0.18:
            # 淡字与左边框可读难例保持正样本监督
            bgr = augment_readable_hard_bgr(bgr)

        if self.return_clean_view:
            # 共享同一亚像素平移矩阵 确保纯净教师视图与色盲退化学生视图逐时间步严格对齐
            shared_shift = (
                (random.uniform(-2.0, 2.0), random.uniform(-1.5, 1.5))
                if self.augment
                else (0.0, 0.0)
            )
            clean_image = crop_bgr_to_tensor(
                bgr,
                height=self.input_height,
                width=self.input_width,
                input_mode=self.input_mode,
                augment_shift=False,
                shift_xy=shared_shift,
            )
            image = self._prepare_bgr(bgr, shift_xy=shared_shift)
        else:
            clean_image = None
            image = self._prepare_bgr(bgr)
        target = torch.tensor(encode_text(text, self.charset) if text else [], dtype=torch.long)
        sample = {
            "image": torch.from_numpy(image),
            "target": target,
            "target_length": int(target.numel()),
            "valid_label": valid_label,
            "ctc_mask": ctc_mask,
            "text": text,
            "id": row["id"],
            "field": row["field"],
            "crop": row["crop"],
        }
        if clean_image is not None:
            sample["clean_image"] = torch.from_numpy(clean_image)
        return sample


def ctc_collate_fn(batch: list[dict]) -> dict:
    images = torch.stack([item["image"] for item in batch], dim=0)
    non_empty = [item["target"] for item in batch if item["target"].numel() > 0]
    targets = torch.cat(non_empty, dim=0) if non_empty else torch.zeros((0,), dtype=torch.long)
    target_lengths = torch.tensor(
        [item["target_length"] for item in batch], dtype=torch.long
    )
    valid_labels = torch.tensor(
        [item.get("valid_label", 1.0) for item in batch], dtype=torch.float32
    )
    ctc_masks = torch.tensor(
        [item.get("ctc_mask", 1.0) for item in batch], dtype=torch.float32
    )
    out = {
        "images": images,
        "targets": targets,
        "target_lengths": target_lengths,
        "valid_labels": valid_labels,
        "ctc_masks": ctc_masks,
        "texts": [item["text"] for item in batch],
        "ids": [item["id"] for item in batch],
        "fields": [item["field"] for item in batch],
        "crops": [item["crop"] for item in batch],
    }
    if "clean_image" in batch[0]:
        out["clean_images"] = torch.stack([item["clean_image"] for item in batch], dim=0)
    return out
