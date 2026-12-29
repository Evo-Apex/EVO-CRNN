from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .augment import augment_color_bgr, augment_glare_bgr
from .charset import encode_text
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
        self.augment = bool(augment)
        self.color_augment = bool(color_augment)
        self.glare_augment = bool(glare_augment)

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
                img_path = base_root / row["crop"]
                bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise FileNotFoundError(f"Unable to read crop: {img_path}")
                cached.append(bgr)
            self._cached_bgr = cached

    def __len__(self) -> int:
        return len(self.entries)

    def _prepare_bgr(self, bgr: np.ndarray) -> np.ndarray:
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
            augment_shift=self.augment,
        )

    def __getitem__(self, index: int) -> dict:
        row, base_root = self.entries[index]
        if self._cached_bgr is not None:
            bgr = self._cached_bgr[index]
        else:
            img_path = base_root / row["crop"]
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Unable to read crop: {img_path}")
        image = self._prepare_bgr(bgr)
        target = torch.tensor(encode_text(row["text"]), dtype=torch.long)
        return {
            "image": torch.from_numpy(image),  # [C, H, W]
            "target": target,
            "target_length": int(target.numel()),
            "text": row["text"],
            "id": row["id"],
            "field": row["field"],
            "crop": row["crop"],
        }


def ctc_collate_fn(batch: list[dict]) -> dict:
    images = torch.stack([item["image"] for item in batch], dim=0)
    targets = torch.cat([item["target"] for item in batch], dim=0)
    target_lengths = torch.tensor(
        [item["target_length"] for item in batch], dtype=torch.long
    )
    return {
        "images": images,
        "targets": targets,
        "target_lengths": target_lengths,
        "texts": [item["text"] for item in batch],
        "ids": [item["id"] for item in batch],
        "fields": [item["field"] for item in batch],
        "crops": [item["crop"] for item in batch],
    }
