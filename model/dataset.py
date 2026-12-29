from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .augment import augment_color_bgr
from .charset import encode_text


class OCRCTCDataset(Dataset):
    """Manifest-backed dataset for two-channel HUD OCR crops.

    Channel 0 is grayscale. Channel 1 is max(R, G, B), which preserves bright
    colored text (red/magenta/purple) when its grayscale luminance is close to
    the panel background. Each channel is resized to HxW and normalized with
    per-crop 2nd/98th percentile contrast scaling before being returned.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        data_root: str | Path,
        input_height: int = 32,
        input_width: int = 96,
        channels: int = 2,
        augment: bool = False,
        color_augment: bool = False,
    ) -> None:
        if channels not in (1, 2):
            raise ValueError("channels must be 1 or 2")
        self.manifest_path = Path(manifest_path)
        self.data_root = Path(data_root)
        self.input_height = int(input_height)
        self.input_width = int(input_width)
        self.channels = int(channels)
        self.augment = bool(augment)
        self.color_augment = bool(color_augment)
        self.rows = [
            json.loads(line)
            for line in self.manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not self.rows:
            raise ValueError(f"Empty dataset manifest: {manifest_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def _prepare_image(self, image_path: Path) -> np.ndarray:
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Unable to read crop: {image_path}")

        if self.augment:
            if self.color_augment and random.random() < 0.80:
                bgr = augment_color_bgr(bgr)
            if random.random() < 0.75:
                alpha = random.uniform(0.80, 1.25)
                beta = random.uniform(-18.0, 18.0)
                bgr = cv2.convertScaleAbs(bgr, alpha=alpha, beta=beta)
            if random.random() < 0.15:
                bgr = cv2.GaussianBlur(bgr, (3, 3), 0)
            if random.random() < 0.25:
                noise = np.random.normal(0.0, random.uniform(1.0, 4.0), bgr.shape)
                bgr = np.clip(bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        planes = [gray]
        if self.channels == 2:
            planes.append(bgr.max(axis=2))

        h, w = gray.shape[:2]
        new_w = max(1, min(self.input_width, round(w * self.input_height / h)))
        prepared: list[np.ndarray] = []
        for plane in planes:
            small = cv2.resize(
                plane,
                (new_w, self.input_height),
                interpolation=cv2.INTER_AREA if h > self.input_height else cv2.INTER_LINEAR,
            )
            if new_w < self.input_width:
                small = cv2.copyMakeBorder(
                    small,
                    0,
                    0,
                    0,
                    self.input_width - new_w,
                    cv2.BORDER_REPLICATE,
                )
            x = small.astype(np.float32) / 255.0
            lo, hi = np.percentile(x, 2), np.percentile(x, 98)
            normalized = np.clip((x - lo) / max(float(hi - lo), 0.1), 0.0, 1.0)
            if self.augment:
                dx = random.uniform(-2.0, 2.0)
                dy = random.uniform(-1.5, 1.5)
                matrix = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
                normalized = cv2.warpAffine(
                    normalized,
                    matrix,
                    (self.input_width, self.input_height),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
            prepared.append(normalized)
        return np.stack(prepared, axis=0).astype(np.float32)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        image = self._prepare_image(self.data_root / row["crop"])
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
