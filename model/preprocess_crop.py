from __future__ import annotations

import random

import cv2
import numpy as np

INPUT_MODES: tuple[str, ...] = (
    "2ch_orig",
    "2ch_aligned",
    "1ch_gray",
    "1ch_bg_dist",
    "1ch_bg_dist_zpad",
    "1ch_max_rgb",
    "1ch_pca",
    "1ch_pca_fast",
    "3ch_raw_zpad",
)


def input_channels_for_mode(input_mode: str) -> int:
    if input_mode not in INPUT_MODES:
        raise ValueError(f"Unsupported input_mode={input_mode!r}; expected one of {INPUT_MODES}")
    if input_mode.startswith("3ch_"):
        return 3
    return 2 if input_mode.startswith("2ch_") else 1


def default_mode_for_channels(channels: int) -> str:
    if channels == 3:
        return "3ch_raw_zpad"
    if channels == 2:
        return "2ch_aligned"
    if channels == 1:
        return "1ch_bg_dist_zpad"
    raise ValueError(f"Unsupported channels={channels}; expected 1, 2, or 3")


def _border_pixels_bgr(bgr: np.ndarray) -> np.ndarray:
    """Sample horizontal border strips plus left edge to estimate panel background color."""
    h, w = bgr.shape[:2]
    bh = min(2, max(1, h // 6))
    parts = [
        bgr[:bh, :, :].reshape(-1, 3),
        bgr[h - bh :, :, :].reshape(-1, 3),
    ]
    if w >= 4:
        parts.append(bgr[:, :1, :].reshape(-1, 3))
    return np.concatenate(parts, axis=0)


def _bg_color_dist_plane(bgr: np.ndarray) -> np.ndarray:
    """Compute per-pixel RMS color distance from robust border background BGR.

    Preserves high foreground contrast for equiluminant colored text (red/purple/blue
    in colorblind modes on gray panels), white text on red panels, and dark text on
    bright colored panels, while unifying polarity to bright-text-on-dark-background.
    """
    border = _border_pixels_bgr(bgr)
    bg = np.median(border, axis=0).astype(np.float32)  # [3]
    diff = bgr.astype(np.float32) - bg
    dist = np.sqrt(np.mean(diff * diff, axis=2))
    return np.clip(dist, 0.0, 255.0).astype(np.float32)


BG_DIST_MIN_SPAN: float = 40.0
PCA_RMS_SCALE: float = 1.0 / float(np.sqrt(3.0))


def _pca_1d_plane(bgr: np.ndarray, fast: bool = False) -> np.ndarray:
    """Project crop RGB pixels onto their 1st principal color axis with physical RMS scale."""
    h, w = bgr.shape[:2]
    if fast:
        sample = bgr[::2, ::2, :].reshape(-1, 3).astype(np.float32)
    else:
        sample = bgr.reshape(-1, 3).astype(np.float32)
    mean = sample.mean(axis=0, keepdims=True)
    centered_s = sample - mean
    cov = (centered_s.T @ centered_s) / max(float(sample.shape[0]), 1.0)
    _, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, -1]
    flat = bgr.reshape(-1, 3).astype(np.float32)
    proj = ((flat - mean) @ axis).reshape(h, w)

    bh = min(2, max(1, h // 6))
    border_proj = np.concatenate([proj[:bh, :].ravel(), proj[h - bh :, :].ravel()])
    bg_val = float(np.median(border_proj))
    y1, y2 = h // 5, max(h // 5 + 1, h - h // 5)
    center = proj[y1:y2, :]
    hi_dev = float(np.percentile(center, 95)) - bg_val
    lo_dev = bg_val - float(np.percentile(center, 5))
    if lo_dev > hi_dev:
        proj = -proj
    p_min = float(proj.min())
    p_max = float(proj.max())
    if p_max - p_min < 1e-6:
        return np.zeros((h, w), dtype=np.float32)
    if fast:
        # 保留沿主轴的物理欧氏 RMS 色差跨度 避免纯色空栏与暗水印被无限拉伸放大
        return np.clip((proj - p_min) * PCA_RMS_SCALE, 0.0, 255.0).astype(np.float32)
    return ((proj - p_min) / (p_max - p_min) * 255.0).astype(np.float32)


def _fast_u8_quantile_norm(plane: np.ndarray, min_span: float = BG_DIST_MIN_SPAN) -> np.ndarray:
    """2%-98% contrast normalization via O(N) uint8 histogram with physical color-span floor."""
    u8 = np.clip(plane, 0.0, 255.0).astype(np.uint8)
    hist = np.bincount(u8.ravel(), minlength=256)
    cdf = hist.cumsum()
    n = int(cdf[-1])
    lo = int(np.searchsorted(cdf, max(1, int(n * 0.02))))
    hi = int(np.searchsorted(cdf, max(1, int(n * 0.98))))
    denom = max(float(hi - lo), float(min_span))
    return np.clip((u8.astype(np.float32) - float(lo)) * (1.0 / denom), 0.0, 1.0).astype(np.float32)


def extract_planes(bgr: np.ndarray, input_mode: str) -> list[np.ndarray]:
    if input_mode in ("2ch_orig", "2ch_aligned"):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        bright = bgr.max(axis=2).astype(np.float32)
        return [gray, bright]
    if input_mode == "1ch_gray":
        return [cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)]
    if input_mode in ("1ch_bg_dist", "1ch_bg_dist_zpad"):
        return [_bg_color_dist_plane(bgr)]
    if input_mode == "1ch_max_rgb":
        return [bgr.max(axis=2).astype(np.float32)]
    if input_mode == "1ch_pca":
        return [_pca_1d_plane(bgr, fast=False)]
    if input_mode == "1ch_pca_fast":
        return [_pca_1d_plane(bgr, fast=True)]
    raise ValueError(f"Unsupported input_mode={input_mode!r}")


def crop_bgr_to_tensor(
    bgr: np.ndarray,
    height: int = 32,
    width: int = 96,
    input_mode: str = "2ch_aligned",
    augment_shift: bool = False,
    shift_xy: tuple[float, float] | None = None,
) -> np.ndarray:
    """Convert a BGR HUD field crop into a normalized float32 tensor [C, H, W].

    Training and ONNX inference share this exact function to prevent preprocessing drift.
    """
    if (
        bgr is None
        or not isinstance(bgr, np.ndarray)
        or bgr.size == 0
        or bgr.shape[0] == 0
        or bgr.shape[1] == 0
    ):
        raise ValueError("Empty crop passed to crop_bgr_to_tensor")
    h, w = bgr.shape[:2]
    new_w = max(1, min(width, round(w * height / h)))
    interp = cv2.INTER_AREA if h > height else cv2.INTER_LINEAR

    if input_mode == "3ch_raw_zpad":
        # Ultra-fast raw BGR path for in-graph BorderChromaStem: zero NumPy stats loop.
        small = cv2.resize(bgr, (new_w, height), interpolation=interp)
        if new_w < width:
            canvas = np.zeros((height, width, 3), dtype=np.uint8)
            canvas[:, :new_w, :] = small
        else:
            canvas = small
        if shift_xy is not None:
            dx, dy = float(shift_xy[0]), float(shift_xy[1])
            matrix = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
            canvas = cv2.warpAffine(
                canvas,
                matrix,
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            )
        elif augment_shift:
            dx = random.uniform(-2.0, 2.0)
            dy = random.uniform(-1.5, 1.5)
            matrix = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
            canvas = cv2.warpAffine(
                canvas,
                matrix,
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            )
        return (canvas.transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0))

    planes = extract_planes(bgr, input_mode)

    shared_matrix = None
    if shift_xy is not None:
        shared_matrix = np.float32([[1.0, 0.0, float(shift_xy[0])], [0.0, 1.0, float(shift_xy[1])]])
    elif augment_shift and input_mode != "2ch_orig":
        dx = random.uniform(-2.0, 2.0)
        dy = random.uniform(-1.5, 1.5)
        shared_matrix = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])

    use_fast_zpad = input_mode in ("1ch_bg_dist_zpad", "1ch_pca_fast")

    prepared: list[np.ndarray] = []
    for plane in planes:
        small = cv2.resize(plane, (new_w, height), interpolation=interp)
        if use_fast_zpad:
            # Normalize only active crop width via uint8 histogram, then zero-pad right so
            # diagonal panel separators never stretch into a fake horizontal stripe.
            norm_valid = _fast_u8_quantile_norm(small)
            if new_w < width:
                normalized = np.zeros((height, width), dtype=np.float32)
                normalized[:, :new_w] = norm_valid
            else:
                normalized = norm_valid
        else:
            if new_w < width:
                small = cv2.copyMakeBorder(
                    small,
                    0,
                    0,
                    0,
                    width - new_w,
                    cv2.BORDER_REPLICATE,
                )
            x = small.astype(np.float32) / 255.0
            lo, hi = np.percentile(x, 2), np.percentile(x, 98)
            normalized = np.clip((x - lo) / max(float(hi - lo), 0.1), 0.0, 1.0).astype(np.float32)

        if augment_shift or shared_matrix is not None:
            if shared_matrix is not None:
                matrix = shared_matrix
            else:
                # Intentional legacy behavior only for 2ch_orig baseline reproduction.
                dx = random.uniform(-2.0, 2.0)
                dy = random.uniform(-1.5, 1.5)
                matrix = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
            normalized = cv2.warpAffine(
                normalized,
                matrix,
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
        prepared.append(normalized)
    return np.stack(prepared, axis=0).astype(np.float32)
