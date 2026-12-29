from __future__ import annotations

import random

import cv2
import numpy as np

# Machado et al. color-vision-deficiency matrices in linear RGB.
COLORBLIND_MATRICES = {
    "protanopia": np.array(
        [
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ],
        dtype=np.float32,
    ),
    "deuteranopia": np.array(
        [
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ],
        dtype=np.float32,
    ),
    "tritanopia": np.array(
        [
            [1.255528, -0.076749, -0.178779],
            [-0.078411, 0.930809, 0.147602],
            [0.004733, 0.691367, 0.303900],
        ],
        dtype=np.float32,
    ),
}


def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def simulate_colorblind_bgr(image_bgr: np.ndarray, kind: str) -> np.ndarray:
    matrix = COLORBLIND_MATRICES[kind]
    rgb = image_bgr[:, :, ::-1].astype(np.float32) / 255.0
    linear = _srgb_to_linear(rgb)
    simulated = _linear_to_srgb(np.clip(linear @ matrix.T, 0.0, 1.0))
    bgr = (simulated * 255.0 + 0.5).astype(np.uint8)[:, :, ::-1]
    return bgr.copy()


def augment_glare_bgr(image_bgr: np.ndarray) -> np.ndarray:
    """Simulate bright sky / explosion overexposure glare over translucent HUD panels."""
    h, w = image_bgr.shape[:2]
    f = image_bgr.astype(np.float32)
    # Mix toward bright washed-out white/sky glare with a smooth spatial gradient
    glare_color = np.array(
        [random.uniform(210.0, 255.0), random.uniform(215.0, 255.0), random.uniform(210.0, 255.0)],
        dtype=np.float32,
    )
    strength = random.uniform(0.25, 0.72)
    gx = np.linspace(random.uniform(0.4, 1.0), random.uniform(0.4, 1.0), w, dtype=np.float32)[None, :, None]
    mix = np.clip(strength * gx, 0.0, 0.80)
    out = f * (1.0 - mix) + glare_color * mix
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def simulate_apex_palette_bgr(image_bgr: np.ndarray) -> np.ndarray:
    """Simulate Apex in-game colorblind HUD palettes via channel permutation + chroma tint.

    Covers red/purple/blue/yellow foreground text over gray or tinted HUD panels,
    including equiluminant text/background pairs that vanish under naive grayscale.
    """
    perm = random.choice(
        (
            (0, 2, 1),  # swap G/R -> green/cyan <-> red/magenta
            (2, 1, 0),  # swap B/R -> blue <-> red (tritanopia/deuteranopia HUD shifts)
            (1, 0, 2),  # swap B/G -> yellow/purple shifts
            (2, 0, 1),  # cyclic channel rotation
            (1, 2, 0),  # reverse cyclic rotation
        )
    )
    swapped = image_bgr[:, :, perm].astype(np.float32)
    gains = np.array(
        [random.uniform(0.75, 1.25), random.uniform(0.75, 1.25), random.uniform(0.75, 1.25)],
        dtype=np.float32,
    )
    return np.clip(swapped * gains, 0.0, 255.0).astype(np.uint8)


def augment_color_bgr(image_bgr: np.ndarray) -> np.ndarray:
    """Apply a color-mode perturbation before channel extraction.

    Combines Machado color-vision-deficiency matrices, Apex HUD palette channel
    remapping, and wide HSV jitter so models generalize across all colorblind modes.
    """
    mode = random.random()
    if mode < 0.30:
        kind = random.choice(tuple(COLORBLIND_MATRICES))
        return simulate_colorblind_bgr(image_bgr, kind)
    if mode < 0.55:
        return simulate_apex_palette_bgr(image_bgr)
    if mode < 0.90:
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        hue_shift = random.uniform(-90.0, 90.0) / 2.0  # OpenCV hue is 0..179
        hsv[:, :, 0] = (hsv[:, :, 0] + hue_shift) % 180.0
        hsv[:, :, 1] = np.clip(
            hsv[:, :, 1] * random.uniform(0.35, 1.35), 0.0, 255.0
        )
        hsv[:, :, 2] = np.clip(
            hsv[:, :, 2] * random.uniform(0.85, 1.15), 0.0, 255.0
        )
        bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        return bgr
    return image_bgr
