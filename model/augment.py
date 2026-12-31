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


def augment_equiluminant_bgr(image_bgr: np.ndarray) -> np.ndarray:
    """Recolor foreground strokes vs border background to near-equal Rec.601 luminance
    with strong chromatic separation, forcing true colorblind invariance.
    """
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bh = min(2, max(1, h // 6))
    border_g = np.concatenate([gray[:bh, :].ravel(), gray[h - bh :, :].ravel()])
    bg_luma = float(np.median(border_g))
    hi = float(np.percentile(gray, 97))
    lo = float(np.percentile(gray, 3))
    if abs(hi - bg_luma) >= abs(bg_luma - lo):
        denom = max(hi - bg_luma, 18.0)
        alpha = np.clip((gray - bg_luma) / denom, 0.0, 1.0)
    else:
        denom = max(bg_luma - lo, 18.0)
        alpha = np.clip((bg_luma - gray) / denom, 0.0, 1.0)

    # Sample a saturated foreground BGR color and compute its Rec.601 luminance Y
    fg_choices = (
        (35, 35, 220),   # red
        (205, 45, 175),  # magenta/purple
        (220, 105, 40),  # azure/blue
        (195, 165, 25),  # cyan/teal
        (30, 185, 210),  # gold/amber
    )
    base_fg = np.array(random.choice(fg_choices), dtype=np.float32)
    fg = np.clip(base_fg + np.random.uniform(-22.0, 22.0, size=3), 0.0, 255.0)
    y_fg = 0.114 * fg[0] + 0.587 * fg[1] + 0.299 * fg[2]
    # Construct near-equiluminant neutral/slightly-tinted background (|dY| <= 6)
    y_bg = float(np.clip(y_fg + random.uniform(-6.0, 6.0), 35.0, 215.0))
    tint = np.random.uniform(-12.0, 12.0, size=3).astype(np.float32)
    bg = np.clip(np.array([y_bg, y_bg, y_bg], dtype=np.float32) + tint, 0.0, 255.0)

    a3 = alpha[:, :, None]
    out = bg[None, None, :] * (1.0 - a3) + fg[None, None, :] * a3
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def make_synthetic_negative_bgr(image_bgr: np.ndarray, kind: str) -> np.ndarray:
    """Synthesize negative/transition crops for Option B valid_crop rejection training.

    - kind='empty': smooth gradient / washed glare / border-only panel (zero digits).
    - kind='clipped': vertically half-slid (38-62% cut) or ultra-faint alpha fade mid-frame.
    """
    h, w = image_bgr.shape[:2]
    if kind == "empty":
        sub = random.random()
        if sub < 0.32:
            # 平滑渐变色条加可选顶部亮边框线 模拟冠军金条与红条空白栏
            c1 = np.random.uniform(10.0, 210.0, size=3).astype(np.float32)
            c2 = np.clip(c1 + np.random.uniform(-35.0, 35.0, size=3), 0.0, 255.0).astype(np.float32)
            t = np.linspace(0.0, 1.0, max(w, 1), dtype=np.float32)[None, :, None]
            panel = (1.0 - t) * c1 + t * c2
            panel = np.broadcast_to(panel, (h, w, 3)).copy()
            if random.random() < 0.55 and h >= 10:
                bh = random.randint(1, max(2, h // 9))
                edge_col = np.clip(c1 + np.random.uniform(18.0, 55.0, size=3), 0.0, 255.0)
                panel[:bh, :, :] = edge_col
            panel += np.random.normal(0.0, random.uniform(1.0, 5.0), size=(h, w, 3))
            return np.clip(panel, 0.0, 255.0).astype(np.uint8)
        if sub < 0.62:
            # 极暗残影水印 模拟冠军金条上人眼不可见的极低透明度水印数字
            bg = np.median(image_bgr[:2, :, :].reshape(-1, 3), axis=0).astype(np.float32)
            alpha = random.uniform(0.02, 0.10)
            out = bg[None, None, :] * (1.0 - alpha) + image_bgr.astype(np.float32) * alpha
            if random.random() < 0.50 and h >= 10:
                bh = random.randint(1, max(2, h // 9))
                out[:bh, :, :] = np.clip(bg + np.random.uniform(15.0, 45.0, size=3), 0.0, 255.0)
            out += np.random.normal(0.0, random.uniform(0.5, 3.0), size=(h, w, 3))
            return np.clip(out, 0.0, 255.0).astype(np.uint8)
        if sub < 0.85:
            # 仅平铺顶底边框纹理 零数字真实面板底纹
            strip_h = max(2, min(4, h // 8))
            strip = image_bgr[:strip_h, :, :] if random.random() < 0.5 else image_bgr[h - strip_h :, :, :]
            return cv2.resize(strip, (w, h), interpolation=cv2.INTER_LINEAR)
        # 强反光白屏眩光空帧
        val = np.random.uniform(215.0, 255.0, size=3).astype(np.float32)
        out = np.broadcast_to(val, (h, w, 3)).copy()
        out += np.random.normal(0.0, 4.0, size=(h, w, 3))
        return np.clip(out, 0.0, 255.0).astype(np.uint8)

    # 截断与极低透明度过渡负样本 覆盖横劈半截字 竖向滑入裁切与不可读极淡残影
    mode_c = random.random()
    if mode_c < 0.35 and w >= 16:
        # 横向边缘劈字 基于边框色差定位真实字墨跨度 确保至少裁掉近半字形绝不误伤完整字
        bh = min(2, max(1, h // 6))
        border_px = np.concatenate(
            [image_bgr[:bh, :, :].reshape(-1, 3), image_bgr[h - bh :, :, :].reshape(-1, 3)],
            axis=0,
        )
        bg_f = np.median(border_px, axis=0).astype(np.float32)
        bg_u8 = np.clip(bg_f, 0.0, 255.0).astype(np.uint8)
        dist = np.sqrt(np.mean((image_bgr.astype(np.float32) - bg_f) ** 2, axis=2))
        col_max = dist.max(axis=0)
        peak_d = float(col_max.max()) if col_max.size else 0.0
        ink_cols = np.where(col_max >= max(24.0, peak_d * 0.38))[0]
        if ink_cols.size >= 8:
            x0, x1 = int(ink_cols[0]), int(ink_cols[-1])
            ink_w = x1 - x0 + 1
            keep_w = max(3, int(round(ink_w * random.uniform(0.30, 0.54))))
            canvas = np.broadcast_to(bg_u8, (h, w, 3)).copy()
            if random.random() < 0.55:
                # 右边缘半截劈字 模拟结算面板横滑时字符贴右框被截断
                src_x0 = x0
                src_x1 = min(w, x0 + keep_w)
                seg_w = src_x1 - src_x0
                if seg_w >= 3:
                    canvas[:, w - seg_w :, :] = image_bgr[:, src_x0:src_x1, :]
                    return canvas
            else:
                # 左边缘半截劈字 模拟字符贴左框仅留后半笔画
                src_x1 = x1 + 1
                src_x0 = max(0, src_x1 - keep_w)
                seg_w = src_x1 - src_x0
                if seg_w >= 3:
                    canvas[:, :seg_w, :] = image_bgr[:, src_x0:src_x1, :]
                    return canvas
    if mode_c < 0.80:
        frac = random.uniform(0.62, 0.78)
        shift_y = int(round(h * frac)) * random.choice((-1, 1))
        bg = np.median(image_bgr[:2, :, :].reshape(-1, 3), axis=0).astype(np.uint8)
        canvas = np.broadcast_to(bg, (h, w, 3)).copy()
        if shift_y > 0 and shift_y < h:
            canvas[shift_y:, :, :] = image_bgr[: h - shift_y, :, :]
        elif shift_y < 0 and -shift_y < h:
            canvas[: h + shift_y, :, :] = image_bgr[-shift_y:, :, :]
        return canvas
    # 极低透明度淡入残影 仅保留微弱不可读字迹
    bg = np.median(image_bgr[:2, :, :].reshape(-1, 3), axis=0).astype(np.float32)
    alpha = random.uniform(0.02, 0.06)
    out = bg[None, None, :] * (1.0 - alpha) + image_bgr.astype(np.float32) * alpha
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def augment_readable_hard_bgr(image_bgr: np.ndarray) -> np.ndarray:
    """Readable hard-positive perturbations (kept valid=1.0, ctc_mask=1.0):
    1) Mild low-contrast / washed-out readable digits (alpha 0.24-0.65) so valid_head
       learns NOT to reject faint but human-readable crops.
    2) Thin 1-3px bright/tinted left-edge UI border artifact (x in [0..4]) so CTC maps
       panel/icon frame edges cleanly to <blank> instead of inserting a leading '0'.
    """
    out = image_bgr.copy()
    h, w = out.shape[:2]
    mode = random.random()
    if mode < 0.50:
        bg = np.median(out[:2, :, :].reshape(-1, 3), axis=0).astype(np.float32)
        alpha = random.uniform(0.30, 0.68)
        blended = bg[None, None, :] * (1.0 - alpha) + out.astype(np.float32) * alpha
        return np.clip(blended, 0.0, 255.0).astype(np.uint8)
    # Draw subtle 1-2px vertical or partial border bar at far-left edge (x in [0..3])
    if w >= 12 and h >= 8:
        x0 = random.randint(0, 2)
        bw = random.randint(1, 2)
        y0 = random.randint(0, max(0, h // 5))
        y1 = random.randint(max(y0 + 3, int(h * 0.7)), h)
        bar_col = np.random.uniform(135.0, 245.0, size=3).astype(np.float32)
        a = random.uniform(0.35, 0.85)
        roi = out[y0:y1, x0 : min(w, x0 + bw), :].astype(np.float32)
        out[y0:y1, x0 : min(w, x0 + bw), :] = np.clip(
            roi * (1.0 - a) + bar_col[None, None, :] * a, 0.0, 255.0
        ).astype(np.uint8)
    return out


def augment_color_bgr(image_bgr: np.ndarray) -> np.ndarray:
    """Apply a color-mode perturbation before channel extraction.

    Combines Machado color-vision-deficiency matrices, Apex HUD palette channel
    remapping, explicit equiluminant foreground/background synthesis, and wide HSV jitter.
    """
    mode = random.random()
    if mode < 0.25:
        kind = random.choice(tuple(COLORBLIND_MATRICES))
        return simulate_colorblind_bgr(image_bgr, kind)
    if mode < 0.45:
        return simulate_apex_palette_bgr(image_bgr)
    if mode < 0.62:
        return augment_equiluminant_bgr(image_bgr)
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
