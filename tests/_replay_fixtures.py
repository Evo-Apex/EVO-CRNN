"""复盘配准与安全区测试共用的合成底图与小地图生成辅助函数"""

from __future__ import annotations

import cv2
import numpy as np


def _make_synthetic_atlas(size: int = 1024, seed: int = 42) -> np.ndarray:
    """生成无重复多尺度合成纹理底图"""
    rng = np.random.default_rng(seed)
    base = np.full((size, size, 3), (38, 44, 40), dtype=np.uint8)
    # 绘制多尺度山体块与道路建筑纹理 保证局部块具有唯一空间指纹
    for _ in range(90):
        cx = int(rng.integers(40, size - 40))
        cy = int(rng.integers(40, size - 40))
        rx = int(rng.integers(24, 95))
        ry = int(rng.integers(24, 95))
        ang = float(rng.uniform(0, 180))
        col = (int(rng.integers(18, 65)), int(rng.integers(32, 85)), int(rng.integers(45, 115)))
        cv2.ellipse(base, (cx, cy), (rx, ry), ang, 0, 360, col, -1)
    for _ in range(180):
        x0 = int(rng.integers(20, size - 60))
        y0 = int(rng.integers(20, size - 60))
        w = int(rng.integers(12, 48))
        h = int(rng.integers(12, 48))
        col = (int(rng.integers(60, 120)), int(rng.integers(65, 125)), int(rng.integers(65, 125)))
        cv2.rectangle(base, (x0, y0), (x0 + w, y0 + h), col, -1)
        cv2.rectangle(base, (x0, y0), (x0 + w, y0 + h), (135, 138, 135), 1)
    for _ in range(35):
        pts = rng.integers(30, size - 30, size=(4, 2)).astype(np.int32)
        cv2.polylines(base, [pts], False, (95, 88, 78), 4, cv2.LINE_AA)
    return cv2.GaussianBlur(base, (3, 3), 0.7)


def _render_synthetic_minimap(
    atlas: np.ndarray,
    nx: float,
    ny: float,
    span_norm: float,
    *,
    heading_deg: float = 0.0,
    rotate: bool = False,
) -> np.ndarray:
    """按归一化坐标与可选朝向从合成底图渲染九十六像素小地图"""
    sz = atlas.shape[0]
    cx = nx * sz
    cy = ny * sz
    half = 0.5 * span_norm * sz
    # 旋转模式先放大采样再按朝向角逆时针旋地形 还原真实游戏小地图朝向约定
    pad_scale = 1.5 if rotate else 1.0
    h_p = int(round(half * pad_scale))
    src_sz = max(32, 2 * h_p)
    x0 = int(round(cx - h_p))
    y0 = int(round(cy - h_p))
    patch = np.zeros((src_sz, src_sz, 3), dtype=np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(sz, x0 + src_sz), min(sz, y0 + src_sz)
    if sx1 > sx0 and sy1 > sy0:
        patch[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = atlas[sy0:sy1, sx0:sx1]
    if rotate:
        c = (src_sz - 1) / 2.0
        # 游戏内朝向角顺时针增大时 旋转小地图地形逆时针转 heading_deg
        rmat = cv2.getRotationMatrix2D((c, c), float(heading_deg), 1.0)
        patch = cv2.warpAffine(patch, rmat, (src_sz, src_sz), flags=cv2.INTER_LINEAR)
        crop_s = int(round((src_sz - 2 * half) / 2.0))
        crop_e = crop_s + max(16, int(round(2 * half)))
        patch = patch[max(0, crop_s) : min(src_sz, crop_e), max(0, crop_s) : min(src_sz, crop_e)]
    mm = cv2.resize(patch, (96, 96), interpolation=cv2.INTER_AREA)
    # 叠加中心白色玩家箭头模拟真实小地图前景遮挡
    cv2.fillConvexPoly(mm, np.array([[48, 42], [44, 53], [48, 50], [52, 53]], dtype=np.int32), (245, 245, 245))
    return mm
