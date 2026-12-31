"""全屏大地图在场检测 方形裁片 队友箭头定位与安全区圆弧提取"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from .atlas import (
    FULLMAP_CROP_SIZE,
    FullMapAnchor,
    MapAtlasPyramid,
    _active_game_rect,
    _build_terrain_mask,
    _decode_bgr_input,
    _decode_minimap_keep_mode,
    _derotate_any_96,
    _fast_cached_ncc_256,
    _masked_ncc_map,
    _rect_from_bars,
    _resize_with_native_mask,
    _subpixel_peak,
    _to_gray_slice,
    get_known_ring_radii_norm,
    get_ring_radius_norm,
    resolve_map_calib,
)
from .inmatch_hud import has_minimap_frame, resolve_bars
from .minimap_register import _refine_minimap_1024

FULLMAP_FOOTER_Y = 0.935


def _circular_hue_median_deg(hues_deg: Sequence[float]) -> float | None:
    """计算抗零度环绕折返的圆周色相中位角"""
    if not hues_deg:
        return None
    rad = np.deg2rad(np.asarray(hues_deg, dtype=np.float64))
    mean_ang = math.degrees(math.atan2(float(np.median(np.sin(rad))), float(np.median(np.cos(rad))))) % 360.0
    offsets = ((np.asarray(hues_deg, dtype=np.float64) - mean_ang + 180.0) % 360.0) - 180.0
    return float((mean_ang + float(np.median(offsets))) % 360.0)


def is_fullmap_open(
    frame_bgr: np.ndarray,
    *,
    aspect: str | float | None = None,
    bars: Any = "auto",
) -> bool:
    """通过倒置短路与四特征门控极速判别是否处于全屏大地图状态"""
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim < 2:
        return False
    h, w = frame_bgr.shape[:2]
    if w < 160 or h < 120:
        return False

    # 第一步极速预筛 若自动黑边模式且画面最底边本来就很亮 则既无黑边也无全屏地图黑底栏 直接短路返回
    if bars == "auto":
        r_by0 = int(round(h * 0.945))
        r_by1 = max(r_by0 + 2, int(round(h * 0.992)))
        r_bx0 = int(round(w * 0.12))
        r_bx1 = max(r_bx0 + 4, int(round(w * 0.88)))
        raw_bot = _to_gray_slice(frame_bgr[r_by0:r_by1:2, r_bx0:r_bx1:4])
        if raw_bot.size == 0 or float(np.median(raw_bot)) > 12.0:
            return False
        asp, resolved = resolve_bars(frame_bgr, aspect=aspect, bars="auto")
    else:
        asp, resolved = resolve_bars(frame_bgr, aspect=aspect, bars=bars)

    x0, y0, gw, gh = _rect_from_bars(h, w, resolved)
    if gw < 160 or gh < 120:
        return False

    # 第二步仅对有效画面底部按键黑条小切片转灰度 校验纯黑背景与白色按键字比例
    by0 = y0 + int(round(gh * 0.945))
    by1 = y0 + max(int(round(gh * 0.945)) + 2, int(round(gh * 0.992)))
    bx0 = x0 + int(round(gw * 0.12))
    bx1 = x0 + max(int(round(gw * 0.12)) + 4, int(round(gw * 0.88)))
    bot = _to_gray_slice(frame_bgr[by0:by1:2, bx0:bx1:4])
    if bot.size == 0:
        return False
    bot_p50 = float(np.median(bot))
    bot_p75 = float(np.percentile(bot, 75))
    bot_mean = float(bot.mean())
    bot_white = float((bot > 160).mean())
    if bot_p50 > 8.0 or bot_p75 > 12.0 or bot_mean < 6.0 or bot_mean > 68.0:
        return False
    if not (0.015 <= bot_white <= 0.28):
        return False

    # 第三步仅对中央地图方框稀疏抽样切片转灰度 排除纯黑过场 顶部黑条展示页与含高亮卡片的背包页
    sq = int(round(gh * FULLMAP_FOOTER_Y))
    cx = x0 + gw // 2
    mx0 = max(x0, cx - sq // 2)
    mx1 = min(x0 + gw, cx + sq // 2)
    # 校验中央地图区顶部无纯黑横幅 拦截开局捍卫者小队与你的小队展示页误触
    ty0 = y0 + int(round(gh * 0.010))
    ty1 = y0 + max(int(round(gh * 0.010)) + 2, int(round(gh * 0.062)))
    top = _to_gray_slice(frame_bgr[ty0:ty1:2, mx0:mx1:4])
    if top.size == 0 or (float(np.median(top)) <= 8.0 and float(np.percentile(top, 75)) <= 14.0):
        return False
    my0 = y0 + int(round(sq * 0.08))
    my1 = y0 + int(round(sq * 0.92))
    mid = _to_gray_slice(frame_bgr[my0:my1:6, mx0:mx1:6])
    if mid.size == 0:
        return False
    mid_mean = float(mid.mean())
    mid_std = float(mid.std())
    mid_hi230 = float((mid > 230).mean())
    if not (16.0 <= mid_mean <= 135.0):
        return False
    if not (12.0 <= mid_std <= 43.0):
        return False
    if mid_hi230 > 0.008:
        return False

    # 第四步复用已解析黑边确认左上角局内小地图边框确已消失 零重复扫描黑边
    mm_ok, _ = has_minimap_frame(frame_bgr, aspect=asp, bars=resolved)
    return not mm_ok


def crop_fullmap_512(
    frame_bgr: np.ndarray,
    *,
    aspect: str | float | None = None,
    bars: Any = "auto",
    out_size: int = FULLMAP_CROP_SIZE,
) -> np.ndarray:
    """裁出全屏大地图居中方形视口并缩放至五一二规格"""
    x0, y0, gw, gh = _active_game_rect(frame_bgr, aspect=aspect, bars=bars)
    active = frame_bgr[y0 : y0 + gh, x0 : x0 + gw]
    sq_h = max(16, int(round(gh * FULLMAP_FOOTER_Y)))
    sq_w = min(gw, sq_h)
    cx = gw // 2
    sx0 = max(0, min(gw - sq_w, cx - sq_w // 2))
    crop = active[:sq_h, sx0 : sx0 + sq_w]
    if crop.shape[0] != out_size or crop.shape[1] != out_size:
        interp = cv2.INTER_AREA if crop.shape[0] >= out_size else cv2.INTER_LINEAR
        crop = cv2.resize(crop, (out_size, out_size), interpolation=interp)
    return crop


def _trim_footer_bar(img_bgr: np.ndarray) -> np.ndarray:
    """裁除可能包含在截图底部的黑色按键提示栏"""
    h, w = img_bgr.shape[:2]
    if h < 64:
        return img_bgr
    tail_start = int(round(h * 0.90))
    gray_tail = cv2.cvtColor(img_bgr[tail_start:, :], cv2.COLOR_BGR2GRAY)
    row_p50 = np.median(gray_tail, axis=1)
    dark_rows = np.where(row_p50 <= 8.0)[0]
    if len(dark_rows) >= max(4, int(h * 0.035)):
        cut_y = tail_start + int(dark_rows[0])
        if cut_y >= int(h * 0.85):
            return img_bgr[:cut_y, :]
    return img_bgr


def _score_view_cone(
    delta_gray: np.ndarray,
    px: float,
    py: float,
    *,
    heading_deg: float | None = None,
) -> float:
    """评估大地图箭头前方半透明白色视锥响应 区分本人与队友"""
    h, w = delta_gray.shape
    rad_steps = np.linspace(10.0, 26.0, 6)
    # 沿 12 个方向扇区采样差分亮度 玩家本人箭头的朝向前方存在显著白雾视锥
    if heading_deg is not None:
        # 指南针 0 度朝北即图像负 Y 轴 顺时针增加
        ang_c = math.radians(float(heading_deg) - 90.0)
        angles_test = [ang_c]
    else:
        angles_test = [k * (2.0 * math.pi / 12.0) for k in range(12)]

    sector_means: list[float] = []
    all_angles = [k * (2.0 * math.pi / 12.0) for k in range(12)]
    for base_a in all_angles:
        vals: list[float] = []
        for da in (-0.30, -0.15, 0.0, 0.15, 0.30):
            ca = math.cos(base_a + da)
            sa = math.sin(base_a + da)
            for rr in rad_steps:
                ix = int(round(px + rr * ca))
                iy = int(round(py + rr * sa))
                if 0 <= ix < w and 0 <= iy < h:
                    vals.append(float(delta_gray[iy, ix]))
        sector_means.append(float(np.mean(vals)) if vals else 0.0)

    med_bg = float(np.median(sector_means))
    if heading_deg is not None:
        ang_c = math.radians(float(heading_deg) - 90.0)
        vals_h: list[float] = []
        for da in (-0.35, -0.18, 0.0, 0.18, 0.35):
            ca = math.cos(ang_c + da)
            sa = math.sin(ang_c + da)
            for rr in rad_steps:
                ix = int(round(px + rr * ca))
                iy = int(round(py + rr * sa))
                if 0 <= ix < w and 0 <= iy < h:
                    vals_h.append(float(delta_gray[iy, ix]))
        return (float(np.mean(vals_h)) if vals_h else med_bg) - med_bg
    return float(max(sector_means) - med_bg)


def _detect_fullmap_arrows(
    map_bgr: np.ndarray,
    viewport_norm: tuple[float, float, float, float],
    pyr: MapAtlasPyramid,
    *,
    prior_xy: tuple[float, float] | None = None,
    nearby_minimap_96: np.ndarray | bytes | bytearray | memoryview | None = None,
    nearby_heading_deg: float | None = None,
    minimap_rotate: bool = False,
    map_calib: dict[str, Any] | None = None,
) -> tuple[tuple[float, float] | None, list[tuple[float, float]], list[float]]:
    """结合底图差分与紧邻小地图自定位提取本人及队友归一化坐标与色相"""
    h, w = map_bgr.shape[:2]
    ax0, ay0, ax1, ay1 = viewport_norm
    view_span_x = ax1 - ax0
    view_span_y = ay1 - ay0
    if view_span_x <= 0.05 or view_span_y <= 0.05:
        return None, [], []

    # 用参考底图对应视口做三维 BGR 色差 兼容原色全部三色队标及所有色盲模式
    cx0 = int(round(np.clip(ax0, 0.0, 1.0) * 512.0))
    cy0 = int(round(np.clip(ay0, 0.0, 1.0) * 512.0))
    cx1 = max(cx0 + 4, int(round(np.clip(ax1, 0.0, 1.0) * 512.0)))
    cy1 = max(cy0 + 4, int(round(np.clip(ay1, 0.0, 1.0) * 512.0)))
    atlas_view = cv2.resize(pyr.bgr_512[cy0:cy1, cx0:cx1], (w, h), interpolation=cv2.INTER_LINEAR)
    diff_bgr = np.linalg.norm(map_bgr.astype(np.float32) - atlas_view.astype(np.float32), axis=2)
    delta_gray = (
        cv2.cvtColor(map_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        - cv2.cvtColor(atlas_view, cv2.COLOR_BGR2GRAY).astype(np.float32)
    )

    hsv = cv2.cvtColor(map_bgr, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # 高色差加高饱和高亮度筛选紧凑队标 排除深暗毒雾与红蓝大块图标
    fg_mask = (diff_bgr >= 68.0) & (ss >= 120) & (vv >= 135)
    # 屏蔽外边框四像素
    fg_mask[:4, :] = False
    fg_mask[-4:, :] = False
    fg_mask[:, :4] = False
    fg_mask[:, -4:] = False

    scale_area = (h * w) / (512.0 * 512.0)
    min_area = max(8.0, 11.0 * scale_area)
    max_area = max(120.0, 260.0 * scale_area)

    u8 = fg_mask.astype(np.uint8) * 255
    n_lbl, _, stats, cents = cv2.connectedComponentsWithStats(u8, connectivity=8)
    cands: list[dict[str, Any]] = []
    for idx in range(1, n_lbl):
        area = float(stats[idx, cv2.CC_STAT_AREA])
        bw = float(stats[idx, cv2.CC_STAT_WIDTH])
        bh = float(stats[idx, cv2.CC_STAT_HEIGHT])
        if not (min_area <= area <= max_area):
            continue
        aspect_r = max(bw, bh) / max(min(bw, bh), 1.0)
        fill_r = area / max(bw * bh, 1.0)
        if aspect_r > 2.8 or fill_r < 0.22 or max(bw, bh) > 36.0 * math.sqrt(scale_area):
            continue
        cx_px, cy_px = float(cents[idx, 0]), float(cents[idx, 1])
        nx = ax0 + (cx_px / float(w)) * view_span_x
        ny = ay0 + (cy_px / float(h)) * view_span_y
        if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
            continue
        xb = int(stats[idx, cv2.CC_STAT_LEFT])
        yb = int(stats[idx, cv2.CC_STAT_TOP])
        sub_h = hh[yb : yb + int(bh), xb : xb + int(bw)]
        sub_s = ss[yb : yb + int(bh), xb : xb + int(bw)]
        sub_v = vv[yb : yb + int(bh), xb : xb + int(bw)]
        sub_m = fg_mask[yb : yb + int(bh), xb : xb + int(bw)]
        hue_deg_opt = (
            _circular_hue_median_deg((sub_h[sub_m].astype(np.float32) * 2.0).tolist())
            if sub_m.any()
            else None
        )
        hue_deg = float(hue_deg_opt) % 360.0 if hue_deg_opt is not None else 0.0
        med_h = hue_deg * 0.5
        peak_v = float(sub_v[sub_m].max()) if sub_m.any() else 0.0
        med_s = float(np.median(sub_s[sub_m])) if sub_m.any() else 0.0
        sub_diff = diff_bgr[yb : yb + int(bh), xb : xb + int(bw)]
        med_diff = float(np.median(sub_diff[sub_m])) if sub_m.any() else 0.0
        # 区分常见原色与色盲队标色相 排除深红毒区标志与紫红死亡箱干扰
        is_squad_hue = (10.0 <= med_h <= 115.0) or (med_s >= 140.0 and peak_v >= 185.0)
        if not is_squad_hue:
            continue
        cone_sc = _score_view_cone(delta_gray, cx_px, cy_px, heading_deg=nearby_heading_deg)
        cands.append(
            {
                "xy": (nx, ny),
                "px": (cx_px, cy_px),
                "area": area,
                "peak_v": peak_v,
                "med_s": med_s,
                "med_diff": med_diff,
                "med_h": med_h,
                "hue_deg": round(hue_deg, 1),
                "cone_sc": cone_sc,
                "mm_ncc": 0.0,
            }
        )

    # 优先使用紧邻局内 96x96 小地图做自中心交叉核验 小地图中心永远物理锁定玩家本人
    player_xy: tuple[float, float] | None = None
    if nearby_minimap_96 is not None:
        mm, is_bgr = _decode_minimap_keep_mode(nearby_minimap_96)
        if mm is not None and (not minimap_rotate or nearby_heading_deg is not None):
            if minimap_rotate and nearby_heading_deg is not None:
                mm = _derotate_any_96(mm, float(nearby_heading_deg))
            entry = resolve_map_calib(map_calib)
            tiers = list(entry.get("minimap_sz4k_tiers") or [664, 830])
            late_tiers = list(entry.get("minimap_late_ring_sz4k_tiers") or [384, 512])
            s2_cands = sorted({max(20, int(round(s / 16.0))) for s in (tiers[:2] + late_tiers[:1])})
            # 先在 256 视口范围内直接搜索小地图精确中心 即使本人箭头被信标或队友遮挡也能命中
            m96_nat = _build_terrain_mask(mm, mask_center_frac=0.14, border_frac=0.05, circular_outer=minimap_rotate)
            best_vp = (0.0, 0.0, 0.0, 52)
            vx0_2 = max(0, int(math.floor(ax0 * 256.0)) - 12)
            vy0_2 = max(0, int(math.floor(ay0 * 256.0)) - 12)
            vx1_2 = min(256, int(math.ceil(ax1 * 256.0)) + 12)
            vy1_2 = min(256, int(math.ceil(ay1 * 256.0)) + 12)
            for sz2 in s2_cands:
                mm_r, mr = _resize_with_native_mask(mm, m96_nat, sz2, sz2)
                ncc2 = _fast_cached_ncc_256(pyr, mm_r, mr, is_bgr=is_bgr, circular_outer=minimap_rotate)
                if ncc2 is None:
                    continue
                # 仅在当前 M 图视口对应中心坐标范围内取峰值
                half_s = (sz2 - 1) / 2.0
                rx0 = max(0, int(round(vx0_2 - half_s)))
                ry0 = max(0, int(round(vy0_2 - half_s)))
                rx1 = min(ncc2.shape[1], int(round(vx1_2 - half_s)) + 1)
                ry1 = min(ncc2.shape[0], int(round(vy1_2 - half_s)) + 1)
                if rx1 <= rx0 or ry1 <= ry0:
                    continue
                sub = ncc2[ry0:ry1, rx0:rx1]
                _, mv, _, ml = cv2.minMaxLoc(sub)
                if float(mv) > best_vp[0]:
                    lcx, lcy = _subpixel_peak(ncc2, rx0 + int(ml[0]), ry0 + int(ml[1]), sz2, sz2)
                    best_vp = (float(mv), lcx * 2.0, lcy * 2.0, sz2 * 2)
            if best_vp[0] >= 0.44:
                ncc_r, rnx, rny, _ = _refine_minimap_1024(
                    mm,
                    is_bgr,
                    pyr,
                    best_vp[1],
                    best_vp[2],
                    best_vp[3],
                    pad_1k=26,
                    sweep_scale=False,
                    circular_outer=minimap_rotate,
                )
                if ncc_r >= 0.45:
                    player_xy = (rnx, rny)

    if player_xy is None and cands:
        if prior_xy is not None:
            cands.sort(key=lambda c: math.hypot(c["xy"][0] - prior_xy[0], c["xy"][1] - prior_xy[1]))
            player_xy = cands[0]["xy"]
        else:
            # 无先验也无邻近小地图时 综合玩家专属白色视锥得分与亮度紧凑度选出本人
            cands.sort(key=lambda c: (c["cone_sc"] >= 3.5, round(c["cone_sc"], 1), c["peak_v"], c["area"]), reverse=True)
            player_xy = cands[0]["xy"]

    if player_xy is None:
        return None, [], []

    # 按队标高亮对比度与色相优先级排序 避免按扫描线顺序误取顶部地图信标而截断真实队友
    mate_cands = [
        c for c in cands if math.hypot(c["xy"][0] - player_xy[0], c["xy"][1] - player_xy[1]) >= 0.008
    ]
    mate_cands.sort(
        key=lambda c: (
            c["peak_v"] >= 230.0,
            c["peak_v"] + 0.6 * c["med_diff"] + 0.4 * c["med_s"],
        ),
        reverse=True,
    )
    teammates: list[tuple[float, float]] = []
    teammates_hues: list[float] = []
    for c in mate_cands:
        teammates.append(c["xy"])
        teammates_hues.append(round(float(c["hue_deg"]) % 360.0, 1))
        if len(teammates) >= 2:
            break
    return player_xy, teammates, teammates_hues


def _refine_circle_center_fixed_r(
    xs: np.ndarray,
    ys: np.ndarray,
    u_x: float,
    u_y: float,
    r_px: float,
    *,
    iters: int = 5,
    inlier_tol: float = 3.5,
) -> tuple[float, float, int]:
    """在已知精确半径下用高斯牛顿法两自由度精修安全区圆心"""
    n_inl = 0
    for _ in range(iters):
        dists = np.hypot(xs - u_x, ys - u_y)
        inl = np.abs(dists - r_px) <= inlier_tol
        n_inl = int(inl.sum())
        if n_inl < 14:
            break
        dx = xs[inl] - u_x
        dy = ys[inl] - u_y
        di = np.maximum(dists[inl], 1e-6)
        J = np.column_stack([-dx / di, -dy / di])
        sol, _, _, _ = np.linalg.lstsq(J, -(di - r_px), rcond=None)
        step_x = float(np.clip(sol[0], -3.0, 3.0))
        step_y = float(np.clip(sol[1], -3.0, 3.0))
        u_x += step_x
        u_y += step_y
        if abs(step_x) < 0.05 and abs(step_y) < 0.05:
            break
    return u_x, u_y, n_inl


def _extract_fullmap_safe_zone(
    map_bgr: np.ndarray,
    viewport_norm: tuple[float, float, float, float],
    pyr: MapAtlasPyramid,
    *,
    map_calib: dict[str, Any] | None = None,
    ring_phase: int | None = None,
) -> dict[str, float] | None:
    """在大地图视口中通过底图差分与固定半径拟合提取安全区圆"""
    h, w = map_bgr.shape[:2]
    ax0, ay0, ax1, ay1 = viewport_norm
    view_span_x = ax1 - ax0
    view_span_y = ay1 - ay0
    if view_span_x <= 0.05 or view_span_y <= 0.05:
        return None

    work_sz = 256
    sc_w = work_sz / float(max(h, w))
    ww = max(64, int(round(w * sc_w)))
    wh = max(64, int(round(h * sc_w)))
    wbgr = cv2.resize(map_bgr, (ww, wh), interpolation=cv2.INTER_AREA)
    wgray = cv2.cvtColor(wbgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    whsv = cv2.cvtColor(wbgr, cv2.COLOR_BGR2HSV)

    cx0 = int(round(np.clip(ax0, 0.0, 1.0) * 512.0))
    cy0 = int(round(np.clip(ay0, 0.0, 1.0) * 512.0))
    cx1 = max(cx0 + 4, int(round(np.clip(ax1, 0.0, 1.0) * 512.0)))
    cy1 = max(cy0 + 4, int(round(np.clip(ay1, 0.0, 1.0) * 512.0)))
    atlas_crop = cv2.resize(pyr.gray_512[cy0:cy1, cx0:cx1], (ww, wh), interpolation=cv2.INTER_AREA)

    delta = wgray - atlas_crop
    white_line = ((wgray >= 155) & (whsv[:, :, 1] <= 42)).astype(np.uint8)
    valid_px = np.ones((wh, ww), dtype=np.uint8)
    for ry in np.where(white_line.mean(axis=1) > 0.35)[0]:
        valid_px[max(0, ry - 3) : min(wh, ry + 4), :] = 0
    for cx in np.where(white_line.mean(axis=0) > 0.35)[0]:
        valid_px[:, max(0, cx - 3) : min(ww, cx + 4)] = 0

    delta_med = cv2.medianBlur(np.clip(delta + 128.0, 0, 255).astype(np.uint8), 7).astype(np.float32) - 128.0
    delta_smooth = cv2.GaussianBlur(delta_med, (5, 5), 1.2)

    gx = cv2.Sobel(delta_smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(delta_smooth, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    gmag[:6, :] = 0
    gmag[-6:, :] = 0
    gmag[:, :6] = 0
    gmag[:, -6:] = 0
    gmag[valid_px == 0] = 0

    # 同时保留低饱和明亮白圈细脊像素 兼顾等待期内外无亮暗阶跃的新白圈
    white_ridge = ((delta >= 26.0) & (wgray >= 145.0) & (whsv[:, :, 1] <= 55) & (valid_px > 0)).astype(np.uint8)
    white_ridge[:6, :] = 0
    white_ridge[-6:, :] = 0
    white_ridge[:, :6] = 0
    white_ridge[:, -6:] = 0

    pos_g = gmag[gmag > 0]
    thr = max(14.0, float(np.percentile(pos_g, 88)) if pos_g.size > 100 else 18.0)
    edge_mask = ((gmag >= thr) | (white_ridge > 0)).astype(np.uint8)
    ys_all, xs_all = np.nonzero(edge_mask)
    if len(xs_all) < 35:
        return None
    edge_lut = cv2.dilate(edge_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    ridge_lut = cv2.dilate(white_ridge, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0

    angles_sample = np.linspace(0.0, 2.0 * math.pi, 144, endpoint=False)
    cos_1d = np.cos(angles_sample)
    sin_1d = np.sin(angles_sample)

    def _verify_candidate(u_x: float, u_y: float, r_v: float) -> tuple[bool, float]:
        sx = np.rint(u_x + r_v * cos_1d).astype(np.int32)
        sy = np.rint(u_y + r_v * sin_1d).astype(np.int32)
        ib = (sx >= 6) & (sx < ww - 6) & (sy >= 6) & (sy < wh - 6)
        v_n = int(ib.sum())
        if v_n < 28:
            return False, 0.0
        c_v = float(edge_lut[sy[ib], sx[ib]].mean())
        if c_v < 0.42:
            return False, 0.0
        in_x = np.clip(np.rint(u_x + max(r_v - 7.0, 2.0) * cos_1d[ib]).astype(np.int32), 0, ww - 1)
        in_y = np.clip(np.rint(u_y + max(r_v - 7.0, 2.0) * sin_1d[ib]).astype(np.int32), 0, wh - 1)
        out_x = np.clip(np.rint(u_x + (r_v + 7.0) * cos_1d[ib]).astype(np.int32), 0, ww - 1)
        out_y = np.clip(np.rint(u_y + (r_v + 7.0) * sin_1d[ib]).astype(np.int32), 0, wh - 1)
        step_io = float(np.median(delta_smooth[in_y, in_x] - delta_smooth[out_y, out_x]))
        ridge_cov = float(ridge_lut[sy[ib], sx[ib]].mean())
        rad_gx = gx[sy[ib], sx[ib]]
        rad_gy = gy[sy[ib], sx[ib]]
        radial_ok = float(np.mean(-(rad_gx * cos_1d[ib] + rad_gy * sin_1d[ib]) > 6.0))
        is_disk = step_io >= 10.0 and radial_ok >= 0.42
        is_white_ring = ridge_cov >= 0.54 and step_io >= -3.0
        if not (is_disk or is_white_ring):
            return False, 0.0
        strength = min(max(step_io, 14.0 if is_white_ring else 0.0), 45.0)
        sc = c_v * (v_n ** 0.55) * strength * (1.15 if is_white_ring and is_disk else 1.0)
        return True, sc

    # 若外部明确给出当前圈次且标定表含精确半径 直接执行固定半径二维霍夫投票与高斯牛顿精修
    xs_f = xs_all.astype(np.float64)
    ys_f = ys_all.astype(np.float64)
    fixed_r_n = get_ring_radius_norm(map_calib, ring_phase) if map_calib is not None else None
    if fixed_r_n is not None and fixed_r_n > 0.0:
        r_px = (fixed_r_n / view_span_x) * ww
        if 12.0 <= r_px <= float(max(wh, ww)) * 1.25:
            pad = int(round(max(wh, ww) * 0.45))
            acc = np.zeros((wh + 2 * pad, ww + 2 * pad), dtype=np.float32)
            g_at = gmag[ys_all, xs_all]
            has_g = g_at >= thr
            if np.any(has_g):
                ux_g = gx[ys_all[has_g], xs_all[has_g]] / np.maximum(g_at[has_g], 1e-6)
                uy_g = gy[ys_all[has_g], xs_all[has_g]] / np.maximum(g_at[has_g], 1e-6)
                cx_v = np.rint(xs_all[has_g] + r_px * ux_g).astype(np.int32) + pad
                cy_v = np.rint(ys_all[has_g] + r_px * uy_g).astype(np.int32) + pad
                ok_v = (cx_v >= 0) & (cx_v < acc.shape[1]) & (cy_v >= 0) & (cy_v < acc.shape[0])
                np.add.at(acc, (cy_v[ok_v], cx_v[ok_v]), 1.0)
            wr_ys, wr_xs = np.nonzero(white_ridge)
            if len(wr_xs) >= 18:
                st_wr = max(1, len(wr_xs) // 240)
                wx_s, wy_s = wr_xs[::st_wr], wr_ys[::st_wr]
                vx_r = np.rint(wx_s[:, None] + r_px * cos_1d[None, ::3]).astype(np.int32) + pad
                vy_r = np.rint(wy_s[:, None] + r_px * sin_1d[None, ::3]).astype(np.int32) + pad
                ok_r = (vx_r >= 0) & (vx_r < acc.shape[1]) & (vy_r >= 0) & (vy_r < acc.shape[0])
                np.add.at(acc, (vy_r[ok_r], vx_r[ok_r]), 0.18)
            acc = cv2.GaussianBlur(acc, (7, 7), 1.5)
            _, _, _, ml = cv2.minMaxLoc(acc)
            ux_2, uy_2, _ = _refine_circle_center_fixed_r(xs_f, ys_f, float(ml[0] - pad), float(ml[1] - pad), r_px)
            ok_2, _ = _verify_candidate(ux_2, uy_2, r_px)
            if ok_2:
                cx_n = ax0 + (ux_2 / float(ww)) * view_span_x
                cy_n = ay0 + (uy_2 / float(wh)) * view_span_y
                if 0.0 <= cx_n <= 1.0 and 0.0 <= cy_n <= 1.0:
                    return {"cx": round(cx_n, 4), "cy": round(cy_n, 4), "r": round(fixed_r_n, 4)}

    xs, ys = xs_all, ys_all
    if len(xs) > 900:
        step = max(1, len(xs) // 900)
        xs = xs[::step]
        ys = ys[::step]
    pts = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)

    r_min_px = max(16.0, 0.018 / view_span_x * ww)
    r_max_px = min(float(max(wh, ww)) * 1.15, 0.38 / view_span_x * ww)
    if r_min_px >= r_max_px:
        return None

    # 向量化批量生成 1400 组三点外接圆候选 避免 Python 内循环开销
    rng = np.random.default_rng(2026)
    n_pts = len(pts)
    n_trials = 1400
    tri = rng.integers(0, n_pts, size=(n_trials, 3))
    p1 = pts[tri[:, 0]]
    p2 = pts[tri[:, 1]]
    p3 = pts[tri[:, 2]]
    d12 = np.hypot(p2[:, 0] - p1[:, 0], p2[:, 1] - p1[:, 1])
    d23 = np.hypot(p3[:, 0] - p2[:, 0], p3[:, 1] - p2[:, 1])
    denom = 2.0 * (p1[:, 0] * (p2[:, 1] - p3[:, 1]) + p2[:, 0] * (p3[:, 1] - p1[:, 1]) + p3[:, 0] * (p1[:, 1] - p2[:, 1]))
    ok_tri = (d12 >= r_min_px * 0.40) & (d23 >= r_min_px * 0.40) & (np.abs(denom) >= 1e-3)
    if not np.any(ok_tri):
        return None

    p1, p2, p3, denom = p1[ok_tri], p2[ok_tri], p3[ok_tri], denom[ok_tri]
    n1 = p1[:, 0] ** 2 + p1[:, 1] ** 2
    n2 = p2[:, 0] ** 2 + p2[:, 1] ** 2
    n3 = p3[:, 0] ** 2 + p3[:, 1] ** 2
    ux = (n1 * (p2[:, 1] - p3[:, 1]) + n2 * (p3[:, 1] - p1[:, 1]) + n3 * (p1[:, 1] - p2[:, 1])) / denom
    uy = (n1 * (p3[:, 0] - p2[:, 0]) + n2 * (p1[:, 0] - p3[:, 0]) + n3 * (p2[:, 0] - p1[:, 0])) / denom
    rad = np.hypot(p1[:, 0] - ux, p1[:, 1] - uy)
    ok_c = (
        (rad >= r_min_px)
        & (rad <= r_max_px)
        & (ux >= -ww * 0.45)
        & (ux <= ww * 1.45)
        & (uy >= -wh * 0.45)
        & (uy <= wh * 1.45)
    )
    if not np.any(ok_c):
        return None

    ux, uy, rad = ux[ok_c], uy[ok_c], rad[ok_c]
    cos_a = cos_1d[None, :]
    sin_a = sin_1d[None, :]
    sx = np.rint(ux[:, None] + rad[:, None] * cos_a).astype(np.int32)
    sy = np.rint(uy[:, None] + rad[:, None] * sin_a).astype(np.int32)
    inb = (sx >= 6) & (sx < ww - 6) & (sy >= 6) & (sy < wh - 6)
    vis_n = inb.sum(axis=1)
    sx_c = np.clip(sx, 0, ww - 1)
    sy_c = np.clip(sy, 0, wh - 1)
    hits = (edge_lut[sy_c, sx_c] & inb).sum(axis=1)
    cov = hits / np.maximum(vis_n, 1).astype(np.float64)
    cand_ids = np.where((vis_n >= 32) & (cov >= 0.42))[0]
    if cand_ids.size == 0:
        return None

    best_score = 0.0
    best_circle: tuple[float, float, float] | None = None
    for ci in cand_ids:
        u_x, u_y, r_v = float(ux[ci]), float(uy[ci]), float(rad[ci])
        ok_v, sc_v = _verify_candidate(u_x, u_y, r_v)
        if ok_v and sc_v > best_score:
            best_score = sc_v
            best_circle = (u_x, u_y, r_v)

    if best_circle is None:
        return None

    u_x, u_y, r_v = best_circle
    dists = np.hypot(pts[:, 0] - u_x, pts[:, 1] - u_y)
    inl = np.abs(dists - r_v) <= 3.0
    if int(inl.sum()) >= 20:
        ip = pts[inl]
        A = np.column_stack([2.0 * ip[:, 0], 2.0 * ip[:, 1], np.ones(len(ip))])
        b_vec = ip[:, 0] ** 2 + ip[:, 1] ** 2
        sol, _, _, _ = np.linalg.lstsq(A, b_vec, rcond=None)
        rx = float(sol[0])
        ry = float(sol[1])
        rr = float(math.sqrt(max(sol[2] + rx * rx + ry * ry, 1.0)))
        if r_min_px <= rr <= r_max_px and math.hypot(rx - u_x, ry - u_y) <= 8.0:
            u_x, u_y, r_v = rx, ry, rr

    cx_n = ax0 + (u_x / float(ww)) * view_span_x
    cy_n = ay0 + (u_y / float(wh)) * view_span_y
    r_n = (r_v / float(ww)) * view_span_x

    # 若检出半径落在标定表某已知精确圈半径误差百分之十内 自动吸附固定半径再跑二维圆心精修
    if map_calib is not None:
        known_r = get_known_ring_radii_norm(map_calib)
        if known_r:
            _, snap_r = min(known_r.items(), key=lambda kv: abs(kv[1] - r_n) / max(kv[1], 1e-6))
            if abs(snap_r - r_n) / max(snap_r, 1e-6) <= 0.10:
                r_px_snap = (snap_r / view_span_x) * ww
                sx_2, sy_2, _ = _refine_circle_center_fixed_r(xs_f, ys_f, u_x, u_y, r_px_snap)
                ok_s, _ = _verify_candidate(sx_2, sy_2, r_px_snap)
                if ok_s and math.hypot(sx_2 - u_x, sy_2 - u_y) <= 10.0:
                    cx_n = ax0 + (sx_2 / float(ww)) * view_span_x
                    cy_n = ay0 + (sy_2 / float(wh)) * view_span_y
                    r_n = snap_r

    if not (0.0 <= cx_n <= 1.0 and 0.0 <= cy_n <= 1.0 and 0.018 <= r_n <= 0.40):
        return None
    return {"cx": round(cx_n, 4), "cy": round(cy_n, 4), "r": round(r_n, 4)}


def extract_fullmap_anchor(
    fullmap_512: np.ndarray | bytes | bytearray | memoryview,
    t_sec: float,
    segment_id: int,
    map_atlas_bgr: np.ndarray | str | Path | MapAtlasPyramid,
    map_calib: dict[str, Any] | None = None,
    *,
    prior_xy: tuple[float, float] | None = None,
    nearby_minimap_96: np.ndarray | bytes | bytearray | memoryview | None = None,
    nearby_heading_deg: float | None = None,
    minimap_rotate: bool = False,
    ring_phase: int | None = None,
    min_reg_ncc: float = 0.42,
) -> FullMapAnchor | None:
    """将全屏大地图配准到底图并输出视口 玩家坐标与安全区锚点"""
    img = _decode_bgr_input(fullmap_512)
    if img is None or img.shape[0] < 64 or img.shape[1] < 64:
        return None
    map_sq = _trim_footer_bar(img)
    mh, mw = map_sq.shape[:2]
    if mh < 64 or mw < 64:
        return None

    pyr = MapAtlasPyramid.from_image(map_atlas_bgr)
    aspect_hw = mh / float(mw)
    # 先在原始分辨率构建干净地形掩码 再随图降采样 杜绝白圈与十字准星混叠进缩略图
    native_m_mask = _build_terrain_mask(map_sq, mask_center_frac=0.0, border_frac=0.03)

    # 第一步未缩放 1 倍快路 超过九成玩家按 M 未滚轮放大 仅需不到 1 毫秒跳过全尺度扫图
    best_c = (0.0, 0, 0.0, 0.0)
    fast_unzoom = False
    for w2 in (256, 248):
        h2 = int(round(w2 * aspect_hw))
        if h2 < 32 or h2 > 256 or w2 > 256:
            continue
        r_sq, m_sq = _resize_with_native_mask(map_sq, native_m_mask, w2, h2)
        ncc_map = _masked_ncc_map(pyr.bgr_256, r_sq, m_sq)
        if ncc_map is None:
            continue
        _, mv, _, ml = cv2.minMaxLoc(ncc_map)
        if float(mv) > best_c[0]:
            cx, cy = _subpixel_peak(ncc_map, int(ml[0]), int(ml[1]), w2, h2)
            best_c = (float(mv), w2, cx, cy)
    if best_c[0] >= 0.62:
        fast_unzoom = True
    else:
        # 玩家滚轮放大时 在 256 灰度底图极速扫全尺度 仅保留最优缩放档进入 512 彩色精化
        map_gray = cv2.cvtColor(map_sq, cv2.COLOR_BGR2GRAY)
        for w2 in range(64, 245, 12):
            h2 = int(round(w2 * aspect_hw))
            if h2 < 32 or h2 > 256:
                continue
            r_g, m_g = _resize_with_native_mask(map_gray, native_m_mask, w2, h2)
            ncc_map = _masked_ncc_map(pyr.gray_256, r_g, m_g)
            if ncc_map is None:
                continue
            _, mv, _, ml = cv2.minMaxLoc(ncc_map)
            if float(mv) > best_c[0]:
                cx, cy = _subpixel_peak(ncc_map, int(ml[0]), int(ml[1]), w2, h2)
                best_c = (float(mv), w2, cx, cy)

    if best_c[0] < min_reg_ncc * 0.78 or best_c[1] <= 0:
        return None

    # 第二步在 512 彩色底图局部窗口精化视口尺寸与中心位置
    w5_c = best_c[1] * 2
    cx5_est = best_c[2] * 2.0
    cy5_est = best_c[3] * 2.0
    best_5 = (0.0, w5_c, int(round(w5_c * aspect_hw)), cx5_est, cy5_est)
    pad_5 = 16 if fast_unzoom else 26
    w5_sweep = [min(512, w5_c - 8), min(512, w5_c)] if fast_unzoom else list(range(max(112, w5_c - 24), min(512, w5_c + 25), 8))
    if fast_unzoom and 512 not in w5_sweep:
        w5_sweep.append(512)

    for w5 in sorted(set(w5_sweep)):
        h5 = int(round(w5 * aspect_hw))
        if h5 < 60 or h5 > 512 or w5 < 60:
            continue
        x0 = max(0, int(round(cx5_est - w5 / 2.0 - pad_5)))
        y0 = max(0, int(round(cy5_est - h5 / 2.0 - pad_5)))
        x1 = min(512, int(round(cx5_est + w5 / 2.0 + pad_5)))
        y1 = min(512, int(round(cy5_est + h5 / 2.0 + pad_5)))
        roi = pyr.bgr_512[y0:y1, x0:x1]
        if roi.shape[0] < h5 or roi.shape[1] < w5:
            continue
        r_sq, m_sq = _resize_with_native_mask(map_sq, native_m_mask, w5, h5)
        ncc_map = _masked_ncc_map(roi, r_sq, m_sq)
        if ncc_map is None:
            continue
        _, mv, _, ml = cv2.minMaxLoc(ncc_map)
        if float(mv) > best_5[0]:
            lcx, lcy = _subpixel_peak(ncc_map, int(ml[0]), int(ml[1]), w5, h5)
            best_5 = (float(mv), w5, h5, x0 + lcx, y0 + lcy)

    conf, w5_opt, h5_opt, cx5, cy5 = best_5
    if conf < min_reg_ncc:
        return None

    ax0 = (cx5 - w5_opt / 2.0) / 512.0
    ay0 = (cy5 - h5_opt / 2.0) / 512.0
    ax1 = (cx5 + w5_opt / 2.0) / 512.0
    ay1 = (cy5 + h5_opt / 2.0) / 512.0
    viewport = (ax0, ay0, ax1, ay1)
    zoomed = bool((ax1 - ax0) < 0.82)
    # 缩放视口匹配要求更高置信门槛 拦截开闭地图过渡帧假峰
    if zoomed and conf < max(min_reg_ncc, 0.52):
        return None

    player_xy, teammates_xy, teammates_hues_deg = _detect_fullmap_arrows(
        map_sq,
        viewport,
        pyr,
        prior_xy=prior_xy,
        nearby_minimap_96=nearby_minimap_96,
        nearby_heading_deg=nearby_heading_deg,
        minimap_rotate=minimap_rotate,
        map_calib=map_calib,
    )
    safe_zone = _extract_fullmap_safe_zone(
        map_sq,
        viewport,
        pyr,
        map_calib=map_calib,
        ring_phase=ring_phase,
    )

    return FullMapAnchor(
        t=float(t_sec),
        segment_id=int(segment_id),
        player_xy=player_xy,
        teammates_xy=teammates_xy,
        safe_zone=safe_zone,
        zoomed=zoomed,
        conf=round(float(conf), 4),
        viewport_norm=(round(ax0, 5), round(ay0, 5), round(ax1, 5), round(ay1, 5)),
        teammates_hues_deg=teammates_hues_deg,
    )
