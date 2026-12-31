"""伤害数字胶囊右斜边纯视觉定位模块 剔除胶囊外亮天与亮边避免背景取样反相"""

from __future__ import annotations

import cv2
import numpy as np

# 平行四边形右斜边经验斜率 对应约六十度倾斜外缘
_BEVEL_SLOPE = 0.58
# 搜索范围与输出最小宽度 兼顾一位数到五位数伤害且保留足够左侧背景参考
_MIN_BEVEL_BX = 18
_MIN_CROP_WIDTH = 48
_DEFAULT_DAMAGE_BBOX: tuple[int, int, int, int] = (39, -5, 132, 29)


def locate_damage_bbox(
    canonical_bgr: np.ndarray,
    anchor_x: int,
    anchor_y: int,
    *,
    default_bbox: tuple[int, int, int, int] = _DEFAULT_DAMAGE_BBOX,
) -> tuple[int, int, int, int]:
    """在规范画布上动态贴合伤害胶囊右斜边 定位失败或五位数宽栏安全回退默认框"""
    if canonical_bgr is None or canonical_bgr.ndim != 3 or canonical_bgr.shape[2] < 3:
        return (0, 0, 0, 0)

    h_img, w_img = canonical_bgr.shape[:2]
    ax = int(anchor_x)
    ay = int(anchor_y)
    dx1, dy1, dx2, dy2 = default_bbox
    x1 = max(0, min(w_img, ax + int(dx1)))
    y1 = max(0, min(h_img, ay + int(dy1)))
    x2_fb = max(x1, min(w_img, ax + int(dx2)))
    y2 = max(y1, min(h_img, ay + int(dy2)))
    fb_box = (x1, y1, x2_fb, y2)

    roi = canonical_bgr[y1:y2, x1:x2_fb, :3]
    rh, rw = roi.shape[:2]
    if rh < 20 or rw < 54:
        return fb_box

    # 第一步 从必在胶囊内部的左侧上下无字窄带与左缘估计稳健胶囊底色
    left_w = min(24, rw)
    pill_samples = np.concatenate(
        [
            roi[2:6, :left_w].reshape(-1, 3),
            roi[rh - 6 : rh - 2, :left_w].reshape(-1, 3),
            roi[2 : rh - 2, :2].reshape(-1, 3),
        ],
        axis=0,
    ).astype(np.float32)
    mid_ps = pill_samples.shape[0] // 2
    pill_bg = np.partition(pill_samples, mid_ps, axis=0)[mid_ps]

    # 第二步 沿右斜边斜率整行错切拉直 将六十度斜边对齐为竖直列
    rows = np.arange(rh, dtype=np.int32)
    shifts = np.round((rh - 1 - rows) * _BEVEL_SLOPE).astype(np.int32)
    max_s = int(shifts[0])
    dw = rw - max_s
    if dw < 28:
        return fb_box

    bx_lo = _MIN_BEVEL_BX
    bx_hi = dw - 3
    if bx_hi <= bx_lo:
        return fb_box

    # 第三步 竖直数字笔画防裁守卫 真实数字在单列跨越至少六行而斜边与亮天均不满足
    roi_g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tb_rows = np.concatenate([roi_g[2:6, :], roi_g[rh - 6 : rh - 2, :]], axis=0)
    tb_mid = tb_rows.shape[0] // 2
    tb_g = np.partition(tb_rows, tb_mid, axis=0)[tb_mid]
    dig_y0 = min(rh - 2, 10)
    dig_y1 = max(dig_y0 + 4, min(rh - 4, 27))
    mid_g = roi_g[dig_y0:dig_y1, :]
    stroke_rows = np.sum((mid_g >= 150.0) & ((mid_g - tb_g[None, :]) >= 35.0), axis=0)
    dig_col = stroke_rows >= 6

    min_bx_guard = bx_lo
    if rw >= 4:
        dig_col_2 = dig_col & (
            np.concatenate([[False], dig_col[:-1]])
            | np.concatenate([dig_col[1:], [False]])
        )
        rightmost_digit_x = 0
        gap = 0
        seen_digit = False
        for x in range(rw):
            if dig_col_2[x]:
                seen_digit = True
                rightmost_digit_x = x
                gap = 0
            elif seen_digit:
                gap += 1
                if gap >= 12:
                    break
        if rightmost_digit_x > 0:
            min_bx_guard = max(bx_lo, min(bx_hi, rightmost_digit_x))

    if min_bx_guard >= bx_hi:
        return fb_box

    # 第四步 联合亮脊线与胶囊底色阶跃响应在无字上下带及全高上锁定右斜边
    cols = np.arange(dw, dtype=np.int32)[None, :] + shifts[:, None]
    desk_bgr = roi[rows[:, None], cols, :].astype(np.float32)
    desk_gray = (
        0.114 * desk_bgr[:, :, 0]
        + 0.587 * desk_bgr[:, :, 1]
        + 0.299 * desk_bgr[:, :, 2]
    )

    d_c = desk_bgr[2 : rh - 2, :, :]
    d_max = np.maximum(desk_gray[2 : rh - 2, :], d_c[:, :, 2])
    n_r = d_max.shape[0]

    xs = np.arange(bx_lo, bx_hi, dtype=np.int32)
    core = d_max[:, xs]
    drop_l = np.maximum(core - d_max[:, xs - 2], core - d_max[:, xs - 3])
    drop_r = np.maximum(core - d_max[:, xs + 2], core - d_max[:, xs + 3])
    ridge_row = np.minimum(
        np.maximum(0.0, drop_l), np.maximum(0.0, drop_r)
    ) + 0.35 * np.maximum(0.0, drop_l)

    diff_l = d_c[:, xs - 3, :] - pill_bg[None, None, :]
    diff_r = d_c[:, xs + 2, :] - pill_bg[None, None, :]
    dist_l = np.sqrt(np.mean(diff_l * diff_l, axis=2))
    dist_r = np.sqrt(np.mean(diff_r * diff_r, axis=2))
    step_row = np.maximum(0.0, dist_r - dist_l)

    k30 = max(0, int(n_r * 0.30))
    k50 = n_r // 2
    part_rg = np.partition(ridge_row, (k30, k50), axis=0)
    ridge_score = part_rg[k30] + 0.5 * part_rg[k50]
    part_st = np.partition(step_row, (k30, k50), axis=0)
    step_score = part_st[k30] + 0.5 * part_st[k50]

    v_diff = np.abs(np.diff(core, axis=0))
    k75 = max(0, int((n_r - 1) * 0.75))
    smooth_pen = np.partition(v_diff, k75, axis=0)[k75]

    tb_comb = np.concatenate(
        [
            np.maximum(ridge_row[:5, :], step_row[:5, :]),
            np.maximum(ridge_row[-4:, :], step_row[-4:, :]),
        ],
        axis=0,
    )
    tb_k = tb_comb.shape[0] // 2
    tb_med = np.partition(tb_comb, tb_k, axis=0)[tb_k]
    inside_dist = np.partition(dist_l, k50, axis=0)[k50]

    score = (
        np.maximum(ridge_score, 0.9 * step_score)
        + 0.4 * tb_med
        - 0.35 * smooth_pen
        - 0.5 * np.maximum(0.0, inside_dist - 35.0)
    )
    valid = (xs >= min_bx_guard) & (tb_med >= 14.0) & (score >= 16.0)
    if not np.any(valid):
        return fb_box

    bi = int(np.argmax(np.where(valid, score, -1e9)))
    best_bx = int(xs[bi])
    cut_w = max(_MIN_CROP_WIDTH, min(rw, best_bx + max_s))
    return (x1, y1, x1 + cut_w, y2)
