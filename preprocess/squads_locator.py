"""剩余小队数语言无关纯视觉定位模块 通过胶囊左斜边与字间距暗沟动态定框"""

from __future__ import annotations

import cv2
import numpy as np

# 规范画布下左斜边相对玩家图标的水平搜索范围 覆盖简中 繁中 英文 日韩等语种
_BEVEL_MIN_DX = -256
_BEVEL_MAX_DX = -170
# 数字与右侧语言标签之间暗沟的合法区间 避免误锁英文标签内部词间空格
_GAP_MIN_DX = -205
_GAP_MAX_DX = -142
# 平行四边形左斜边的经验横纵斜率 对应约六十度倾斜边框
_BEVEL_SLOPE = 0.58


def locate_remaining_squads_bbox(
    canonical_bgr: np.ndarray,
    anchor_x: int,
    anchor_y: int,
    *,
    default_bbox: tuple[int, int, int, int] = (-220, -3, -174, 28),
) -> tuple[int, int, int, int]:
    """在规范画布上动态定位剩余小队数字框 无法稳定定位时回退默认相对框"""
    if canonical_bgr is None or canonical_bgr.ndim != 3 or canonical_bgr.shape[2] < 3:
        return (0, 0, 0, 0)

    h, w = canonical_bgr.shape[:2]
    ax = int(anchor_x)
    ay = int(anchor_y)
    dx1, dy1, dx2, dy2 = default_bbox
    y1 = max(0, min(h, ay + int(dy1)))
    y2 = max(y1, min(h, ay + int(dy2)))
    fb_box = (
        max(0, min(w, ax + int(dx1))),
        y1,
        max(0, min(w, ax + int(dx2))),
        y2,
    )
    if y2 - y1 < 16 or w < 160:
        return fb_box

    by1 = max(0, ay - 4)
    by2 = min(h, ay + 29)
    bh = by2 - by1
    if bh < 16:
        return fb_box

    x_lo = max(12, ax + _BEVEL_MIN_DX)
    x_hi = min(w - 72, ax + _BEVEL_MAX_DX)
    n_cand = x_hi - x_lo
    if n_cand <= 10:
        return fb_box

    # 第一步 沿胶囊左斜边斜率整行错切拉直 向量化提取连贯亮脊线得分
    gray = cv2.cvtColor(canonical_bgr[by1:by2, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
    mid_r = bh // 2
    pad = 4
    xs = np.arange(x_lo - pad, x_hi + pad, dtype=np.int32)
    rows = np.arange(bh, dtype=np.int32)
    shifts = np.round((rows - mid_r) * _BEVEL_SLOPE).astype(np.int32)
    sample_x = np.clip(xs[None, :] - shifts[:, None], 0, w - 1)
    deskew = gray[rows[:, None], sample_x]

    core = deskew[:, pad : pad + n_cand]
    left2 = deskew[:, pad - 2 : pad - 2 + n_cand]
    left3 = deskew[:, pad - 3 : pad - 3 + n_cand]
    right2 = deskew[:, pad + 2 : pad + 2 + n_cand]
    right3 = deskew[:, pad + 3 : pad + 3 + n_cand]

    drop_r = np.maximum(core - right2, core - right3)
    drop_l = np.maximum(core - left2, core - left3)
    row_bevel = np.maximum(0.0, drop_r) + 0.35 * np.maximum(0.0, drop_l)
    k35 = max(0, int(bh * 0.35))
    k50 = bh // 2
    part_b = np.partition(row_bevel, (k35, k50), axis=0)
    v_diff = np.abs(np.diff(core, axis=0))
    k75 = max(0, int((bh - 1) * 0.75))
    smooth_pen = np.partition(v_diff, k75, axis=0)[k75]
    bevel_score = part_b[k35] + 0.5 * part_b[k50] - 0.5 * smooth_pen

    # 排除吃毒外红框斜线与背景伪边缘 若候选右侧数字区内藏着更强斜边则直接否决
    bev_padded = np.concatenate([bevel_score, np.full(36, -1e9, dtype=np.float32)])
    inner_offs = np.arange(8, 35, dtype=np.int32)
    inner_max_bev = bev_padded[np.arange(n_cand)[:, None] + inner_offs[None, :]].max(axis=1)

    # 第二步 仅在有效横带内计算列方向前景字迹能量 降低整幅画布开销
    sx0 = max(0, x_lo - 8)
    sx1 = min(w, ax - 8)
    sw = sx1 - sx0
    if sw < 80:
        return fb_box

    dy1 = max(0, ay + 1)
    dy2 = min(h, ay + 25)
    dy_band = canonical_bgr[dy1:dy2, sx0:sx1, :3].astype(np.float32)
    dh = dy_band.shape[0]
    if dh < 8:
        return fb_box

    bg_top = canonical_bgr[max(0, ay - 3) : max(1, ay - 1), sx0:sx1, :3]
    bg_bot = canonical_bgr[min(h - 2, ay + 26) : min(h, ay + 28), sx0:sx1, :3]
    bg_arr = np.concatenate([bg_top, bg_bot], axis=0).astype(np.float32)
    bg_arr.sort(axis=0)
    mid_bg = bg_arr.shape[0] // 2
    col_bg = 0.5 * (bg_arr[max(0, mid_bg - 1)] + bg_arr[mid_bg])
    diff_fg = dy_band - col_bg[None, :, :]
    fg_dist = np.sqrt(np.mean(diff_fg * diff_fg, axis=2))
    bright_fg = np.maximum(0.0, dy_band.mean(axis=2) - col_bg.mean(axis=1)[None, :])
    fg_comb = 0.5 * fg_dist + 0.5 * bright_fg
    k85 = min(dh - 1, int(dh * 0.85))
    col_ink = np.partition(fg_comb, k85, axis=0)[k85]

    # 第三步 用九像素滑动均值找数字与右侧标签之间的宽暗沟 避开两位数内部窄缝
    cs = np.concatenate([[0.0], np.cumsum(col_ink, dtype=np.float64)])
    ma9 = np.full(sw, 1e9, dtype=np.float32)
    if sw >= 9:
        ma9[4 : sw - 4] = ((cs[9:] - cs[:-9]) / 9.0).astype(np.float32)
    ma6_lm = np.zeros(sw, dtype=np.float32)
    if sw >= 8:
        ma6_lm[: sw - 7] = ((cs[8:] - cs[2 : sw - 5]) / 6.0).astype(np.float32)

    valid_mask = (bevel_score > 0.0) & (inner_max_bev < np.maximum(bevel_score * 0.85, 22.0))
    if not np.any(valid_mask):
        return fb_box

    idx_cand = np.flatnonzero(valid_mask)
    cx_rel = (x_lo - sx0) + idx_cand

    # 校验首位数字紧贴左斜边内侧 排除偏左外饰斜条
    first_offs = np.arange(9, 29, dtype=np.int32)
    first_mat = col_ink[np.clip(cx_rel[:, None] + first_offs[None, :], 0, sw - 1)]
    first_peaks = np.partition(first_mat, 16, axis=1)[:, 16]

    dig_offs = np.arange(9, 52, dtype=np.int32)
    dig_mat = col_ink[np.clip(cx_rel[:, None] + dig_offs[None, :], 0, sw - 1)]
    dig_peaks = np.partition(dig_mat, 36, axis=1)[:, 36]

    # 在合法水平区间内搜索数字与语言标签之间的暗沟中心
    gx_offs = np.arange(34, 66, dtype=np.int32)
    gx_abs_mat = (sx0 + cx_rel[:, None]) + gx_offs[None, :]
    gx_rel_mat = np.clip(cx_rel[:, None] + gx_offs[None, :], 0, sw - 1)
    gap_mat = np.where(
        (gx_abs_mat >= ax + _GAP_MIN_DX) & (gx_abs_mat <= ax + _GAP_MAX_DX),
        ma9[gx_rel_mat],
        1e9,
    )
    gap_rel = np.argmin(gap_mat, axis=1)
    gap_vals = gap_mat[np.arange(len(idx_cand)), gap_rel]
    gap_xs_rel = cx_rel + gx_offs[gap_rel]

    # 确认暗沟右侧确实存在语言标签文字笔画
    lbl_offs = np.arange(6, 46, dtype=np.int32)
    lbl_mat = col_ink[np.clip(gap_xs_rel[:, None] + lbl_offs[None, :], 0, sw - 1)]
    lbl_inks = np.partition(lbl_mat, 31, axis=1)[:, 31]

    lm_inks = ma6_lm[cx_rel]
    bev_v = bevel_score[idx_cand]
    gap_ratios = gap_vals / np.maximum(dig_peaks, 1.0)

    ok_cand = (
        (first_peaks >= 18.0)
        & (dig_peaks >= 18.0)
        & (lbl_inks >= 15.0)
        & (gap_vals < 1e8)
        & (gap_ratios <= 0.35)
    )
    if not np.any(ok_cand):
        return fb_box

    totals = (
        bev_v
        + 1.8 * np.minimum(first_peaks, 80.0)
        + 1.2 * np.minimum(dig_peaks, 80.0)
        + 1.5 * np.minimum(lbl_inks, 80.0)
        - 260.0 * gap_ratios
        - 1.8 * lm_inks
    )
    totals = np.where(ok_cand, totals, -1e9)
    bi = int(np.argmax(totals))
    if float(totals[bi]) < 20.0:
        return fb_box

    best_xm = sx0 + int(cx_rel[bi])
    best_gx = sx0 + int(gap_xs_rel[bi])
    x1 = max(0, best_xm + 3)
    x2 = min(w, max(best_xm + 36, best_gx + 1))
    if x2 - x1 < 20:
        return fb_box
    return (x1, y1, x2, y2)
