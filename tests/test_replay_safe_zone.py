"""缩圈轮次切分与全程零大地图键安全区重建单元测试"""

from __future__ import annotations

import math
import unittest

import cv2
import numpy as np

from replay.atlas import (
    MapAnchor,
    MapAtlasPyramid,
    MapTrackPoint,
    RingWindow,
    get_ring_radius_norm,
    load_map_calibration,
    resolve_map_calib,
)
from replay.minimap_vo import VoStep, estimate_trajectory_odometry
from replay.safe_zone_solver import (
    attach_safe_zones_to_track,
    detect_minimap_guide_ray,
    infer_ring_windows_from_clock,
    reconstruct_safe_zones_from_minimap,
)
from tests._replay_fixtures import _make_synthetic_atlas, _render_synthetic_minimap


class TestReplaySafeZone(unittest.TestCase):
    def test_infer_ring_windows_from_clock(self) -> None:
        t_secs: list[float] = []
        clks: list[int | None] = []
        closings: list[bool] = []
        # 模拟三轮完整等待与缩圈倒计时序列
        cur_t = 10.0
        for wait_s, close_s in ((120, 220), (120, 90), (95, 45)):
            for k in range(0, wait_s, 10):
                t_secs.append(cur_t)
                clks.append(wait_s - k)
                closings.append(False)
                cur_t += 10.0
            for k in range(0, close_s, 10):
                t_secs.append(cur_t)
                clks.append(close_s - k)
                closings.append(True)
                cur_t += 10.0
        wins = infer_ring_windows_from_clock(t_secs, clks, closings)
        self.assertEqual([w.round_idx for w in wins], [1, 2, 3])
        self.assertTrue(all(w.t_close is not None and w.t_start < w.t_close < w.t_end for w in wins))
        # 若显式传入圈号序列 即使缺少首轮开局也应按实测圈号准确锚定
        phases = [3 if t < 400.0 else 4 for t in t_secs[:40]]
        wins_ph = infer_ring_windows_from_clock(t_secs[:40], clks[:40], closings[:40], ring_phases=phases)
        self.assertGreaterEqual(len(wins_ph), 1)
        self.assertEqual(wins_ph[0].round_idx, 3)

    def test_zero_m_safe_zone_reconstruction_and_honest_none(self) -> None:
        atlas = _make_synthetic_atlas(1024, seed=91)
        pyr = MapAtlasPyramid.from_image(atlas)
        calib = resolve_map_calib(load_map_calibration(), "worlds_edge")
        r2 = float(get_ring_radius_norm(calib, 2) or 0.144265)
        span_norm = 830.0 / 4096.0
        npp = span_norm / 96.0
        gt_cx, gt_cy = 0.56, 0.44

        # 构造环绕安全区移动的合成轨迹 同时渲染亮灰安全区圆盘与圈外橙色引导线
        n = 32
        t_secs = [float(i * 4.0) for i in range(n)]
        gt_xy: list[tuple[float, float]] = []
        frames_mixed: list[np.ndarray] = []
        frames_clean: list[np.ndarray] = []
        for i in range(n):
            theta = -0.9 + 2.2 * (i / float(n - 1))
            rad_p = r2 * (1.55 if i < n // 2 else 0.88)
            px = gt_cx + rad_p * math.cos(theta)
            py = gt_cy + rad_p * math.sin(theta)
            gt_xy.append((px, py))
            mm_clean = _render_synthetic_minimap(atlas, px, py, span_norm, rotate=False)
            frames_clean.append(mm_clean if (i % 2 == 0) else cv2.cvtColor(mm_clean, cv2.COLOR_BGR2GRAY))

            mm = mm_clean.copy()
            yy, xx = np.ogrid[:96, :96]
            wx = px + (xx - 47.5) * npp
            wy = py + (yy - 47.5) * npp
            inside = np.hypot(wx - gt_cx, wy - gt_cy) <= r2
            mm_f = mm.astype(np.float32)
            mm_f[inside] = np.clip(mm_f[inside] + 34.0, 0.0, 255.0)
            mm = mm_f.astype(np.uint8)
            d_c = math.hypot(gt_cx - px, gt_cy - py)
            if d_c > r2 + 0.01:
                ux = (gt_cx - px) / d_c
                uy = (gt_cy - py) / d_c
                len_px = min(40.0, (d_c - r2) / npp)
                x1 = int(round(47.5 + 9.0 * ux))
                y1 = int(round(47.5 + 9.0 * uy))
                x2 = int(round(47.5 + max(12.0, len_px) * ux))
                y2 = int(round(47.5 + max(12.0, len_px) * uy))
                cv2.line(mm, (x1, y1), (x2, y2), (30, 145, 245), 1, cv2.LINE_AA)
            # 模拟底座每 8 秒一帧彩色其余灰度的混合缓冲流
            frames_mixed.append(mm if (i % 2 == 0) else cv2.cvtColor(mm, cv2.COLOR_BGR2GRAY))

        vo_steps = [
            VoStep(
                t=t,
                segment_id=0,
                dx_px=0.0,
                dy_px=0.0,
                cum_x_px=0.0,
                cum_y_px=0.0,
                confidence=0.9,
                inliers=24,
                psr=12.0,
                dt=4.0,
                method="fft",
                state="locked",
            )
            for t in t_secs
        ]
        from preprocess.map_register import MapTrackPoint

        trk = [MapTrackPoint(t=t, segment_id=0, minimap_xy=xy, minimap_conf=0.9, minimap_state="locked") for t, xy in zip(t_secs, gt_xy)]
        wins = [RingWindow(round_idx=2, t_start=0.0, t_close=60.0, t_end=t_secs[-1])]

        szs = reconstruct_safe_zones_from_minimap(frames_mixed, trk, vo_steps, pyr, calib, ring_windows=wins)
        self.assertEqual(len(szs), 1)
        self.assertEqual(szs[0].round_idx, 2)
        self.assertAlmostEqual(szs[0].r, r2, places=4)
        self.assertLess(math.hypot(szs[0].cx - gt_cx, szs[0].cy - gt_cy), 0.008)

        attached = attach_safe_zones_to_track(trk, szs)
        self.assertTrue(all(p.safe_zone is not None and p.safe_zone["round"] == 2 for p in attached))

        # 无安全区覆盖的纯地形小地图必须诚实返回空列表 绝不编造假安全区
        szs_empty = reconstruct_safe_zones_from_minimap(frames_clean, trk, vo_steps, pyr, calib, ring_windows=wins)
        self.assertEqual(szs_empty, [])

        # 顺带验证单帧极坐标引导线检测器准确度
        ag = cv2.cvtColor(frames_clean[0], cv2.COLOR_BGR2GRAY).astype(np.float32)
        ang, sc, ratio, _ = detect_minimap_guide_ray(frames_mixed[0], ag, frames_clean[0])
        gt_ang = math.degrees(math.atan2(gt_cx - gt_xy[0][0], -(gt_cy - gt_xy[0][1]))) % 360.0
        ang_err = abs(((ang - gt_ang + 180.0) % 360.0) - 180.0)
        self.assertGreater(sc, 80.0)
        self.assertGreater(ratio, 2.0)
        self.assertLess(ang_err, 5.0)


if __name__ == "__main__":
    unittest.main()
