"""小地图配准 飞塔维特比重连 轨迹融合与跨图变体盲认单元测试"""

from __future__ import annotations

import math
import unittest

import cv2
import numpy as np

from replay.atlas import FullMapAnchor, MapAnchor, MapAtlasPyramid, load_map_calibration, resolve_map_calib
from replay.map_identifier import identify_map_from_minimap
from replay.minimap_register import _smooth_anchor_scales, is_minimap_steady_96, register_vo_mosaic_to_map
from replay.minimap_vo import VoStep, estimate_trajectory_odometry
from replay.safe_zone_solver import infer_ring_windows_from_clock
from replay.track_fusion import fuse_vo_and_anchors
from tests._replay_fixtures import _make_synthetic_atlas, _render_synthetic_minimap


class TestReplayRegister(unittest.TestCase):
    def test_register_vo_mosaic_fixed_and_rotating_closure(self) -> None:
        atlas = _make_synthetic_atlas(1024, seed=31)
        pyr = MapAtlasPyramid.from_image(atlas)
        calib = resolve_map_calib(load_map_calibration(), "worlds_edge")
        span_norm = 830.0 / 4096.0

        # 生成 36 帧折线轨迹 覆盖平滑移动与转弯
        n = 36
        t_secs = [float(i * 2.0) for i in range(n)]
        gt_xy: list[tuple[float, float]] = []
        hdgs: list[float] = []
        for i in range(n):
            frac = i / float(n - 1)
            nx = 0.28 + 0.34 * frac
            ny = 0.65 - 0.26 * math.sin(frac * math.pi * 0.85)
            gt_xy.append((nx, ny))
            hdgs.append(float((35.0 + 9.0 * i) % 360.0))

        # 固定北模式 96x96 灰度输入端到端零 M 闭环验证
        frames_fix_gray = [
            cv2.cvtColor(_render_synthetic_minimap(atlas, nx, ny, span_norm, rotate=False), cv2.COLOR_BGR2GRAY)
            for nx, ny in gt_xy
        ]
        vo_fix = estimate_trajectory_odometry(frames_fix_gray, t_secs, [0] * n, minimap_rotate=False)
        anc_fix = register_vo_mosaic_to_map(
            frames_fix_gray, vo_fix, pyr, calib, minimap_rotate=False, max_anchors=8, local_refine_interval_sec=20.0
        )
        self.assertGreaterEqual(len(anc_fix), 2)
        trk_fix = fuse_vo_and_anchors(vo_fix, anc_fix, calib)
        errs_fix = [
            math.hypot(p.minimap_xy[0] - gx, p.minimap_xy[1] - gy)
            for p, (gx, gy) in zip(trk_fix, gt_xy)
            if p.minimap_xy is not None
        ]
        self.assertEqual(len(errs_fix), n)
        self.assertLess(float(np.median(errs_fix)), 0.012)
        self.assertTrue(all(p.safe_zone is None for p in trk_fix))

        # 旋转小地图模式 96x96 BGR 字节流输入端到端零 M 闭环验证
        frames_rot_jpg: list[bytes] = []
        for (nx, ny), hdg in zip(gt_xy, hdgs):
            mm_r = _render_synthetic_minimap(atlas, nx, ny, span_norm, heading_deg=hdg, rotate=True)
            _, enc = cv2.imencode(".jpg", mm_r, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            frames_rot_jpg.append(bytes(enc))
        vo_rot = estimate_trajectory_odometry(frames_rot_jpg, t_secs, [0] * n, headings_deg=hdgs, minimap_rotate=True)
        anc_rot = register_vo_mosaic_to_map(
            frames_rot_jpg, vo_rot, pyr, calib, headings_deg=hdgs, minimap_rotate=True, max_anchors=8, local_refine_interval_sec=20.0
        )
        self.assertGreaterEqual(len(anc_rot), 2)
        trk_rot = fuse_vo_and_anchors(vo_rot, anc_rot, calib)
        errs_rot = [
            math.hypot(p.minimap_xy[0] - gx, p.minimap_xy[1] - gy)
            for p, (gx, gy) in zip(trk_rot, gt_xy)
            if p.minimap_xy is not None
        ]
        self.assertEqual(len(errs_rot), n)
        self.assertLess(float(np.median(errs_rot)), 0.015)

    def test_fuse_segments_skydive_lost_and_honest_null(self) -> None:
        calib = resolve_map_calib(load_map_calibration(), "worlds_edge")
        # 构造 3 个分段 段 0 有锚点含跳伞 段 1 无锚点应诚实置 lost 段 2 复活有独立锚点与观测安全区
        vo_steps = [
            VoStep(t=0.0, segment_id=0, dx_px=None, dy_px=None, cum_x_px=0.0, cum_y_px=0.0, method="init", state="init", confidence=1.0, inliers=0, psr=0.0, dt=0.0),
            VoStep(t=1.0, segment_id=0, dx_px=2.0, dy_px=0.0, cum_x_px=2.0, cum_y_px=0.0, method="lk_ransac", state="locked", confidence=0.9, inliers=20, psr=0.0, dt=1.0),
            VoStep(t=2.0, segment_id=0, dx_px=2.0, dy_px=0.0, cum_x_px=4.0, cum_y_px=0.0, method="lk_ransac", state="locked", confidence=0.9, inliers=20, psr=0.0, dt=1.0),
            VoStep(t=50.0, segment_id=1, dx_px=None, dy_px=None, cum_x_px=0.0, cum_y_px=0.0, method="init", state="init", confidence=1.0, inliers=0, psr=0.0, dt=0.0),
            VoStep(t=51.0, segment_id=1, dx_px=1.0, dy_px=1.0, cum_x_px=1.0, cum_y_px=1.0, method="lk_ransac", state="locked", confidence=0.9, inliers=20, psr=0.0, dt=1.0),
            VoStep(t=100.0, segment_id=2, dx_px=None, dy_px=None, cum_x_px=0.0, cum_y_px=0.0, method="init", state="init", confidence=1.0, inliers=0, psr=0.0, dt=0.0),
            VoStep(t=101.0, segment_id=2, dx_px=0.0, dy_px=3.0, cum_x_px=0.0, cum_y_px=3.0, method="lk_ransac", state="locked", confidence=0.9, inliers=20, psr=0.0, dt=1.0),
        ]
        anchors = [
            MapAnchor(t=2.0, segment_id=0, xy=(0.30, 0.40), conf=0.85, source="minimap_global", frame_idx=2),
            FullMapAnchor(
                t=100.0,
                segment_id=2,
                player_xy=(0.70, 0.75),
                teammates_xy=[(0.71, 0.76)],
                safe_zone={"cx": 0.65, "cy": 0.65, "r": 0.15},
                zoomed=False,
                conf=0.90,
                viewport_norm=(0.0, 0.0, 1.0, 1.0),
            ),
        ]
        skydive_mask = [True, False, False, False, False, False, False]
        trk = fuse_vo_and_anchors(vo_steps, anchors, calib, skydive_mask=skydive_mask)
        self.assertEqual(len(trk), len(vo_steps))
        self.assertEqual(trk[0].minimap_state, "skydive")
        self.assertIsNone(trk[0].minimap_xy)
        self.assertEqual(trk[0].minimap_conf, 0.0)
        self.assertEqual(trk[2].minimap_state, "locked")
        self.assertIsNone(trk[2].safe_zone)
        # 段 1 无锚点 必须诚实输出 lost 且坐标为空
        self.assertEqual(trk[3].minimap_state, "lost")
        self.assertIsNone(trk[3].minimap_xy)
        self.assertEqual(trk[4].minimap_state, "lost")
        self.assertIsNone(trk[4].minimap_xy)
        # 段 2 独立锚定到目标坐标且携带观测安全区
        self.assertEqual(trk[5].minimap_state, "locked")
        self.assertIsNotNone(trk[5].minimap_xy)
        assert trk[5].minimap_xy is not None
        self.assertAlmostEqual(trk[5].minimap_xy[0], 0.70, places=3)
        self.assertIsNotNone(trk[5].safe_zone)

    def test_auto_inherit_vo_rotate_heading_and_seed_anchors(self) -> None:
        atlas = _make_synthetic_atlas(1024, seed=73)
        pyr = MapAtlasPyramid.from_image(atlas)
        calib = resolve_map_calib(load_map_calibration(), "worlds_edge")
        span_norm = 830.0 / 4096.0
        n = 30
        t_secs = [float(i * 2.0) for i in range(n)]
        gt_xy = [(0.30 + 0.30 * (i / float(n - 1)), 0.62 - 0.18 * math.sin(i / float(n - 1) * math.pi)) for i in range(n)]
        hdgs = [float((20.0 + 6.0 * i) % 360.0) for i in range(n)]
        frames_rot = [_render_synthetic_minimap(atlas, nx, ny, span_norm, heading_deg=h, rotate=True) for (nx, ny), h in zip(gt_xy, hdgs)]
        # 人为挖空中间连续 4 帧指南针读数 验证 VO 连续融合朝向并自动透传给配准器
        hdgs_gapped: list[float | None] = list(hdgs)
        for k in range(10, 14):
            hdgs_gapped[k] = None
        vo_rot = estimate_trajectory_odometry(frames_rot, t_secs, [0] * n, headings_deg=hdgs_gapped, minimap_rotate=True)
        self.assertTrue(all(s.minimap_rotate is True for s in vo_rot))
        self.assertTrue(all(s.heading_deg is not None for s in vo_rot))
        seed = [MapAnchor(t=0.0, segment_id=0, xy=gt_xy[0], conf=0.92, source="fullmap_m", frame_idx=0)]
        # 不显式传 minimap_rotate 和 headings_deg 仍应自动继承 VO 结果并结合种子完成全段配准
        ancs = register_vo_mosaic_to_map(frames_rot, vo_rot, pyr, calib, seed_anchors=seed, max_anchors=8, local_refine_interval_sec=16.0)
        self.assertGreaterEqual(len(ancs), 3)
        trk = fuse_vo_and_anchors(vo_rot, ancs, calib)
        errs = [math.hypot(p.minimap_xy[0] - gx, p.minimap_xy[1] - gy) for p, (gx, gy) in zip(trk, gt_xy) if p.minimap_xy is not None]
        self.assertEqual(len(errs), n)
        self.assertLess(float(np.median(errs)), 0.015)

    def test_p11_steady_check_auto_map_id_grad_fallback_and_similarity_closure(self) -> None:
        # 验证极轻量平稳帧差检测
        g1 = np.full((96, 96), 60, dtype=np.uint8)
        g2 = g1.copy()
        g2[30:50, 30:50] = 63
        g3 = np.full((96, 96), 140, dtype=np.uint8)
        ok_s, mad_s = is_minimap_steady_96(g1, g2)
        ok_m, mad_m = is_minimap_steady_96(g1, g3)
        self.assertTrue(ok_s)
        self.assertLess(mad_s, 3.0)
        self.assertFalse(ok_m)
        self.assertGreater(mad_m, 40.0)

        # 验证三张不同合成底图上的盲认地图 VO 链判别与亮度反相雪地梯度回退
        atlas_a = _make_synthetic_atlas(1024, seed=101)
        atlas_b = _make_synthetic_atlas(1024, seed=202)
        atlas_c = _make_synthetic_atlas(1024, seed=303)
        cands = {
            "worlds_edge": MapAtlasPyramid.from_image(atlas_a),
            "olympus": MapAtlasPyramid.from_image(atlas_b),
            "storm_point": MapAtlasPyramid.from_image(atlas_c),
        }
        calib_doc = load_map_calibration()
        we_cal = resolve_map_calib(calib_doc, "worlds_edge")
        span_norm = 830.0 / 4096.0
        n = 14
        ts = [float(i * 4.0) for i in range(n)]
        gt_xy = [(0.30 + 0.28 * (i / float(n - 1)), 0.40 + 0.14 * math.sin(i * 0.35)) for i in range(n)]
        frames = [_render_synthetic_minimap(atlas_a, nx, ny, span_norm, rotate=False) for nx, ny in gt_xy]
        vo = estimate_trajectory_odometry(frames, ts, [0] * n, minimap_rotate=False)
        pred_slug, pred_sc = identify_map_from_minimap(frames, vo, cands, calib_doc, max_keyframes=6)
        self.assertEqual(pred_slug, "worlds_edge")
        self.assertGreater(pred_sc, 0.50)

        # 模拟冬季雪地极端亮度反相 原始彩色亮度链必然失效但梯度幅值回退应准确锁定原图
        inv_frames = [(255 - f).astype(np.uint8) for f in frames]
        vo_inv = estimate_trajectory_odometry(inv_frames, ts, [0] * n, minimap_rotate=False)
        anc_inv = register_vo_mosaic_to_map(inv_frames, vo_inv, cands["worlds_edge"], we_cal, max_anchors=8)
        self.assertGreaterEqual(len(anc_inv), 2)
        self.assertTrue(any(a.source == "minimap_grad" for a in anc_inv))
        trk_inv = fuse_vo_and_anchors(vo_inv, anc_inv, we_cal)
        errs_inv = [math.hypot(p.minimap_xy[0] - gx, p.minimap_xy[1] - gy) for p, (gx, gy) in zip(trk_inv, gt_xy) if p.minimap_xy is not None]
        self.assertLess(float(np.median(errs_inv)), 0.015)

        # 验证有界二维相似闭合能削平带系统性角偏的弧形漂移
        ang_bias = math.radians(3.5)
        cb, sb = math.cos(ang_bias), math.sin(ang_bias)
        s_px = 4096.0 * 96.0 / 830.0
        vo_biased: list[VoStep] = []
        for i, (nx, ny) in enumerate(gt_xy):
            dx_true = (nx - gt_xy[0][0]) * s_px
            dy_true = (ny - gt_xy[0][1]) * s_px
            cx_b = cb * dx_true - sb * dy_true
            cy_b = sb * dx_true + cb * dy_true
            vo_biased.append(
                VoStep(
                    t=ts[i],
                    segment_id=0,
                    dx_px=0.0,
                    dy_px=0.0,
                    cum_x_px=cx_b,
                    cum_y_px=cy_b,
                    confidence=0.95,
                    inliers=28,
                    psr=15.0,
                    dt=4.0,
                    method="lk_rigid",
                    state="locked",
                )
            )
        end_ancs = [
            MapAnchor(t=ts[0], segment_id=0, xy=gt_xy[0], conf=0.95, source="fullmap_m", frame_idx=0, sz4k=830.0),
            MapAnchor(t=ts[-1], segment_id=0, xy=gt_xy[-1], conf=0.95, source="fullmap_m", frame_idx=n - 1, sz4k=830.0),
        ]
        trk_sim = fuse_vo_and_anchors(vo_biased, end_ancs, we_cal)
        mid_errs = [math.hypot(p.minimap_xy[0] - gx, p.minimap_xy[1] - gy) for p, (gx, gy) in zip(trk_sim, gt_xy) if p.minimap_xy is not None]
        self.assertLess(max(mid_errs), 0.004)

    def test_m6_field_outlier_fullmap_pruning_and_ring_closing_flicker_guard(self) -> None:
        we_cal = resolve_map_calib(load_map_calibration(), "worlds_edge")
        n = 12
        ts = [float(i * 10.0) for i in range(n)]
        s_px = 4096.0 * 96.0 / 830.0
        gt_xy = [(0.30 + 0.015 * i, 0.45) for i in range(n)]
        vo = [
            VoStep(
                t=ts[i],
                segment_id=0,
                dx_px=0.0,
                dy_px=0.0,
                cum_x_px=(gt_xy[i][0] - gt_xy[0][0]) * s_px,
                cum_y_px=0.0,
                confidence=0.95,
                inliers=26,
                psr=14.0,
                dt=10.0,
                method="lk_ransac",
                state="locked",
            )
            for i in range(n)
        ]
        # 验证离群低置信大地图锚点在融合前被自动裁剪不拉偏轨迹
        ancs = [
            MapAnchor(t=ts[0], segment_id=0, xy=gt_xy[0], conf=0.82, source="minimap_global", frame_idx=0, sz4k=830.0),
            MapAnchor(t=ts[3], segment_id=0, xy=gt_xy[3], conf=0.80, source="minimap_local", frame_idx=3, sz4k=830.0),
            MapAnchor(t=ts[6], segment_id=0, xy=(0.92, 0.12), conf=0.45, source="fullmap_m", frame_idx=6, sz4k=None),
            MapAnchor(t=ts[9], segment_id=0, xy=gt_xy[9], conf=0.81, source="minimap_local", frame_idx=9, sz4k=830.0),
            MapAnchor(t=ts[11], segment_id=0, xy=gt_xy[11], conf=0.84, source="minimap_local", frame_idx=11, sz4k=830.0),
        ]
        trk = fuse_vo_and_anchors(vo, ancs, we_cal)
        errs = [math.hypot(p.minimap_xy[0] - gx, p.minimap_xy[1] - gy) for p, (gx, gy) in zip(trk, gt_xy) if p.minimap_xy is not None]
        self.assertLess(max(errs), 0.008)

        # 验证缩圈中段两帧状态闪烁与空值帧不会把第一轮误拆成两轮
        t_seq = [float(i) for i in range(120)]
        clk_seq: list[int | None] = []
        cl_seq: list[bool | None] = []
        for i in range(120):
            if i < 30:
                clk_seq.append(30 - i)
                cl_seq.append(False)
            elif i < 90:
                clk_seq.append(240 - (i - 30))
                if i in (45, 46):
                    cl_seq.append(False)
                elif i in (55, 56):
                    cl_seq.append(None)
                else:
                    cl_seq.append(True)
            else:
                clk_seq.append(120 - (i - 90))
                cl_seq.append(False)
        wins = infer_ring_windows_from_clock(t_seq, clk_seq, cl_seq, ring_phases=[1] * 90 + [2] * 30)
        self.assertEqual([w.round_idx for w in wins], [1, 2])
        self.assertGreaterEqual(wins[1].t_start, 89.0)

    def test_redeploy_break_recovery_and_sibling_variant_auto_map_id(self) -> None:
        calib_doc = load_map_calibration()
        we_cal = resolve_map_calib(calib_doc, "worlds_edge")
        n = 14
        ts = [float(i * 10.0) for i in range(n)]
        s_px = 4096.0 * 96.0 / 830.0
        # 模拟第 7 步后乘坐跳伞塔瞬移 160 米而里程计丢位移 后续三锚点应重连且单点假峰仍被拒
        gt_xy = [(0.30 + 0.01 * i, 0.45) if i < 7 else (0.37 + 0.08 + 0.01 * (i - 7), 0.45) for i in range(n)]
        vo = [
            VoStep(
                t=ts[i],
                segment_id=0,
                dx_px=0.0,
                dy_px=0.0,
                cum_x_px=(0.01 * i) * s_px,
                cum_y_px=0.0,
                confidence=0.95,
                inliers=26,
                psr=14.0,
                dt=10.0,
                method="lk_ransac",
                state="locked",
            )
            for i in range(n)
        ]
        ancs = [
            MapAnchor(t=ts[0], segment_id=0, xy=gt_xy[0], conf=0.84, source="minimap_global", frame_idx=0, sz4k=830.0),
            MapAnchor(t=ts[3], segment_id=0, xy=gt_xy[3], conf=0.84, source="minimap_local", frame_idx=3, sz4k=830.0),
            MapAnchor(t=ts[6], segment_id=0, xy=gt_xy[6], conf=0.84, source="minimap_local", frame_idx=6, sz4k=830.0),
            MapAnchor(t=ts[8], segment_id=0, xy=gt_xy[8], conf=0.86, source="minimap_global", frame_idx=8, sz4k=512.0),
            MapAnchor(t=ts[10], segment_id=0, xy=gt_xy[10], conf=0.88, source="minimap_global", frame_idx=10, sz4k=512.0),
            MapAnchor(t=ts[13], segment_id=0, xy=gt_xy[13], conf=0.88, source="minimap_global", frame_idx=13, sz4k=512.0),
        ]
        trk = fuse_vo_and_anchors(vo, ancs, we_cal)
        tail_errs = [math.hypot(trk[i].minimap_xy[0] - gt_xy[i][0], trk[i].minimap_xy[1] - gt_xy[i][1]) for i in (8, 10, 13)]
        self.assertLess(max(tail_errs), 0.008)

        # 验证跨图盲认同时包含同图变体时不互相抵消领先裕度
        atlas_bm = _make_synthetic_atlas(1024, seed=404)
        atlas_we = _make_synthetic_atlas(1024, seed=505)
        atlas_bm_uh = np.clip(atlas_bm.astype(np.int16) + 3, 0, 255).astype(np.uint8)
        cands = {
            "broken_moon": MapAtlasPyramid.from_image(atlas_bm),
            "broken_moon__uh": MapAtlasPyramid.from_image(atlas_bm_uh),
            "worlds_edge": MapAtlasPyramid.from_image(atlas_we),
        }
        span_norm_t0 = 696.0 / 4096.0
        pts_bm = [(0.32 + 0.02 * i, 0.42 + 0.01 * i) for i in range(8)]
        frs_bm = [_render_synthetic_minimap(atlas_bm, nx, ny, span_norm_t0, rotate=False) for nx, ny in pts_bm]
        vo_bm = estimate_trajectory_odometry(frs_bm, [float(i * 4.0) for i in range(8)], [0] * 8, minimap_rotate=False)
        pred_slug, pred_sc = identify_map_from_minimap(frs_bm, vo_bm, cands, calib_doc, max_keyframes=6)
        self.assertIsNotNone(pred_slug)
        assert pred_slug is not None
        self.assertEqual(pred_slug.split("__", 1)[0], "broken_moon")
        self.assertGreater(pred_sc, 0.45)

    def test_skydive_barrier_and_out_of_bounds_extrapolation_guard(self) -> None:
        we_cal = resolve_map_calib(load_map_calibration(), "worlds_edge")
        # 构造前导跳伞段与异常负向里程计漂移 验证跳伞帧截断外推且越界绝不硬夹到零边界
        vo = [
            VoStep(t=0.0, segment_id=0, dx_px=None, dy_px=None, cum_x_px=0.0, cum_y_px=0.0, method="init", state="init", confidence=1.0, inliers=0, psr=0.0, dt=0.0),
            VoStep(t=2.0, segment_id=0, dx_px=0.0, dy_px=0.0, cum_x_px=0.0, cum_y_px=0.0, method="lost", state="lost", confidence=0.0, inliers=0, psr=0.0, dt=2.0),
            VoStep(t=4.0, segment_id=0, dx_px=0.0, dy_px=0.0, cum_x_px=0.0, cum_y_px=0.0, method="lost", state="lost", confidence=0.0, inliers=0, psr=0.0, dt=2.0),
            VoStep(t=6.0, segment_id=0, dx_px=120.0, dy_px=0.0, cum_x_px=120.0, cum_y_px=0.0, method="lk_ransac", state="locked", confidence=0.9, inliers=24, psr=12.0, dt=2.0),
            VoStep(t=8.0, segment_id=0, dx_px=4.0, dy_px=0.0, cum_x_px=124.0, cum_y_px=0.0, method="lk_ransac", state="locked", confidence=0.9, inliers=24, psr=12.0, dt=2.0),
            VoStep(t=10.0, segment_id=0, dx_px=4.0, dy_px=0.0, cum_x_px=128.0, cum_y_px=0.0, method="lk_ransac", state="locked", confidence=0.9, inliers=24, psr=12.0, dt=2.0),
        ]
        ancs = [
            MapAnchor(t=10.0, segment_id=0, xy=(0.12, 0.50), conf=0.88, source="minimap_global", frame_idx=5, sz4k=830.0),
        ]
        # 帧 0 故意设非跳伞 帧 1 与帧 2 为跳伞 验证帧 0 被跳伞屏障阻断不跨段外推
        sky = [False, True, True, False, False, False]
        trk = fuse_vo_and_anchors(vo, ancs, we_cal, skydive_mask=sky)
        self.assertEqual(trk[0].minimap_state, "lost")
        self.assertIsNone(trk[0].minimap_xy)
        self.assertEqual(trk[1].minimap_state, "skydive")
        self.assertIsNone(trk[1].minimap_xy)
        self.assertEqual(trk[2].minimap_state, "skydive")
        self.assertIsNone(trk[2].minimap_xy)
        self.assertIsNotNone(trk[4].minimap_xy)
        self.assertEqual(trk[5].minimap_state, "locked")

        # 验证单段无跳伞但向回外推落出左边界时立即诚实置 lost 绝不夹成零边界直线
        vo_oob = [
            VoStep(t=0.0, segment_id=0, dx_px=None, dy_px=None, cum_x_px=0.0, cum_y_px=0.0, method="init", state="init", confidence=1.0, inliers=0, psr=0.0, dt=0.0),
            VoStep(t=2.0, segment_id=0, dx_px=80.0, dy_px=0.0, cum_x_px=80.0, cum_y_px=0.0, method="lk_ransac", state="locked", confidence=0.9, inliers=20, psr=10.0, dt=2.0),
        ]
        anc_oob = [
            MapAnchor(t=2.0, segment_id=0, xy=(0.10, 0.50), conf=0.88, source="minimap_global", frame_idx=1, sz4k=830.0),
        ]
        trk_oob = fuse_vo_and_anchors(vo_oob, anc_oob, we_cal)
        self.assertEqual(trk_oob[0].minimap_state, "lost")
        self.assertIsNone(trk_oob[0].minimap_xy)

    def test_heavy_storm_fog_wide_zoom_register_and_no_false_ocean_lock(self) -> None:
        atlas = _make_synthetic_atlas(1024, seed=606)
        pyr = MapAtlasPyramid.from_image(atlas)
        ed_cal = resolve_map_calib(load_map_calibration(), "e_district")
        # 模拟宽视野复活档位 1216 与半屏强橙红浓毒圈遮挡 验证精确掩码配准稳锁真实区域
        span_wide = 1216.0 / 4096.0
        n = 16
        ts = [float(i * 3.0) for i in range(n)]
        gt_xy = [(0.42 + 0.008 * i, 0.48 + 0.004 * math.sin(i * 0.4)) for i in range(n)]
        fog_frames: list[np.ndarray] = []
        yy, xx = np.mgrid[0:96, 0:96]
        # 保留右上约四成五地形 其余五成五覆盖高饱和橙红毒圈蒙版
        fog_mask = np.hypot(xx - 60.0, yy - 34.0) > 40.0
        for nx, ny in gt_xy:
            mm = _render_synthetic_minimap(atlas, nx, ny, span_wide, rotate=False).copy()
            mm[fog_mask] = np.clip(mm[fog_mask].astype(np.float32) * 0.25 + np.array([15.0, 75.0, 215.0]), 0, 255).astype(np.uint8)
            fog_frames.append(mm)
        vo_fog = estimate_trajectory_odometry(fog_frames, ts, [0] * n, minimap_rotate=False)
        anc_fog = register_vo_mosaic_to_map(fog_frames, vo_fog, pyr, ed_cal, minimap_rotate=False, max_anchors=8)
        self.assertGreaterEqual(len(anc_fog), 2)
        trk_fog = fuse_vo_and_anchors(vo_fog, anc_fog, ed_cal)
        errs = [math.hypot(p.minimap_xy[0] - gx, p.minimap_xy[1] - gy) for p, (gx, gy) in zip(trk_fog, gt_xy) if p.minimap_xy is not None]
        self.assertEqual(len(errs), n)
        self.assertLess(float(np.median(errs)), 0.015)

        # 验证几乎全屏纯橙色浓毒圈遮挡时 主动弃权不放行单枚弱假峰
        blank_fog = [np.full((96, 96, 3), (18, 82, 225), dtype=np.uint8) for _ in range(8)]
        vo_blank = estimate_trajectory_odometry(blank_fog, [float(i * 3.0) for i in range(8)], [0] * 8, minimap_rotate=False)
        anc_blank = register_vo_mosaic_to_map(blank_fog, vo_blank, pyr, ed_cal, minimap_rotate=False, max_anchors=6)
        self.assertEqual(len(anc_blank), 0)

    def test_stationary_ref_anchored_zero_creep_and_35s_edge_extrapolation_cap(self) -> None:
        atlas = _make_synthetic_atlas(1024, seed=707)
        we_cal = resolve_map_calib(load_map_calibration(), "worlds_edge")
        span_norm = 830.0 / 4096.0
        # 前四帧完全静止触发参考帧短路 后二十帧每步亚像素慢移累计位移不得漏计
        pts = [(0.45, 0.45)] * 4 + [(0.45 + 0.00055 * k, 0.45) for k in range(1, 21)]
        frs = [cv2.cvtColor(_render_synthetic_minimap(atlas, x, y, span_norm, rotate=False), cv2.COLOR_BGR2GRAY) for x, y in pts]
        ts = [float(i * 0.5) for i in range(len(pts))]
        vo = estimate_trajectory_odometry(frs, ts, [0] * len(pts), minimap_rotate=False)
        self.assertTrue(any(s.method == "stationary" for s in vo[1:4]))
        expected_px = (pts[-1][0] - pts[0][0]) * 4096.0 * 96.0 / 830.0
        self.assertAlmostEqual(vo[-1].cum_x_px, expected_px, delta=1.5)

        # 验证首尾开环无锚外推超过三十五秒即诚实截断置 lost 绝不长距发散
        vo_long = [
            VoStep(
                t=float(i * 10.0),
                segment_id=0,
                dx_px=0.0 if i == 0 else 2.0,
                dy_px=0.0,
                cum_x_px=float(i * 2.0),
                cum_y_px=0.0,
                method="init" if i == 0 else "lk_ransac",
                state="init" if i == 0 else "locked",
                confidence=0.95,
                inliers=24,
                psr=12.0,
                dt=0.0 if i == 0 else 10.0,
            )
            for i in range(12)
        ]
        mid_anc = [MapAnchor(t=60.0, segment_id=0, xy=(0.50, 0.50), conf=0.90, source="minimap_global", frame_idx=6, sz4k=830.0)]
        trk = fuse_vo_and_anchors(vo_long, mid_anc, we_cal)
        self.assertEqual(trk[0].minimap_state, "lost")
        self.assertIsNone(trk[0].minimap_xy)
        self.assertIsNotNone(trk[4].minimap_xy)
        self.assertIsNotNone(trk[8].minimap_xy)
        self.assertEqual(trk[11].minimap_state, "lost")
        self.assertIsNone(trk[11].minimap_xy)

    def test_smooth_anchor_scales_no_early_ratchet_lock(self) -> None:
        # 首帧单点偏低六百六十四不得通过双元素均值七百四十八锁死后续全部八百三十二锚点
        ancs_first_dip = [
            MapAnchor(t=float(i * 30.0), segment_id=0, xy=(0.5, 0.5), conf=0.8, source="minimap_global", frame_idx=i, sz4k=(664.0 if i == 0 else 832.0))
            for i in range(20)
        ]
        sm1 = _smooth_anchor_scales(ancs_first_dip)
        self.assertTrue(all(a.sz4k == 832.0 for a in sm1), msg=[a.sz4k for a in sm1])

        # 前中期偶发连续两帧跌落六百六十四不得锁死中段 且后半程真实缩圈五百一十二须正常保留并防反弹
        raw_sz = [832.0] * 4 + [664.0, 664.0] + [832.0] * 8 + [640.0, 640.0, 512.0, 512.0, 640.0, 512.0]
        ancs_mix = [
            MapAnchor(t=float(i * 30.0), segment_id=0, xy=(0.5, 0.5), conf=0.8, source="minimap_global", frame_idx=i, sz4k=sv)
            for i, sv in enumerate(raw_sz)
        ]
        sm2 = _smooth_anchor_scales(ancs_mix)
        self.assertEqual(sm2[8].sz4k, 832.0)
        self.assertEqual(sm2[12].sz4k, 832.0)
        self.assertLessEqual(float(sm2[-1].sz4k or 999.0), 512.0)
        self.assertLessEqual(float(sm2[-2].sz4k or 999.0), 512.0)

    def test_atlas_pyramid_cache_single_entry_and_clear(self) -> None:
        import tempfile
        from pathlib import Path

        from replay import MapAtlasPyramid, clear_atlas_pyramid_cache
        from replay.atlas import _ATLAS_PYR_CACHE

        clear_atlas_pyramid_cache()
        self.assertEqual(len(_ATLAS_PYR_CACHE), 0)
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "m1.png"
            p2 = Path(tmp) / "m2.png"
            img = np.full((64, 64, 3), 90, dtype=np.uint8)
            cv2.imwrite(str(p1), img)
            cv2.imwrite(str(p2), img)
            # 禁用缓存读取不得污染全局缓存池
            MapAtlasPyramid.from_image(p1, use_cache=False)
            self.assertEqual(len(_ATLAS_PYR_CACHE), 0)
            # 默认单槽缓存上限为一 且清空函数应返回释放数量
            MapAtlasPyramid.from_image(p1)
            self.assertEqual(len(_ATLAS_PYR_CACHE), 1)
            MapAtlasPyramid.from_image(p2)
            self.assertEqual(len(_ATLAS_PYR_CACHE), 1)
            cleared = clear_atlas_pyramid_cache()
            self.assertEqual(cleared, 1)
            self.assertEqual(len(_ATLAS_PYR_CACHE), 0)


if __name__ == "__main__":
    unittest.main()
