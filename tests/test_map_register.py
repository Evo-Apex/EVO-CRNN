"""Hermetic unit tests for zero-PyTorch pure-CV map registration and trajectory closure."""

from __future__ import annotations

import math
import subprocess
import sys
import unittest

import cv2
import numpy as np

from preprocess.map_register import (
    FullMapAnchor,
    MapAnchor,
    MapAtlasPyramid,
    RingWindow,
    attach_safe_zones_to_track,
    crop_fullmap_512,
    detect_minimap_guide_ray,
    extract_fullmap_anchor,
    fuse_vo_and_anchors,
    get_known_ring_radii_norm,
    get_ring_radius_norm,
    identify_map_from_minimap,
    infer_ring_windows_from_clock,
    is_fullmap_open,
    is_minimap_steady_96,
    load_map_calibration,
    reconstruct_safe_zones_from_minimap,
    register_vo_mosaic_to_map,
    resolve_map_calib,
)
from preprocess.minimap_vo import VoStep, estimate_trajectory_odometry


def _make_synthetic_atlas(size: int = 1024, seed: int = 42) -> np.ndarray:
    """Create a rich non-repeating procedural terrain atlas matching real map intensity ranges."""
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
    """Render a 96x96 minimap patch centered at (nx, ny) with optional heading-up rotation and white arrow."""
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


class TestMapRegister(unittest.TestCase):
    def test_zero_pytorch_import(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-c", "import sys, preprocess.map_register; assert 'torch' not in sys.modules"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_load_and_resolve_map_calibration(self) -> None:
        calib = load_map_calibration()
        self.assertEqual(calib["schema_version"], 1)
        maps = calib["maps"]
        for slug in ("worlds_edge", "olympus", "storm_point", "broken_moon", "e_district", "kings_canyon"):
            self.assertIn(slug, maps)
            entry = maps[slug]
            self.assertGreater(entry["units_per_px4k"], 10.0)
            self.assertTrue(len(entry["minimap_sz4k_tiers"]) >= 2)
        we = resolve_map_calib(calib, "mp_rr_desertlands_mu5")
        self.assertEqual(we["map_slug"], "worlds_edge")
        self.assertEqual(we["world_x_min"], -45056.0)
        self.assertEqual(we["world_x_max"], 45056.0)
        # 验证残月电力区域与诸王峡谷官方坐标已补齐且跨度一致
        bm = resolve_map_calib(calib, "broken_moon")
        self.assertEqual(bm["world_x_min"], -45000.0)
        ed = resolve_map_calib(calib, "e_district")
        self.assertEqual(ed["world_x_min"], -43008.0)
        kc = resolve_map_calib(calib, "kings_canyon")
        self.assertEqual(kc["world_x_min"], -37541.0)

    def test_is_fullmap_open_and_crop_512(self) -> None:
        h, w = 720, 1280
        atlas = _make_synthetic_atlas(512, seed=7)
        # 构造模拟真实 M 键全屏地图帧 含居中地图方框和底部纯黑按键栏及少量白字
        m_frame = np.full((h, w, 3), 18, dtype=np.uint8)
        sq = int(round(h * 0.935))
        mx0 = (w - sq) // 2
        m_frame[:sq, mx0 : mx0 + sq] = cv2.resize(atlas, (sq, sq), interpolation=cv2.INTER_LINEAR)
        m_frame[sq:, :] = 1
        # 在底部黑栏绘制模拟按键图标白字
        for xk in range(280, 1000, 140):
            cv2.rectangle(m_frame, (xk, sq + 14), (xk + 44, sq + 30), (220, 220, 220), -1)
        self.assertTrue(is_fullmap_open(m_frame, aspect="16:9", bars="auto"))
        c512 = crop_fullmap_512(m_frame, aspect="16:9", bars="auto")
        self.assertEqual(c512.shape, (512, 512, 3))

        # 背包 Tab 界面 底部无亮字按键栏且中央有大量高亮白色卡片 应拒判
        tab_frame = np.full((h, w, 3), 24, dtype=np.uint8)
        tab_frame[sq:, :] = 4
        cv2.rectangle(tab_frame, (260, 180), (1020, 560), (242, 242, 242), -1)
        self.assertFalse(is_fullmap_open(tab_frame, aspect="16:9", bars="auto"))

        # 纯黑加载画面 应拒判
        black_frame = np.zeros((h, w, 3), dtype=np.uint8)
        self.assertFalse(is_fullmap_open(black_frame, aspect="16:9", bars="auto"))

    def test_extract_fullmap_anchor_zoomed_and_unzoomed(self) -> None:
        atlas = _make_synthetic_atlas(1024, seed=19)
        pyr = MapAtlasPyramid.from_image(atlas)
        calib = resolve_map_calib(load_map_calibration(), "worlds_edge")

        # 测试 2 倍放大 M 图 含安全区亮盘 十字准星 本人黄绿箭头与队友青色箭头
        vx0, vy0, vspan = 0.20, 0.22, 0.48
        px0, py0 = int(round(vx0 * 1024)), int(round(vy0 * 1024))
        ps = int(round(vspan * 1024))
        view = cv2.resize(atlas[py0 : py0 + ps, px0 : px0 + ps], (512, 512), interpolation=cv2.INTER_LINEAR).copy()

        # 模拟安全区内部增亮外部变暗的半透明白圈
        gt_sz = (0.42, 0.44, 0.14)
        scx = int(round((gt_sz[0] - vx0) / vspan * 512))
        scy = int(round((gt_sz[1] - vy0) / vspan * 512))
        srad = int(round(gt_sz[2] / vspan * 512))
        yy, xx = np.mgrid[0:512, 0:512]
        inside = np.hypot(xx - scx, yy - scy) <= srad
        view_f = view.astype(np.float32)
        view_f[inside] = np.clip(view_f[inside] + 24.0, 0, 255)
        view_f[~inside] = np.clip(view_f[~inside] - 12.0, 0, 255)
        view = view_f.astype(np.uint8)
        cv2.circle(view, (scx, scy), srad, (210, 210, 210), 2, cv2.LINE_AA)
        # 叠加全宽白色十字准星线
        view[210, :] = (235, 235, 235)
        view[:, 195] = (235, 235, 235)
        # 叠加本地黄绿色玩家箭头与青色队友箭头
        gt_player = (0.46, 0.48)
        ppx = int(round((gt_player[0] - vx0) / vspan * 512))
        ppy = int(round((gt_player[1] - vy0) / vspan * 512))
        cv2.fillConvexPoly(
            view,
            np.array([[ppx, ppy - 8], [ppx - 6, ppy + 7], [ppx, ppy + 3], [ppx + 6, ppy + 7]], dtype=np.int32),
            (30, 235, 195),
        )
        mpx, mpy = ppx + 28, ppy - 18
        cv2.fillConvexPoly(
            view,
            np.array([[mpx, mpy - 7], [mpx - 5, mpy + 6], [mpx, mpy + 3], [mpx + 5, mpy + 6]], dtype=np.int32),
            (235, 220, 20),
        )

        ok_enc, jpg = cv2.imencode(".jpg", view, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        self.assertTrue(ok_enc)
        anc = extract_fullmap_anchor(bytes(jpg), 420.5, 0, pyr, calib)
        self.assertIsNotNone(anc)
        assert anc is not None
        self.assertTrue(anc.zoomed)
        self.assertGreater(anc.conf, 0.65)
        self.assertIsNotNone(anc.player_xy)
        assert anc.player_xy is not None
        self.assertLess(math.hypot(anc.player_xy[0] - gt_player[0], anc.player_xy[1] - gt_player[1]), 0.015)
        self.assertGreaterEqual(len(anc.teammates_xy), 1)
        self.assertIsNotNone(anc.safe_zone)
        assert anc.safe_zone is not None
        self.assertLess(math.hypot(anc.safe_zone["cx"] - gt_sz[0], anc.safe_zone["cy"] - gt_sz[1]), 0.018)
        self.assertLess(abs(anc.safe_zone["r"] - gt_sz[2]), 0.015)

        # 未缩放干净全图且无安全区白圈时 应诚实返回空安全区
        unzoom = cv2.resize(atlas, (512, 512), interpolation=cv2.INTER_AREA)
        anc_no_ring = extract_fullmap_anchor(unzoom, 100.0, 0, pyr, calib)
        self.assertIsNotNone(anc_no_ring)
        assert anc_no_ring is not None
        self.assertFalse(anc_no_ring.zoomed)
        self.assertIsNone(anc_no_ring.safe_zone)

        # 无关纯色噪声图应自检拒判返回 None
        noise = np.full((512, 512, 3), 120, dtype=np.uint8)
        self.assertIsNone(extract_fullmap_anchor(noise, 50.0, 0, pyr, calib))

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

    def test_bars_tuple_order_and_colorblind_nearby_minimap_disambiguation(self) -> None:
        # 验证黑边四元组严格按左上右下解析 不会把上下黑边误当左右黑边
        h, w = 800, 1280
        atlas = _make_synthetic_atlas(512, seed=55)
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        top_px = 80
        bot_px = 80
        gh = h - top_px - bot_px
        sq = int(round(gh * 0.935))
        mx0 = (w - sq) // 2
        frame[top_px : top_px + sq, mx0 : mx0 + sq] = cv2.resize(atlas, (sq, sq), interpolation=cv2.INTER_LINEAR)
        frame[top_px + sq : top_px + gh, :] = 1
        for xk in range(280, 1000, 140):
            cv2.rectangle(frame, (xk, top_px + sq + 8), (xk + 40, top_px + sq + 22), (220, 220, 220), -1)
        bars_ltrb = (0.0, top_px / float(h), 0.0, bot_px / float(h))
        self.assertTrue(is_fullmap_open(frame, aspect="16:9", bars=bars_ltrb))
        c512 = crop_fullmap_512(frame, aspect="16:9", bars=bars_ltrb)
        self.assertEqual(c512.shape, (512, 512, 3))
        # 验证裁出区域顶部不是纯黑上下黑边
        self.assertGreater(float(c512[:16, :].mean()), 15.0)

        # 验证色盲橙色本人箭头被遮挡而远处存在亮绿色队友时 仍能靠邻近小地图锁定本人
        atlas_big = _make_synthetic_atlas(1024, seed=61)
        pyr = MapAtlasPyramid.from_image(atlas_big)
        calib = resolve_map_calib(load_map_calibration(), "worlds_edge")
        view = cv2.resize(atlas_big, (512, 512), interpolation=cv2.INTER_AREA).copy()
        gt_player = (0.34, 0.42)
        mate_pos = (0.72, 0.68)
        mpx, mpy = int(round(mate_pos[0] * 512)), int(round(mate_pos[1] * 512))
        cv2.fillConvexPoly(
            view,
            np.array([[mpx, mpy - 8], [mpx - 6, mpy + 7], [mpx, mpy + 3], [mpx + 6, mpy + 7]], dtype=np.int32),
            (30, 240, 180),
        )
        nb_mm = cv2.cvtColor(
            _render_synthetic_minimap(atlas_big, gt_player[0], gt_player[1], 830.0 / 4096.0, rotate=False),
            cv2.COLOR_BGR2GRAY,
        )
        anc = extract_fullmap_anchor(view, 240.0, 0, pyr, calib, nearby_minimap_96=nb_mm)
        self.assertIsNotNone(anc)
        assert anc is not None and anc.player_xy is not None
        self.assertLess(math.hypot(anc.player_xy[0] - gt_player[0], anc.player_xy[1] - gt_player[1]), 0.015)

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

    def test_calibration_ring_radii_schema(self) -> None:
        doc = load_map_calibration()
        all_slugs = ("worlds_edge", "olympus", "storm_point", "broken_moon", "e_district", "kings_canyon")
        self.assertEqual(set(doc["maps"].keys()), set(all_slugs))
        for slug in all_slugs:
            entry = resolve_map_calib(doc, slug)
            self.assertEqual(entry["calibration_source"], "source_overview_official")
            for k in ("world_x_min", "world_x_max", "world_y_min", "world_y_max"):
                self.assertIsNotNone(entry[k], msg=f"{slug}.{k}")
            self.assertAlmostEqual(entry["world_x_max"] - entry["world_x_min"], entry["span_units"], places=1)
            self.assertAlmostEqual(entry["world_y_max"] - entry["world_y_min"], entry["span_units"], places=1)

        # 验证变体代码与中文地图名解析
        self.assertEqual(resolve_map_calib(doc, "mp_rr_district_mu1_night")["map_slug"], "e_district")
        self.assertEqual(resolve_map_calib(doc, "olympus__uh_winter")["map_slug"], "olympus")
        self.assertEqual(resolve_map_calib(doc, "诸王峡谷")["map_slug"], "kings_canyon")

        for slug in ("worlds_edge", "olympus", "storm_point"):
            entry = resolve_map_calib(doc, slug)
            known = get_known_ring_radii_norm(entry)
            self.assertEqual(sorted(known.keys()), [1, 2, 3, 4, 5])
            self.assertGreater(known[1], known[2])
            self.assertGreater(known[2], known[3])
            self.assertGreater(known[3], known[4])
            self.assertGreater(known[4], known[5])
        # 验证残月电力区域与诸王峡谷未实测首圈半径保持诚实空值且二至五圈半径完整
        for slug in ("broken_moon", "e_district", "kings_canyon"):
            entry = resolve_map_calib(doc, slug)
            self.assertIsNone(get_ring_radius_norm(entry, 1))
            self.assertIsNotNone(get_ring_radius_norm(entry, 2))
            self.assertEqual(sorted(get_known_ring_radii_norm(entry).keys()), [2, 3, 4, 5])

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

    def test_fullmap_2dof_fixed_radius_snap(self) -> None:
        atlas = _make_synthetic_atlas(1024, seed=83)
        pyr = MapAtlasPyramid.from_image(atlas)
        calib = resolve_map_calib(load_map_calibration(), "worlds_edge")
        r2 = float(get_ring_radius_norm(calib, 2) or 0.144265)
        gt_cx, gt_cy = 0.42, 0.56
        view = cv2.resize(atlas, (512, 512), interpolation=cv2.INTER_AREA).copy()
        # 叠加典型亮灰安全区圆盘与白圈细边
        yy, xx = np.ogrid[:512, :512]
        dist = np.hypot(xx - gt_cx * 512.0, yy - gt_cy * 512.0)
        inside = dist <= r2 * 512.0
        view_f = view.astype(np.float32)
        view_f[inside] = np.clip(view_f[inside] + 34.0, 0.0, 255.0)
        view = view_f.astype(np.uint8)
        cv2.circle(view, (int(round(gt_cx * 512.0)), int(round(gt_cy * 512.0))), int(round(r2 * 512.0)), (235, 235, 235), 2)
        anc_auto = extract_fullmap_anchor(view, 320.0, 0, pyr, calib)
        anc_ph = extract_fullmap_anchor(view, 320.0, 0, pyr, calib, ring_phase=2)
        self.assertIsNotNone(anc_auto)
        self.assertIsNotNone(anc_ph)
        assert anc_auto is not None and anc_auto.safe_zone is not None
        assert anc_ph is not None and anc_ph.safe_zone is not None
        for sz in (anc_auto.safe_zone, anc_ph.safe_zone):
            self.assertAlmostEqual(sz["r"], round(r2, 4), places=4)
            self.assertLess(math.hypot(sz["cx"] - gt_cx, sz["cy"] - gt_cy), 0.006)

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


if __name__ == "__main__":
    unittest.main()
