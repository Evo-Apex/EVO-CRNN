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
    crop_fullmap_512,
    extract_fullmap_anchor,
    fuse_vo_and_anchors,
    is_fullmap_open,
    load_map_calibration,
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
        for slug in ("worlds_edge", "olympus", "storm_point", "broken_moon", "e_district"):
            self.assertIn(slug, maps)
            entry = maps[slug]
            self.assertGreater(entry["units_per_px4k"], 10.0)
            self.assertTrue(len(entry["minimap_sz4k_tiers"]) >= 2)
        we = resolve_map_calib(calib, "mp_rr_desertlands_mu5")
        self.assertEqual(we["map_slug"], "worlds_edge")
        self.assertEqual(we["world_x_min"], -45056.0)
        self.assertEqual(we["world_x_max"], 45056.0)
        # 残月与电力区域尚无 LiveAPI 世界边界 必须诚实保持 null
        bm = resolve_map_calib(calib, "broken_moon")
        self.assertIsNone(bm["world_x_min"])
        ed = resolve_map_calib(calib, "e_district")
        self.assertIsNone(ed["world_x_min"])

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


if __name__ == "__main__":
    unittest.main()
