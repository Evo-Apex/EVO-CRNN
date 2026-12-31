"""全屏大地图检测 标定读取与两自由度安全区提取单元测试"""

from __future__ import annotations

import math
import subprocess
import sys
import unittest

import cv2
import numpy as np

from replay.atlas import (
    MapAtlasPyramid,
    align_minimap_and_atlas_96,
    get_known_ring_radii_norm,
    get_ring_radius_norm,
    load_map_calibration,
    resolve_map_calib,
    sample_atlas_patch_96,
)
from replay.fullmap_anchor import crop_fullmap_512, extract_fullmap_anchor, is_fullmap_open
from tests._replay_fixtures import _make_synthetic_atlas, _render_synthetic_minimap


class TestReplayFullmap(unittest.TestCase):
    def test_zero_pytorch_import_and_shim_parity(self) -> None:
        # 校验新包 replay 与旧兼容入口均零 PyTorch 且导出符号完全一致
        code = (
            "import sys, replay, preprocess.map_register as leg; "
            "assert 'torch' not in sys.modules; "
            "assert leg.extract_fullmap_anchor is replay.extract_fullmap_anchor; "
            "assert leg.register_vo_mosaic_to_map is replay.register_vo_mosaic_to_map; "
            "assert leg.fuse_vo_and_anchors is replay.fuse_vo_and_anchors; "
            "assert leg.identify_map_from_minimap is replay.identify_map_from_minimap; "
            "assert leg.reconstruct_safe_zones_from_minimap is replay.reconstruct_safe_zones_from_minimap"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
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

        for slug in ("worlds_edge", "olympus", "storm_point", "broken_moon", "e_district"):
            entry = resolve_map_calib(doc, slug)
            known = get_known_ring_radii_norm(entry)
            self.assertEqual(sorted(known.keys()), [1, 2, 3, 4, 5])
            self.assertGreater(known[1], known[2])
            self.assertGreater(known[2], known[3])
            self.assertGreater(known[3], known[4])
            self.assertGreater(known[4], known[5])
        # 验证诸王峡谷未实测首圈半径保持诚实空值且二至五圈半径完整
        entry_kc = resolve_map_calib(doc, "kings_canyon")
        self.assertIsNone(get_ring_radius_norm(entry_kc, 1))
        self.assertIsNotNone(get_ring_radius_norm(entry_kc, 2))
        self.assertEqual(sorted(get_known_ring_radii_norm(entry_kc).keys()), [2, 3, 4, 5])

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

        # 捍卫者小队与你的小队展示页具备上下纯黑横幅及底部文字 应被顶部黑条门控拦截
        champ_frame = np.full((h, w, 3), 56, dtype=np.uint8)
        champ_frame[160:540, 220:480] = (90, 96, 108)
        champ_frame[160:540, 560:840] = (72, 118, 132)
        champ_frame[: int(round(h * 0.075)), :] = 0
        cv2.rectangle(champ_frame, (560, 18), (720, 42), (80, 190, 220), -1)
        champ_frame[sq:, :] = 0
        for xk in range(520, 760, 60):
            cv2.rectangle(champ_frame, (xk, sq + 12), (xk + 36, sq + 30), (190, 210, 220), -1)
        self.assertFalse(is_fullmap_open(champ_frame, aspect="16:9", bars="auto"))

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

    def test_fullmap_teammates_hues_deg_and_public_atlas_patch_96(self) -> None:
        import tempfile
        from pathlib import Path

        atlas = _make_synthetic_atlas(1024, seed=91)
        # 校验中文目录路径通过字节解码稳定加载底图金字塔
        with tempfile.TemporaryDirectory() as td:
            cn_path = Path(td) / "测试地图" / "世界尽头.png"
            cn_path.parent.mkdir(parents=True, exist_ok=True)
            ok_enc, buf = cv2.imencode(".png", atlas)
            self.assertTrue(ok_enc)
            buf.tofile(str(cn_path))
            pyr = MapAtlasPyramid.from_image(cn_path)
            self.assertEqual(pyr.bgr_1024.shape, (1024, 1024, 3))

        calib = resolve_map_calib(load_map_calibration(), "worlds_edge")
        view = cv2.resize(atlas, (512, 512), interpolation=cv2.INTER_AREA).copy()
        # 叠加本人绿箭头 青色队友约一百八十度 红色色盲队友约零度验证圆周色相不折返
        gt_player = (0.35, 0.40)
        ppx, ppy = int(round(gt_player[0] * 512)), int(round(gt_player[1] * 512))
        cv2.fillConvexPoly(
            view,
            np.array([[ppx, ppy - 8], [ppx - 6, ppy + 7], [ppx, ppy + 3], [ppx + 6, ppy + 7]], dtype=np.int32),
            (30, 235, 60),
        )
        m1x, m1y = 280, 200
        cv2.fillConvexPoly(
            view,
            np.array([[m1x, m1y - 8], [m1x - 6, m1y + 7], [m1x, m1y + 3], [m1x + 6, m1y + 7]], dtype=np.int32),
            (240, 235, 10),
        )
        m2x, m2y = 330, 260
        cv2.fillConvexPoly(
            view,
            np.array([[m2x, m2y - 8], [m2x - 6, m2y + 7], [m2x, m2y + 3], [m2x + 6, m2y + 7]], dtype=np.int32),
            (15, 20, 245),
        )
        nb_mm = _render_synthetic_minimap(atlas, gt_player[0], gt_player[1], 830.0 / 4096.0, rotate=False)
        anc = extract_fullmap_anchor(view, 180.0, 0, pyr, calib, nearby_minimap_96=nb_mm)
        self.assertIsNotNone(anc)
        assert anc is not None
        self.assertEqual(len(anc.teammates_xy), 2)
        self.assertIsNotNone(anc.teammates_hues_deg)
        assert anc.teammates_hues_deg is not None
        self.assertEqual(len(anc.teammates_hues_deg), len(anc.teammates_xy))
        # 验证青色约一百八十度与红色约零度或三百六十度均正确提取且完整序列化
        has_cyan = any(abs(((h - 180.0 + 180.0) % 360.0) - 180.0) <= 15.0 for h in anc.teammates_hues_deg)
        has_red = any(abs(((h - 0.0 + 180.0) % 360.0) - 180.0) <= 15.0 for h in anc.teammates_hues_deg)
        self.assertTrue(has_cyan, anc.teammates_hues_deg)
        self.assertTrue(has_red, anc.teammates_hues_deg)
        rep = anc.to_replay_dict()
        self.assertEqual(len(rep["teammates_hues_deg"]), 2)

        # 验证公开九十六像素底图切片与旋转小地图正北反旋对齐接口
        ag, ab = sample_atlas_patch_96(pyr, 0.5, 0.5, 830.0, need_bgr=True)
        self.assertEqual(ag.shape, (96, 96))
        self.assertIsNotNone(ab)
        assert ab is not None
        self.assertEqual(ab.shape, (96, 96, 3))
        rot_mm = _render_synthetic_minimap(atlas, 0.5, 0.5, 830.0 / 4096.0, rotate=True, heading_deg=42.0)
        al_mm, ag2, ab2 = align_minimap_and_atlas_96(
            rot_mm, pyr, 0.5, 0.5, 830.0, is_rot=True, heading_deg=42.0, need_bgr=True
        )
        self.assertIsNotNone(al_mm)
        self.assertIsNotNone(ab2)
        assert al_mm is not None and ab2 is not None
        # 反旋对齐后内圆中心区域与底图切片应高度一致
        diff_in = float(np.mean(np.abs(al_mm[24:72, 24:72].astype(np.float32) - ab2[24:72, 24:72].astype(np.float32))))
        self.assertLess(diff_in, 12.0)
        self.assertEqual(ag2.shape, (96, 96))


if __name__ == "__main__":
    unittest.main()
