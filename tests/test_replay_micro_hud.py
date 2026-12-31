"""局内血甲 队友阵型与三秒死因速诊单元测试"""

from __future__ import annotations

import math
import subprocess
import sys
import unittest

import cv2
import numpy as np

from replay.atlas import MapTrackPoint, load_map_calibration, resolve_map_calib
from replay.diagnosis import build_death_diagnosis_tags
from replay.minimap_vo import VoStep
from replay.teammate_spread import (
    MinimapBlob,
    extract_minimap_teammate_blobs_96,
    solve_teammate_spread_timeline,
)
from replay.vitals import SquadVitalsTick, extract_squad_vitals_1d, solve_vitals_timeline


def _render_synthetic_hud_frame(
    *,
    hp_pct: int,
    shield_val: int,
    shield_bgr: tuple[int, int, int] = (230, 175, 45),
    mate1_hp: int = 100,
    mate2_hp: int = 80,
    mate1_swatch_bgr: tuple[int, int, int] = (155, 165, 55),
    mate2_swatch_bgr: tuple[int, int, int] = (75, 155, 195),
    red_flash: bool = False,
) -> np.ndarray:
    """渲染含左下角五槽护甲血条与队友色标的合成测试帧"""
    frame = np.full((1080, 1920, 3), (34, 38, 42), dtype=np.uint8)
    # 自带暗衬底行
    frame[986:1022, 172:420] = (28, 30, 34)
    # 绘制五槽固定宽度进化护甲条 每槽二十五盾
    rem = max(0, min(125, int(shield_val)))
    for k in range(5):
        sx0 = 177 + int(round(k * 46.5))
        fill = min(25, rem)
        rem -= fill
        if fill > 0:
            fw = max(1, int(round((fill / 25.0) * 42.0)))
            frame[996:1004, sx0 : sx0 + fw] = shield_bgr
    # 绘制纯白血条
    hp_w = int(round((max(0, min(100, int(hp_pct))) / 100.0) * 237.0))
    if hp_w > 0:
        frame[1009:1018, 177 : 177 + hp_w] = (242, 242, 242)
    if red_flash:
        frame[1008:1019, 175:415] = (35, 35, 225)
    # 绘制两位队友血条与左侧边框色标
    m1_w = int(round((max(0, min(100, int(mate1_hp))) / 100.0) * 177.0))
    m2_w = int(round((max(0, min(100, int(mate2_hp))) / 100.0) * 177.0))
    if m1_w > 0:
        frame[819:826, 123 : 123 + m1_w] = (240, 240, 240)
    if m2_w > 0:
        frame[885:892, 123 : 123 + m2_w] = (240, 240, 240)
    frame[795:840, 56:66] = mate1_swatch_bgr
    frame[860:905, 56:66] = mate2_swatch_bgr
    return frame


class TestInMatchMicroHud(unittest.TestCase):
    def test_zero_pytorch_import(self) -> None:
        code = (
            "import sys, replay.vitals, replay.teammate_spread, replay.diagnosis, preprocess.inmatch_micro_hud as leg; "
            "assert 'torch' not in sys.modules; "
            "assert leg.extract_squad_vitals_1d is replay.vitals.extract_squad_vitals_1d; "
            "assert leg.solve_teammate_spread_timeline is replay.teammate_spread.solve_teammate_spread_timeline; "
            "assert leg.build_death_diagnosis_tags is replay.diagnosis.build_death_diagnosis_tags"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_self_vitals_5_slots_colorblind_white_armor_and_red_flash_guard(self) -> None:
        # 覆盖白甲 蓝甲 紫甲 红甲与色盲洋红以及半残护甲精准度
        cases = [
            (100, 50, (238, 238, 238), 2),
            (85, 62, (230, 175, 45), 3),
            (100, 100, (215, 115, 225), 4),
            (40, 125, (65, 80, 235), 5),
            (60, 0, (230, 175, 45), 0),
        ]
        for gt_hp, gt_sh, bgr, gt_tier in cases:
            fr = _render_synthetic_hud_frame(hp_pct=gt_hp, shield_val=gt_sh, shield_bgr=bgr, mate1_hp=90, mate2_hp=45)
            tk = extract_squad_vitals_1d(fr, t_sec=120.0, aspect="16:9", bars=None, read_teammates=True, sample_swatches=True)
            self.assertTrue(tk.valid)
            assert tk.self_hp is not None and tk.self_shield is not None
            self.assertLessEqual(abs(tk.self_hp - gt_hp), 3, msg=f"hp={tk.self_hp} vs {gt_hp}")
            self.assertLessEqual(abs(tk.self_shield - gt_sh), 4, msg=f"sh={tk.self_shield} vs {gt_sh}")
            self.assertEqual(tk.shield_tier, gt_tier)
            self.assertIsNotNone(tk.mate1_hp)
            self.assertIsNotNone(tk.mate2_hp)
            assert tk.mate1_hp is not None and tk.mate2_hp is not None
            self.assertLessEqual(abs(tk.mate1_hp - 90), 5)
            self.assertLessEqual(abs(tk.mate2_hp - 45), 5)
            self.assertIsNotNone(tk.mate1_hue)
            self.assertIsNotNone(tk.mate2_hue)

        # 受击红闪帧与全白结算过曝帧必须诚实拒识为 invalid
        fr_red = _render_synthetic_hud_frame(hp_pct=70, shield_val=0, red_flash=True)
        self.assertFalse(extract_squad_vitals_1d(fr_red, aspect="16:9", bars=None).valid)
        fr_white = np.full((1080, 1920, 3), 235, dtype=np.uint8)
        self.assertFalse(extract_squad_vitals_1d(fr_white, aspect="16:9", bars=None).valid)

    def test_solve_vitals_timeline_filters_glitches_and_scores_trade_ratio(self) -> None:
        # 构造一波 10 秒交火 中间夹杂 1 帧打药白条闪跳与 1 次自身碎甲
        raw_seq = [
            (100.0, 100, 75, True),
            (101.0, 100, 75, True),
            (102.0, 100, 100, True),  # 单帧误闪必须被三点中值滤波剥离
            (103.0, 100, 50, True),
            (104.0, 100, 25, True),
            (105.0, 92, 0, True),
            (106.0, 65, 0, True),
            (107.0, 65, 0, True),
        ]
        ticks = [SquadVitalsTick(t=t, segment_id=0, self_hp=hp, self_shield=sh, shield_tier=3 if sh else 0, valid=v) for t, hp, sh, v in raw_seq]
        fights = [{"fight_id": 1, "segment_id": 0, "t_start": 100.5, "t_last": 106.5, "total_damage": 165}]
        solved, breaks, f_sums = solve_vitals_timeline(ticks, fights)
        self.assertEqual(len(solved), len(ticks))
        self.assertEqual(len(breaks), 1)
        self.assertAlmostEqual(breaks[0], 105.0, delta=1.1)
        self.assertEqual(len(f_sums), 1)
        self.assertEqual(f_sums[0].entry_shield, 75)
        self.assertGreaterEqual(f_sums[0].damage_taken, 100)
        self.assertLessEqual(f_sums[0].damage_taken, 120)
        self.assertIsNotNone(f_sums[0].trade_ratio)
        assert f_sums[0].trade_ratio is not None
        self.assertGreater(f_sums[0].trade_ratio, 1.2)

    def test_teammate_blobs_kinematic_ping_stripping_and_clamping(self) -> None:
        calib = resolve_map_calib(load_map_calibration(), "worlds_edge")
        span_m = float(calib["span_meters"])
        npp = (830.0 / 4096.0) / 96.0

        # 构造 16 帧移动轨迹 包含 1 名随队移动的青绿队友 1 个世界静止的同色 Ping 1 个屏幕静止水印以及 1 个贴边越界箭头
        n = 16
        t_secs = [float(i * 1.0) for i in range(n)]
        blobs_all: list[list[MinimapBlob]] = []
        trk: list[MapTrackPoint] = []
        vo: list[VoStep] = []
        gt_mate_dists: list[float] = []

        ping_wx, ping_wy = 0.42, 0.48
        for i, t in enumerate(t_secs):
            px = 0.40 + 0.004 * i
            py = 0.50 - 0.002 * i
            # 真队友随队推进且相对屏幕坐标轻微变化 距离保持在 50 至 85 米之间
            mx = px + 0.025 + 0.0032 * math.sin(i * 0.5)
            my = py + 0.015 + 0.0035 * math.cos(i * 0.4)
            gt_mate_dists.append(math.hypot(mx - px, my - py) * span_m)

            mm = np.full((96, 96, 3), (32, 36, 34), dtype=np.uint8)
            # 渲染青绿真队友箭头
            mdx = (mx - px) / npp
            mdy = (my - py) / npp
            cv2.circle(mm, (int(round(47.5 + mdx)), int(round(47.5 + mdy))), 2, (165, 195, 45), -1)
            # 渲染同色世界静止 Ping 标点
            pdx = (ping_wx - px) / npp
            pdy = (ping_wy - py) / npp
            if abs(pdx) < 38 and abs(pdy) < 38:
                cv2.circle(mm, (int(round(47.5 + pdx)), int(round(47.5 + pdy))), 2, (165, 195, 45), -1)
            # 渲染同色屏幕固定角标水印 位置严格钉死在屏幕坐标
            cv2.circle(mm, (22, 22), 2, (165, 195, 45), -1)
            # 渲染贴在右框边缘的越界队友箭头 必须诚实记为 clamped 而不算进近距
            cv2.circle(mm, (91, 48), 2, (165, 195, 45), -1)

            blobs_all.append(extract_minimap_teammate_blobs_96(mm, is_rot=False))
            trk.append(MapTrackPoint(t=t, segment_id=0, minimap_xy=(px, py), minimap_conf=0.92, minimap_state="locked"))
            vo.append(VoStep(t=t, segment_id=0, dx_px=0.0, dy_px=0.0, cum_x_px=0.0, cum_y_px=0.0, confidence=0.9, inliers=24, psr=12.0, dt=1.0, method="lk_ransac", state="locked"))

        spread = solve_teammate_spread_timeline(blobs_all, trk, vo, calib, mate_hues_deg=[168.0])
        self.assertEqual(len(spread), n)
        tracked = [p for p in spread if p.nearest_mate_m is not None]
        self.assertGreaterEqual(len(tracked), n - 2)
        # 静止 Ping 与固定水印必须全部剥离 仅保留 1 名真实移动队友且误差小于 10 米
        self.assertTrue(all(p.tracked_mates == 1 for p in tracked))
        self.assertTrue(all(p.out_of_range_count >= 1 for p in spread))
        errs = [abs(p.nearest_mate_m - gd) for p, gd in zip(spread, gt_mate_dists) if p.nearest_mate_m is not None]
        self.assertLess(float(np.median(errs)), 10.0)

        # 顺带验证 3 秒死因速诊标签在终波低换血 脱节 圈外倒地与残甲接战四项上的客观触发
        _, _, f_sums = solve_vitals_timeline(
            [
                SquadVitalsTick(t=10.0, segment_id=0, self_hp=100, self_shield=25, shield_tier=1, valid=True),
                SquadVitalsTick(t=11.0, segment_id=0, self_hp=100, self_shield=25, shield_tier=1, valid=True),
                SquadVitalsTick(t=12.0, segment_id=0, self_hp=20, self_shield=0, shield_tier=0, valid=True),
                SquadVitalsTick(t=13.0, segment_id=0, self_hp=20, self_shield=0, shield_tier=0, valid=True),
            ],
            [{"fight_id": 1, "segment_id": 0, "t_start": 10.0, "t_last": 13.0, "total_damage": 40}],
        )
        out_trk = [
            MapTrackPoint(
                t=13.0,
                segment_id=0,
                minimap_xy=(0.75, 0.50),
                minimap_conf=0.9,
                minimap_state="locked",
                safe_zone={"cx": 0.50, "cy": 0.50, "r": 0.1443},
            )
        ]
        tags = build_death_diagnosis_tags(
            fights=[{"fight_id": 1, "segment_id": 0, "t_start": 10.0, "t_last": 13.0, "total_damage": 40}],
            fight_vitals=f_sums,
            spread_points=spread,
            track_points=out_trk,
            map_calib=calib,
            death_t=13.0,
        )
        kinds = {tg.kind for tg in tags}
        self.assertIn("final_trade", kinds)
        self.assertIn("low_entry_shield", kinds)
        self.assertIn("squad_spread", kinds)
        self.assertIn("outside_safe_zone", kinds)

        # 验证旋转圆形小地图外圈贴边队友点在半径 36 像素处被诚实标为越界贴边
        mm_rot = np.full((96, 96, 3), (32, 36, 34), dtype=np.uint8)
        cv2.circle(mm_rot, (int(round(47.5 + 36.5)), 48), 2, (165, 195, 45), -1)
        rot_blobs = extract_minimap_teammate_blobs_96(mm_rot, is_rot=True)
        self.assertTrue(any(bl.clamped for bl in rot_blobs))


if __name__ == "__main__":
    unittest.main()
