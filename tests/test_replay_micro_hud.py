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
from replay import validate_or_fallback_teammate_hues
from replay.vitals import SquadVitalsTick, extract_squad_vitals_1d, solve_vitals_timeline


def _render_synthetic_hud_frame(
    *,
    hp_pct: int,
    shield_val: int,
    shield_bgr: tuple[int, int, int] = (230, 175, 45),
    mate1_hp: int | None = 100,
    mate2_hp: int | None = 80,
    mate1_shield: int = 75,
    mate2_shield: int = 50,
    mate1_shield_bgr: tuple[int, int, int] = (230, 175, 45),
    mate2_shield_bgr: tuple[int, int, int] = (235, 235, 235),
    mate1_state: str = "alive",
    mate2_state: str = "alive",
    mate1_swatch_bgr: tuple[int, int, int] = (155, 165, 55),
    mate2_swatch_bgr: tuple[int, int, int] = (75, 155, 195),
    bg_bgr: tuple[int, int, int] = (34, 38, 42),
    self_ref_bgr: tuple[int, int, int] = (28, 30, 34),
    self_white_val: int = 238,
    self_knocked: bool = False,
    red_flash: bool = False,
) -> np.ndarray:
    """渲染含左下角五槽护甲血条 队友护盾状态与色标的合成测试帧"""
    frame = np.full((1080, 1920, 3), bg_bgr, dtype=np.uint8)
    # 自身暗衬底行与五槽进化甲
    frame[986:1022, 172:420] = self_ref_bgr
    if self_knocked:
        # 渲染自身倒地红字 红底边与黄红流血条
        frame[970:984, 180:330] = (20, 20, 210)
        frame[1025:1032, 176:400] = (20, 20, 210)
        frame[1009:1018, 177:380] = (32, 128, 165)
    else:
        rem = max(0, min(125, int(shield_val)))
        for k in range(5):
            sx0 = 177 + int(round(k * 46.5))
            fill = min(25, rem)
            rem -= fill
            if fill > 0:
                fw = max(1, int(round((fill / 25.0) * 42.0)))
                frame[996:1004, sx0 : sx0 + fw] = shield_bgr
        hp_w = int(round((max(0, min(100, int(hp_pct))) / 100.0) * 237.0))
        if hp_w > 0:
            frame[1009:1018, 177 : 177 + hp_w] = (self_white_val, self_white_val, self_white_val)
        if red_flash:
            frame[1008:1019, 175:415] = (15, 35, 225)
            frame[1009:1018, 177:195] = (180, 180, 210)

    # 渲染两位队友卡片 护甲条 血条 倒地红三角与阵亡绿卡
    mate_specs = [
        (820, mate1_hp, mate1_shield, mate1_shield_bgr, mate1_state, mate1_swatch_bgr, 795),
        (886, mate2_hp, mate2_shield, mate2_shield_bgr, mate2_state, mate2_swatch_bgr, 860),
    ]
    for y_hp0, m_hp, m_sh, m_sh_bgr, m_st, sw_bgr, y_sw in mate_specs:
        if m_st == "empty" or m_hp is None:
            continue
        frame[y_hp0 - 30 : y_hp0 + 12, 85:312] = (36, 38, 42)
        frame[y_sw : y_sw + 45, 56:66] = sw_bgr
        if m_st == "alive":
            rem_m = max(0, min(125, int(m_sh)))
            for k in range(5):
                mx0 = 139 + int(round(k * 31.4))
                fill = min(25, rem_m)
                rem_m -= fill
                if fill > 0:
                    fw = max(1, int(round((fill / 25.0) * 28.0)))
                    frame[y_hp0 - 8 : y_hp0 - 2, mx0 : mx0 + fw] = m_sh_bgr
            mw = int(round((max(0, min(100, int(m_hp))) / 100.0) * 157.0))
            if mw > 0:
                frame[y_hp0 : y_hp0 + 7, 139 : 139 + mw] = (232, 232, 232)
        elif m_st == "knocked":
            frame[y_hp0 - 24 : y_hp0 - 12, 110:290] = (20, 22, 185)
            frame[y_hp0 : y_hp0 + 6, 139:265] = (28, 128, 170)
            frame[y_hp0 - 22 : y_hp0 + 8, 318:362] = (12, 12, 14)
            frame[y_hp0 - 18 : y_hp0 - 12, 324:356] = (20, 20, 215)
            frame[y_hp0 - 12 : y_hp0 + 2, 336:344] = (20, 20, 215)
        elif m_st == "dead":
            frame[y_hp0 - 10 : y_hp0 + 4, 145:265] = (35, 185, 55)
            frame[y_hp0 - 22 : y_hp0 + 8, 318:362] = (12, 16, 12)
            frame[y_hp0 - 16 : y_hp0 - 2, 326:354] = (35, 195, 65)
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
            fr = _render_synthetic_hud_frame(
                hp_pct=gt_hp,
                shield_val=gt_sh,
                shield_bgr=bgr,
                mate1_hp=90,
                mate2_hp=45,
                mate1_shield=75,
                mate2_shield=50,
            )
            tk = extract_squad_vitals_1d(fr, t_sec=120.0, aspect="16:9", bars=None, read_teammates=True, sample_swatches=True)
            self.assertTrue(tk.valid)
            self.assertEqual(tk.self_state, "alive")
            assert tk.self_hp is not None and tk.self_shield is not None
            self.assertLessEqual(abs(tk.self_hp - gt_hp), 3, msg=f"hp={tk.self_hp} vs {gt_hp}")
            self.assertLessEqual(abs(tk.self_shield - gt_sh), 4, msg=f"sh={tk.self_shield} vs {gt_sh}")
            self.assertEqual(tk.shield_tier, gt_tier)
            self.assertIsNotNone(tk.mate1_hp)
            self.assertIsNotNone(tk.mate2_hp)
            self.assertEqual(tk.mate1_state, "alive")
            self.assertEqual(tk.mate2_state, "alive")
            assert tk.mate1_hp is not None and tk.mate2_hp is not None
            assert tk.mate1_shield is not None and tk.mate2_shield is not None
            self.assertLessEqual(abs(tk.mate1_hp - 90), 5)
            self.assertLessEqual(abs(tk.mate2_hp - 45), 5)
            self.assertLessEqual(abs(tk.mate1_shield - 75), 5)
            self.assertLessEqual(abs(tk.mate2_shield - 50), 5)
            self.assertIsNotNone(tk.mate1_hue)
            self.assertIsNotNone(tk.mate2_hue)

        # 受击红闪帧与全白结算过曝帧必须诚实拒识为 invalid
        fr_red = _render_synthetic_hud_frame(hp_pct=70, shield_val=0, red_flash=True)
        self.assertFalse(extract_squad_vitals_1d(fr_red, aspect="16:9", bars=None).valid)
        fr_white = np.full((1080, 1920, 3), 235, dtype=np.uint8)
        self.assertFalse(extract_squad_vitals_1d(fr_white, aspect="16:9", bars=None).valid)

    def test_m7_white_armor_bright_bg_occlusion_and_3p_states(self) -> None:
        # 亮背景低对比一级白甲必须稳锁五十且不被后方亮橘墙干扰
        fr_bright_w = _render_synthetic_hud_frame(
            hp_pct=100,
            shield_val=50,
            shield_bgr=(172, 172, 172),
            self_ref_bgr=(112, 112, 112),
            self_white_val=200,
            mate1_hp=100,
            mate1_shield=50,
            mate1_shield_bgr=(172, 172, 172),
            mate2_hp=100,
            mate2_shield=100,
            mate2_shield_bgr=(210, 100, 225),
        )
        tk_bw = extract_squad_vitals_1d(fr_bright_w, aspect="16:9", bars=None, read_teammates=True)
        self.assertTrue(tk_bw.valid)
        self.assertEqual(tk_bw.self_state, "alive")
        assert tk_bw.self_shield is not None and tk_bw.mate1_shield is not None and tk_bw.mate2_shield is not None
        self.assertLessEqual(abs(tk_bw.self_shield - 50), 3)
        self.assertLessEqual(abs(tk_bw.mate1_shield - 50), 4)
        self.assertLessEqual(abs(tk_bw.mate2_shield - 100), 5)

        # 背包暗幕与半透明灰白遮挡全零帧必须拒识为 invalid
        fr_inv_dark = np.full((1080, 1920, 3), (68, 70, 72), dtype=np.uint8)
        self.assertFalse(extract_squad_vitals_1d(fr_inv_dark, aspect="16:9", bars=None).valid)
        fr_inv_gray = np.full((1080, 1920, 3), (132, 132, 132), dtype=np.uint8)
        self.assertFalse(extract_squad_vitals_1d(fr_inv_gray, aspect="16:9", bars=None).valid)

        # 自身真实倒地配合队友一倒地与队友二阵亡必须准确识别全队三态
        fr_down = _render_synthetic_hud_frame(
            hp_pct=0,
            shield_val=0,
            self_ref_bgr=(12, 12, 12),
            self_knocked=True,
            mate1_hp=0,
            mate1_state="knocked",
            mate2_hp=0,
            mate2_state="dead",
        )
        tk_dn = extract_squad_vitals_1d(fr_down, aspect="16:9", bars=None, read_teammates=True)
        self.assertTrue(tk_dn.valid)
        self.assertEqual(tk_dn.self_state, "knocked")
        self.assertEqual(tk_dn.self_hp, 0)
        self.assertEqual(tk_dn.self_shield, 0)
        self.assertEqual(tk_dn.mate1_state, "knocked")
        self.assertEqual(tk_dn.mate1_shield, 0)
        self.assertEqual(tk_dn.mate2_state, "dead")
        self.assertEqual(tk_dn.mate2_shield, 0)

        # 双排或单排空槽即使背景为红棕色墙体也必须严格置空绝不误报倒地
        fr_duo = _render_synthetic_hud_frame(
            hp_pct=100,
            shield_val=75,
            bg_bgr=(45, 55, 135),
            mate1_hp=None,
            mate1_state="empty",
            mate2_hp=100,
            mate2_shield=125,
            mate2_shield_bgr=(55, 65, 230),
            mate2_state="alive",
        )
        tk_duo = extract_squad_vitals_1d(fr_duo, aspect="16:9", bars=None, read_teammates=True)
        self.assertTrue(tk_duo.valid)
        self.assertIsNone(tk_duo.mate1_hp)
        self.assertIsNone(tk_duo.mate1_shield)
        self.assertIsNone(tk_duo.mate1_state)
        self.assertEqual(tk_duo.mate2_state, "alive")
        assert tk_duo.mate2_shield is not None
        self.assertLessEqual(abs(tk_duo.mate2_shield - 125), 5)

    def test_solve_vitals_timeline_filters_glitches_and_scores_trade_ratio(self) -> None:
        # 构造一波 10 秒交火 中间夹杂 1 帧打药白条闪跳 1 次瞬时全队遮挡骤降与 1 次自身碎甲
        raw_seq = [
            SquadVitalsTick(t=99.0, segment_id=0, self_hp=100, self_shield=75, shield_tier=3, mate1_hp=100, mate2_hp=100, valid=True, self_state="alive", mate1_shield=75, mate2_shield=50, mate1_state="alive", mate2_state="alive"),
            SquadVitalsTick(t=100.0, segment_id=0, self_hp=100, self_shield=75, shield_tier=3, mate1_hp=100, mate2_hp=100, valid=True, self_state="alive", mate1_shield=75, mate2_shield=50, mate1_state="alive", mate2_state="alive"),
            # 模拟半透明菜单瞬时遮挡全队骤降 随后三点五秒内弹回 须自动剥离
            SquadVitalsTick(t=100.5, segment_id=0, self_hp=10, self_shield=75, shield_tier=3, mate1_hp=0, mate2_hp=0, valid=True, self_state="alive", mate1_shield=0, mate2_shield=0, mate1_state=None, mate2_state=None),
            SquadVitalsTick(t=101.0, segment_id=0, self_hp=100, self_shield=75, shield_tier=3, mate1_hp=100, mate2_hp=100, valid=True, self_state="alive", mate1_shield=75, mate2_shield=50, mate1_state="alive", mate2_state="alive"),
            SquadVitalsTick(t=102.0, segment_id=0, self_hp=100, self_shield=100, shield_tier=4, mate1_hp=100, mate2_hp=100, valid=True, self_state="alive", mate1_shield=0, mate2_shield=50, mate1_state="knocked", mate2_state="alive"),
            SquadVitalsTick(t=103.0, segment_id=0, self_hp=100, self_shield=50, shield_tier=2, mate1_hp=100, mate2_hp=100, valid=True, self_state="alive", mate1_shield=75, mate2_shield=50, mate1_state="alive", mate2_state="alive"),
            SquadVitalsTick(t=104.0, segment_id=0, self_hp=100, self_shield=25, shield_tier=1, mate1_hp=100, mate2_hp=100, valid=True, self_state="alive", mate1_shield=75, mate2_shield=50, mate1_state="alive", mate2_state="alive"),
            SquadVitalsTick(t=105.0, segment_id=0, self_hp=92, self_shield=0, shield_tier=0, mate1_hp=100, mate2_hp=100, valid=True, self_state="alive", mate1_shield=50, mate2_shield=50, mate1_state="alive", mate2_state="alive"),
            SquadVitalsTick(t=106.0, segment_id=0, self_hp=65, self_shield=0, shield_tier=0, mate1_hp=100, mate2_hp=100, valid=True, self_state="alive", mate1_shield=50, mate2_shield=50, mate1_state="alive", mate2_state="alive"),
            SquadVitalsTick(t=107.0, segment_id=0, self_hp=65, self_shield=0, shield_tier=0, mate1_hp=100, mate2_hp=100, valid=True, self_state="alive", mate1_shield=50, mate2_shield=50, mate1_state="alive", mate2_state="alive"),
        ]
        fights = [{"fight_id": 1, "segment_id": 0, "t_start": 100.5, "t_last": 106.5, "total_damage": 165}]
        solved, breaks, f_sums = solve_vitals_timeline(raw_seq, fights)
        self.assertEqual(len(solved), len(raw_seq))
        # 半遮挡瞬时骤降帧已被剔除置空 单帧队友误倒地已被三点多数决纠回存活
        self.assertIsNone(solved[2].self_hp)
        self.assertEqual(solved[4].mate1_state, "alive")
        self.assertEqual(solved[4].mate1_shield, 75)
        self.assertEqual(len(breaks), 1)
        self.assertAlmostEqual(breaks[0], 105.0, delta=1.1)
        self.assertEqual(len(f_sums), 1)
        self.assertEqual(f_sums[0].entry_shield, 75)
        self.assertGreaterEqual(f_sums[0].damage_taken, 100)
        self.assertLessEqual(f_sums[0].damage_taken, 120)
        self.assertIsNotNone(f_sums[0].trade_ratio)
        assert f_sums[0].trade_ratio is not None
        self.assertGreater(f_sums[0].trade_ratio, 1.2)

    def test_colorblind_muted_mauve_swatch_and_non_alive_guard(self) -> None:
        # 模拟三色盲低饱和灰粉边框与卡片底部青色升级横幅 须准确采出灰粉而非误采青色
        fr = _render_synthetic_hud_frame(
            hp_pct=100,
            shield_val=75,
            mate1_hp=100,
            mate2_hp=100,
            mate1_swatch_bgr=(136, 114, 146),
            mate2_swatch_bgr=(45, 225, 225),
        )
        # 在队友一卡片底部写入高饱和青色升级提示条 模拟二级升级横幅污染场景
        fr[836:844, 54:76] = (230, 215, 40)
        tk = extract_squad_vitals_1d(fr, t_sec=60.0, aspect="16:9", bars=None, read_teammates=True, sample_swatches=True)
        self.assertTrue(tk.valid)
        self.assertIsNotNone(tk.mate1_hue)
        self.assertIsNotNone(tk.mate2_hue)
        assert tk.mate1_hue is not None and tk.mate2_hue is not None
        # 灰粉像素色相在三百至三百六十度之间 绝不能被下方一百八十度青条污染
        self.assertTrue(tk.mate1_hue >= 300.0 or tk.mate1_hue <= 15.0, msg=f"mate1_hue={tk.mate1_hue}")
        self.assertLessEqual(abs(tk.mate2_hue - 60.0), 10.0, msg=f"mate2_hue={tk.mate2_hue}")

        # 队友倒地红闪或阵亡绿卡时必须跳过色标采样 避免错误色相写入全局中位
        fr_kd = _render_synthetic_hud_frame(
            hp_pct=100,
            shield_val=75,
            mate1_hp=0,
            mate1_state="knocked",
            mate1_swatch_bgr=(20, 25, 230),
            mate2_hp=0,
            mate2_state="dead",
            mate2_swatch_bgr=(40, 210, 50),
        )
        tk_kd = extract_squad_vitals_1d(fr_kd, t_sec=61.0, aspect="16:9", bars=None, read_teammates=True, sample_swatches=True)
        self.assertTrue(tk_kd.valid)
        self.assertIsNone(tk_kd.mate1_hue)
        self.assertIsNone(tk_kd.mate2_hue)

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

    def test_validate_or_fallback_teammate_hues_palette_guard(self) -> None:
        # 常规与反序以及红绿蓝三种色盲合法双队友色相必须原样放行
        valid_pairs = [
            ((176.0, 38.0), (176.0, 38.0)),
            ((38.0, 176.0), (38.0, 176.0)),
            ((72.0, 38.0), (72.0, 38.0)),
            ((38.0, 82.0), (38.0, 82.0)),
            ((340.0, 42.0), (340.0, 42.0)),
            ((355.0, 40.0), (355.0, 40.0)),
            ((5.0, 40.0), (5.0, 40.0)),
            ((210.0, 40.0), (210.0, 40.0)),
            ((40.0, 228.0), (40.0, 228.0)),
            ((155.0, 24.0), (155.0, 24.0)),
            ((235.0, 66.0), (235.0, 66.0)),
            ((305.0, 45.0), (305.0, 45.0)),
            ((318.75, 60.0), (318.75, 60.0)),
            ((325.0, 45.0), (325.0, 45.0)),
            ((12.0, 45.0), (12.0, 45.0)),
            ((92.0, 38.0), (92.0, 38.0)),
            # 负角与超三百六十度输入须先规整到标准圆周角
            ((-184.0, 398.0), (176.0, 38.0)),
            ((-20.0, 402.0), (340.0, 42.0)),
            ((360.0, 38.0), (0.0, 38.0)),
        ]
        for (h0, h1), expected in valid_pairs:
            out, fell_back, reason = validate_or_fallback_teammate_hues(h0, h1)
            self.assertFalse(fell_back, msg=f"pair={(h0, h1)} fell_back reason={reason}")
            self.assertEqual(reason, "ok")
            self.assertAlmostEqual(out[0], expected[0], places=6)
            self.assertAlmostEqual(out[1], expected[1], places=6)

        # 导播污染同色色相与双相近色必须触发重复色相回退
        dup_cases = [
            (32.0, 32.0),
            (35.0, 50.0),
            (350.0, 10.0),
            (72.0, 60.0),
        ]
        for h0, h1 in dup_cases:
            out, fell_back, reason = validate_or_fallback_teammate_hues(h0, h1)
            self.assertEqual(out, (176.0, 38.0), msg=f"dup={(h0, h1)}")
            self.assertTrue(fell_back)
            self.assertEqual(reason, "duplicate_hue")

        # 导播单色系污染及双红双蓝双绿双暖等非法组合必须整体回退默认色板
        invalid_pairs = [
            (110.0, 75.0),
            (8.0, 340.0),
            (10.0, 330.0),
            (170.0, 210.0),
            (100.0, 135.0),
            (120.0, 38.0),
            (25.0, 65.0),
            (25.0, 66.0),
            (66.0, 38.0),
            (280.0, 38.0),
        ]
        for h0, h1 in invalid_pairs:
            out, fell_back, reason = validate_or_fallback_teammate_hues(h0, h1)
            self.assertEqual(out, (176.0, 38.0), msg=f"invalid={(h0, h1)}")
            self.assertTrue(fell_back)
            self.assertEqual(reason, "out_of_palette")

        # 双槽均缺失或非有限数必须直接回退默认先验
        for h0, h1 in [
            (None, None),
            (float("nan"), None),
            (float("inf"), float("-inf")),
            (None, float("nan")),
        ]:
            out, fell_back, reason = validate_or_fallback_teammate_hues(h0, h1)
            self.assertEqual(out, (176.0, 38.0))
            self.assertTrue(fell_back)
            self.assertEqual(reason, "missing_hue")

        # 仅单槽有效且落在合法单槽色带时保留该槽并按互补默认补齐
        partial_cases = [
            ((38.0, None), (38.0, 176.0)),
            ((None, 38.0), (176.0, 38.0)),
            ((66.0, None), (66.0, 176.0)),
            ((176.0, None), (176.0, 38.0)),
            ((None, 210.0), (38.0, 210.0)),
            ((72.0, float("nan")), (72.0, 38.0)),
            ((340.0, float("inf")), (340.0, 38.0)),
            ((-184.0, None), (176.0, 38.0)),
        ]
        for (h0, h1), expected in partial_cases:
            out, fell_back, reason = validate_or_fallback_teammate_hues(h0, h1)
            self.assertEqual(out, expected, msg=f"partial={(h0, h1)}")
            self.assertTrue(fell_back)
            self.assertEqual(reason, "partial_missing_hue")

        # 单槽有效但自身处于非法导播色带时必须整体回退默认色板
        for h0, h1 in [(110.0, None), (None, 280.0), (18.0, float("nan")), (None, 140.0)]:
            out, fell_back, reason = validate_or_fallback_teammate_hues(h0, h1)
            self.assertEqual(out, (176.0, 38.0), msg=f"bad_partial={(h0, h1)}")
            self.assertTrue(fell_back)
            self.assertEqual(reason, "out_of_palette")

    def test_squashed_16x10_and_4x3_with_missing_aspect_never_hallucinate_zero_shield(self) -> None:
        # 构造真实十六比十全屏压入十六比九与四比三拉伸压入十六比九帧 模拟离线复盘未传入正确画幅比例
        def render_squashed(canvas_h: int, hp_pct: int, shield_val: int, shield_bgr: tuple[int, int, int]) -> np.ndarray:
            fr_1080 = _render_synthetic_hud_frame(
                hp_pct=hp_pct,
                shield_val=shield_val,
                shield_bgr=shield_bgr,
                mate1_hp=None,
                mate2_hp=None,
                mate1_state="empty",
                mate2_state="empty",
            )
            dy = canvas_h - 1080
            canvas = np.full((canvas_h, 1920, 3), (34, 38, 42), dtype=np.uint8)
            canvas[dy : dy + 1080, :] = fr_1080
            return cv2.resize(canvas, (1920, 1080), interpolation=cv2.INTER_AREA)

        # 十六比十白甲五十与红甲一百二十五以及四比三蓝甲七十五 均须在未传比例时精准找回护甲绝不误报零甲
        for ch, gt_hp, gt_sh, bgr in (
            (1200, 100, 50, (238, 238, 238)),
            (1200, 100, 125, (65, 80, 235)),
            (1440, 100, 75, (230, 175, 45)),
        ):
            sq = render_squashed(ch, gt_hp, gt_sh, bgr)
            tk = extract_squad_vitals_1d(sq, aspect=None, bars=(0.0, 0.0, 0.0, 0.0), read_teammates=False)
            self.assertTrue(tk.valid, msg=f"ch={ch} sh={gt_sh}")
            self.assertEqual(tk.self_state, "alive")
            assert tk.self_hp is not None and tk.self_shield is not None
            self.assertLessEqual(abs(tk.self_hp - gt_hp), 5, msg=f"ch={ch} hp={tk.self_hp}")
            self.assertLessEqual(abs(tk.self_shield - gt_sh), 8, msg=f"ch={ch} sh={tk.self_shield} vs {gt_sh}")

        # 未标定拉伸偏移下若护甲槽全空无法确认 必须诚实返回空值避免触发假残甲零盾诊断
        sq_empty = render_squashed(1200, 100, 0, (230, 175, 45))
        tk_empty = extract_squad_vitals_1d(sq_empty, aspect=None, bars=(0.0, 0.0, 0.0, 0.0), read_teammates=False)
        self.assertTrue(tk_empty.valid)
        self.assertIsNone(tk_empty.self_shield)


if __name__ == "__main__":
    unittest.main()
