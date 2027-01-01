"""无底图小地图队友燕尾标检测推理与等变模型导出单元测试"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from replay import (
    DART160_CENTER_PX,
    DART160_DEFAULT_ALPHA_SHAPE,
    DART160_DEFAULT_DM,
    DART160_DEFAULT_INTERIOR_HALF_PX,
    DART160_DEFAULT_OFF_SCALE,
    DART160_DEFAULT_ORTH_PEN,
    DART160_GRID_SIZE,
    DART160_INPUT_SIZE,
    DEFAULT_DART160_THRESHOLDS,
    TeammateDart160Inferencer,
    build_dart160_input_6ch,
    crop_minimap_160,
    decode_dart160_peaks,
    hue_deg_to_crcb_unit,
    screen_offset_to_north,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_ONNX = importlib.util.find_spec("onnx") is not None


def _ref_build_6ch(
    mm_bgr: np.ndarray,
    h0: float | None,
    h1: float | None,
    dm: float = DART160_DEFAULT_DM,
    orth_pen: float = DART160_DEFAULT_ORTH_PEN,
) -> np.ndarray:
    """朴素浮点参考实现 用于比对向量化预处理数值一致性"""
    mm_160 = cv2.resize(mm_bgr, (DART160_INPUT_SIZE, DART160_INPUT_SIZE)) if mm_bgr.shape[:2] != (160, 160) else mm_bgr
    ycc = cv2.cvtColor(mm_160, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    y = ycc[:, :, 0]
    cr_c = ycc[:, :, 1] - 128.0
    cb_c = ycc[:, :, 2] - 128.0
    out = np.zeros((6, DART160_INPUT_SIZE, DART160_INPUT_SIZE), dtype=np.float32)
    out[0] = (y - 128.0) * (1.0 / 128.0)
    y_m9 = cv2.boxFilter(y, cv2.CV_32F, (9, 9), borderType=cv2.BORDER_REPLICATE)
    out[1] = (y - y_m9) * (1.0 / 64.0)
    if dm != 0.0:
        cr_dm = cr_c - float(dm) * cv2.boxFilter(cr_c, cv2.CV_32F, (15, 15), borderType=cv2.BORDER_REPLICATE)
        cb_dm = cb_c - float(dm) * cv2.boxFilter(cb_c, cv2.CV_32F, (15, 15), borderType=cv2.BORDER_REPLICATE)
    else:
        cr_dm, cb_dm = cr_c, cb_c
    out[2] = np.hypot(cr_dm, cb_dm) * (1.0 / 128.0)
    yy, xx = np.ogrid[:DART160_INPUT_SIZE, :DART160_INPUT_SIZE]
    out[3] = np.exp(-((xx.astype(np.float32) - DART160_CENTER_PX) ** 2 + (yy.astype(np.float32) - DART160_CENTER_PX) ** 2) / (2.0 * 4.5 * 4.5))
    cr_q = cr_dm * (1.0 / 128.0)
    cb_q = cb_dm * (1.0 / 128.0)
    for slot, h in ((0, h0), (1, h1)):
        if h is None or not math.isfinite(float(h)):
            continue
        ur, ub = hue_deg_to_crcb_unit(float(h))
        out[4 + slot] = (cr_q * ur + cb_q * ub) - float(orth_pen) * np.abs(-cr_q * ub + cb_q * ur)
    return out


class TestReplayTeammateDart160(unittest.TestCase):
    """零 PyTorch 多画幅裁剪 特征对称性 峰值解码与回退测试"""

    def test_zero_torch_import_boundary(self) -> None:
        """确认导入无底图模块不会触发 PyTorch 加载"""
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import replay.teammate_dart160; assert 'torch' not in sys.modules",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_crop_minimap_160_multi_aspect(self) -> None:
        """验证多画幅分辨率及黑边模式均输出标准正方形一百六十裁片"""
        cases = (
            ((1080, 1920, 3), "16:9", "auto"),
            ((1200, 1920, 3), "16:10", "auto"),
            ((1440, 3440, 3), "21:9", "auto"),
            ((1080, 1920, 3), "4:3-stretch", None),
            ((1080, 1920, 3), "4:3-bars", "auto"),
            ((2160, 3840, 3), "16:9", "auto"),
            ((1280, 1440, 3), "9:8", "auto"),
        )
        for shape, aspect, bars in cases:
            frame = np.full(shape, 80, dtype=np.uint8)
            if aspect == "4:3-bars":
                frame[:, :240] = 0
                frame[:, -240:] = 0
            crop = crop_minimap_160(frame, aspect=aspect, bars=bars)
            self.assertEqual(crop.shape, (DART160_INPUT_SIZE, DART160_INPUT_SIZE, 3))
            self.assertEqual(crop.dtype, np.uint8)

    def test_input_6ch_parity_so2_swap_and_none(self) -> None:
        """验证向量化特征对齐 旋转不变 双槽交换对称及空色相清零"""
        rng = np.random.default_rng(123)
        mm = rng.integers(0, 256, (DART160_INPUT_SIZE, DART160_INPUT_SIZE, 3), dtype=np.uint8)
        x_fast = build_dart160_input_6ch(mm, 72.0, 38.0)
        x_ref = _ref_build_6ch(mm, 72.0, 38.0)
        self.assertEqual(x_fast.shape, (6, DART160_INPUT_SIZE, DART160_INPUT_SIZE))
        self.assertEqual(x_fast.dtype, np.float32)
        self.assertLess(float(np.abs(x_fast - x_ref).max()), 1e-6)

        # 验证写入外部预分配缓冲与非标准尺寸自动缩放
        buf = np.empty((6, DART160_INPUT_SIZE, DART160_INPUT_SIZE), dtype=np.float32)
        ret = build_dart160_input_6ch(mm, 72.0, 38.0, out=buf)
        self.assertIs(ret, buf)
        np.testing.assert_allclose(buf, x_ref, atol=1e-6)
        mm_big = cv2.resize(mm, (240, 240))
        x_big = build_dart160_input_6ch(mm_big, 72.0, 38.0)
        self.assertEqual(x_big.shape, (6, DART160_INPUT_SIZE, DART160_INPUT_SIZE))

        # 验证色度平面连续旋转不变性
        ycc_c = cv2.cvtColor(mm, cv2.COLOR_BGR2YCrCb).astype(np.float32) - 128.0
        cr0, cb0 = ycc_c[:, :, 1], ycc_c[:, :, 2]
        u0 = hue_deg_to_crcb_unit(176.0)
        u1 = hue_deg_to_crcb_unit(38.0)
        phi = 1.123456
        cp, sp = math.cos(phi), math.sin(phi)

        def _query_from_cc(cr: np.ndarray, cb: np.ndarray, uv: tuple[float, float]) -> np.ndarray:
            cr_dm = cr - DART160_DEFAULT_DM * cv2.boxFilter(cr, cv2.CV_32F, (15, 15), borderType=cv2.BORDER_REPLICATE)
            cb_dm = cb - DART160_DEFAULT_DM * cv2.boxFilter(cb, cv2.CV_32F, (15, 15), borderType=cv2.BORDER_REPLICATE)
            par = (cr_dm * uv[0] + cb_dm * uv[1]) * (1.0 / 128.0)
            orth = (-cr_dm * uv[1] + cb_dm * uv[0]) * (1.0 / 128.0)
            return par - DART160_DEFAULT_ORTH_PEN * np.abs(orth)

        cr_r = cp * cr0 - sp * cb0
        cb_r = sp * cr0 + cp * cb0
        u0_r = (cp * u0[0] - sp * u0[1], sp * u0[0] + cp * u0[1])
        u1_r = (cp * u1[0] - sp * u1[1], sp * u1[0] + cp * u1[1])
        self.assertLess(float(np.abs(_query_from_cc(cr0, cb0, u0) - _query_from_cc(cr_r, cb_r, u0_r)).max()), 1e-5)
        self.assertLess(float(np.abs(_query_from_cc(cr0, cb0, u1) - _query_from_cc(cr_r, cb_r, u1_r)).max()), 1e-5)

        # 验证双槽交换对称 独立返回缓冲无别名覆盖与空值及非有限色相清零 容许底层向量开方末位舍入
        x_sw = build_dart160_input_6ch(mm, 38.0, 72.0)
        self.assertFalse(np.shares_memory(x_fast, x_sw))
        np.testing.assert_allclose(x_fast[:4], x_sw[:4], atol=1e-6, rtol=0.0)
        np.testing.assert_allclose(x_fast[4], x_sw[5], atol=1e-6, rtol=0.0)
        np.testing.assert_allclose(x_fast[5], x_sw[4], atol=1e-6, rtol=0.0)

        x_nan = build_dart160_input_6ch(mm, None, float("nan"))
        self.assertTrue(np.all(x_nan[4] == 0.0))
        self.assertTrue(np.all(x_nan[5] == 0.0))

    def test_decode_peaks_subpixel_rot_gate_dead_and_max_k(self) -> None:
        """验证亚像素偏移 航向逆旋 外环形态门控 边界截断及阵亡屏蔽"""
        logits = np.full((7, DART160_GRID_SIZE, DART160_GRID_SIZE), -10.0, dtype=np.float32)
        logits[0] = 0.0
        # 槽位零外环点 测试亚像素偏置与形态概率门控
        py0, px0 = 12, 26
        logits[1, py0, px0] = 1.2
        logits[2, py0, px0] = 0.5
        logits[3, py0, px0] = -0.3
        logits[0, py0, px0] = -1.2

        # 槽位零中心点 位于八像素内不得施加形态门控降权
        py_c, px_c = 19, 19
        logits[1, py_c, px_c] = 1.0
        logits[2, py_c, px_c] = 0.0
        logits[3, py_c, px_c] = 0.0
        logits[0, py_c, px_c] = -6.0

        # 槽位零边界外角点 必须被过滤
        logits[1, 0, 0] = 5.0
        logits[2, 0, 0] = 0.0
        logits[3, 0, 0] = 0.0

        # 槽位一测试阵亡屏蔽
        logits[4, 20, 30] = 3.0

        # 固定北向验证外环门控与中心豁免以及坐标换算
        res_fix = decode_dart160_peaks(logits, is_rot=False, min_prob=0.16, dead_slots=(1,), max_k=2)
        self.assertEqual(res_fix[1], [])
        self.assertEqual(len(res_fix[0]), 2)
        # 中心点未受低形态概率抑制应排在首位
        ctr_item = res_fix[0][0]
        outer_item = res_fix[0][1]
        exp_ps_c = 1.0 / (1.0 + math.exp(-1.0))
        self.assertAlmostEqual(ctr_item["prob"], exp_ps_c, places=5)
        self.assertLess(math.hypot(ctr_item["dx_160"], ctr_item["dy_160"]), 8.0)

        exp_u = 4.0 * px0 + 2.0 + DART160_DEFAULT_OFF_SCALE * math.tanh(0.5)
        exp_v = 4.0 * py0 + 2.0 + DART160_DEFAULT_OFF_SCALE * math.tanh(-0.3)
        exp_dx160 = exp_u - DART160_CENTER_PX
        exp_dy160 = exp_v - DART160_CENTER_PX
        exp_ps_o = 1.0 / (1.0 + math.exp(-1.2))
        exp_psh_o = 1.0 / (1.0 + math.exp(1.2))
        exp_sc_o = exp_ps_o * (exp_psh_o ** DART160_DEFAULT_ALPHA_SHAPE)
        self.assertAlmostEqual(outer_item["u_160"], exp_u, places=4)
        self.assertAlmostEqual(outer_item["v_160"], exp_v, places=4)
        self.assertAlmostEqual(outer_item["dx"], exp_dx160 * 0.6, places=4)
        self.assertAlmostEqual(outer_item["dy"], exp_dy160 * 0.6, places=4)
        self.assertAlmostEqual(outer_item["r_px"], math.hypot(exp_dx160 * 0.6, exp_dy160 * 0.6), places=4)
        self.assertAlmostEqual(outer_item["prob"], exp_sc_o, places=5)

        # 验证所有候选严格位于边界内域
        for cand in res_fix[0]:
            self.assertLessEqual(max(abs(cand["dx_screen_160"]), abs(cand["dy_screen_160"])), DART160_DEFAULT_INTERIOR_HALF_PX)

        # 验证旋转模式下逆旋回正北公式严格一致
        res_rot = decode_dart160_peaks(logits, is_rot=True, heading_deg=37.5, min_prob=0.16, dead_slots=(1,), max_k=2)
        rot_outer = res_rot[0][1]
        exp_nx, exp_ny = screen_offset_to_north(exp_dx160, exp_dy160, 37.5)
        self.assertAlmostEqual(rot_outer["dx_160"], exp_nx, places=4)
        self.assertAlmostEqual(rot_outer["dy_160"], exp_ny, places=4)
        self.assertAlmostEqual(rot_outer["dx"], exp_nx * 0.6, places=4)
        self.assertAlmostEqual(rot_outer["dy"], exp_ny * 0.6, places=4)

        # 验证 max_k 截断
        res_one = decode_dart160_peaks(logits, max_k=1)
        self.assertEqual(len(res_one[0]), 1)

    def test_inferencer_missing_weight_and_strict(self) -> None:
        """验证缺失权重优雅回退与严格模式抛出异常"""
        with tempfile.TemporaryDirectory() as tmp:
            missing_dir = Path(tmp) / "不存在的目录"
            inf = TeammateDart160Inferencer(model_dir=missing_dir, strict=False)
            self.assertFalse(inf.available)
            mm = np.full((DART160_INPUT_SIZE, DART160_INPUT_SIZE, 3), 80, dtype=np.uint8)
            self.assertIsNone(inf.predict_frame(mm, 72.0, 38.0))
            self.assertIsNone(inf.predict_full_frame(np.zeros((1080, 1920, 3), dtype=np.uint8), 72.0, 38.0))
            self.assertEqual(
                set(DEFAULT_DART160_THRESHOLDS.keys()),
                {"t_birth", "t_birth_2f", "t_keep", "ctr_birth_margin"},
            )
            self.assertEqual(inf.thresholds, DEFAULT_DART160_THRESHOLDS)
            with self.assertRaises(FileNotFoundError):
                TeammateDart160Inferencer(model_dir=missing_dir, strict=True)


@unittest.skipUnless(HAS_TORCH and HAS_ONNX, "requires torch and onnx")
class TestTeammateDart160TorchExport(unittest.TestCase):
    """无底图置换等变网络 折叠精度 中文路径导出与端到端推理测试"""

    def test_equivariance_fold_unicode_export_and_e2e(self) -> None:
        """校验参数量 反对称初始化 等变性 折叠误差 FP32 FP16 导出及黑屏拦截"""
        import torch
        import torch.nn as nn

        from model.teammate_dart160 import S2SplitPermNet160, export_teammate_dart160_onnx, s2_antisym_ratio

        torch.manual_seed(11)
        model = S2SplitPermNet160().cpu().train()
        self.assertAlmostEqual(s2_antisym_ratio(model.s1_c), 1.0, places=6)

        with torch.no_grad():
            for _ in range(3):
                _ = model(torch.rand(4, 6, DART160_INPUT_SIZE, DART160_INPUT_SIZE))
        model.eval()
        deploy = model.to_deploy_module().cpu().eval()
        self.assertEqual(sum(p.numel() for p in deploy.parameters()), 17775)

        x = torch.rand(2, 6, DART160_INPUT_SIZE, DART160_INPUT_SIZE)
        x_sw = x.clone()
        x_sw[:, 4] = x[:, 5]
        x_sw[:, 5] = x[:, 4]
        with torch.no_grad():
            y = model(x)
            yd = deploy(x)
            y_sw = deploy(x_sw)
            md = copy.deepcopy(deploy).double().eval()
            yd64 = md(x.double())
            ysw64 = md(x_sw.double())

        self.assertLess(float((y - yd).abs().max().item()), 1e-5)
        eq64 = max(
            float((yd64[:, 0] - ysw64[:, 0]).abs().max().item()),
            float((yd64[:, 1:4] - ysw64[:, 4:7]).abs().max().item()),
            float((yd64[:, 4:7] - ysw64[:, 1:4]).abs().max().item()),
        )
        eq32 = max(
            float((yd[:, 0] - y_sw[:, 0]).abs().max().item()),
            float((yd[:, 1:4] - y_sw[:, 4:7]).abs().max().item()),
            float((yd[:, 4:7] - y_sw[:, 1:4]).abs().max().item()),
        )
        self.assertLess(eq64, 1e-12)
        self.assertLess(eq32, 1e-5)

        with tempfile.TemporaryDirectory() as tmp:
            cn_dir = Path(tmp) / "中文权重目录"
            p32 = cn_dir / "teammate_dart160_6ch_40.onnx"
            p16 = cn_dir / "teammate_dart160_6ch_40_fp16.onnx"
            meta_p = Path(f"{p32}.meta.json")
            custom_thr = {"t_birth": 0.48, "t_birth_2f": 0.30, "t_keep": 0.14, "ctr_birth_margin": 0.18}
            info = export_teammate_dart160_onnx(
                model,
                p32,
                out_fp16_path=p16,
                meta_path=meta_p,
                recommended_thresholds=custom_thr,
            )
            self.assertEqual(info["deploy_params"], 17775)
            for forbidden in ("BatchNormalization", "Slice", "Concat"):
                self.assertNotIn(forbidden, info["op_types"])

            inf16 = TeammateDart160Inferencer(model_dir=cn_dir, strict=True)
            self.assertTrue(inf16.available)
            self.assertEqual(inf16.thresholds, custom_thr)
            inf32 = TeammateDart160Inferencer(model_path=p32, strict=True)
            self.assertTrue(inf32.available)

            # 损坏元数据应安全回退默认阈值而不中断加载
            Path(f"{p16}.meta.json").write_text("{broken", encoding="utf-8")
            inf16_bad = TeammateDart160Inferencer(model_path=p16, strict=True)
            self.assertTrue(inf16_bad.available)
            self.assertEqual(inf16_bad.thresholds, DEFAULT_DART160_THRESHOLDS)

            ref16 = copy.deepcopy(deploy).cpu().eval()
            with torch.no_grad():
                for mod in ref16.modules():
                    if isinstance(mod, nn.Conv2d):
                        mod.weight.copy_(mod.weight.half().float())
                        if mod.bias is not None:
                            mod.bias.copy_(mod.bias.half().float())

            for bs in (1, 4):
                xb = torch.rand(bs, 6, DART160_INPUT_SIZE, DART160_INPUT_SIZE)
                with torch.no_grad():
                    ref_f32 = model(xb).numpy()
                    ref_f16 = ref16(xb).numpy()
                inp = xb.numpy()[0] if bs == 1 else xb.numpy()
                out32 = inf32.infer_logits(inp)
                out16 = inf16.infer_logits(inp)
                if bs == 1:
                    self.assertEqual(out32.shape, (7, DART160_GRID_SIZE, DART160_GRID_SIZE))
                    self.assertLess(float(np.abs(out32 - ref_f32[0]).max()), 1e-4)
                    self.assertLess(float(np.abs(out16 - ref_f16[0]).max()), 1e-4)
                else:
                    self.assertEqual(out32.shape, (4, 7, DART160_GRID_SIZE, DART160_GRID_SIZE))
                    self.assertLess(float(np.abs(out32 - ref_f32).max()), 1e-4)
                    self.assertLess(float(np.abs(out16 - ref_f16).max()), 1e-4)

            # 黑屏与半遮罩载入帧必须被安全拦截并返回空候选集
            dark_mm = np.full((DART160_INPUT_SIZE, DART160_INPUT_SIZE, 3), 5, dtype=np.uint8)
            self.assertEqual(inf32.predict_frame(dark_mm, 72.0, 38.0, min_prob=0.0), {0: [], 1: []})
            partial_dark = np.zeros((DART160_INPUT_SIZE, DART160_INPUT_SIZE, 3), dtype=np.uint8)
            partial_dark[:, :56] = 100
            self.assertEqual(inf32.predict_frame(partial_dark, 72.0, 38.0, min_prob=0.0), {0: [], 1: []})

            # 验证单帧与全屏多画幅接口返回完整兼容字段
            mm = np.full((DART160_INPUT_SIZE, DART160_INPUT_SIZE, 3), 100, dtype=np.uint8)
            preds = inf32.predict_frame(mm, 176.0, 38.0, min_prob=0.0)
            full_img = np.full((1080, 1920, 3), 100, dtype=np.uint8)
            full_preds = inf32.predict_full_frame(full_img, 176.0, None, aspect="4:3-stretch", bars=None, min_prob=0.0)
            expected_keys = {
                "slot",
                "dx",
                "dy",
                "r_px",
                "prob",
                "u_160",
                "v_160",
                "dx_160",
                "dy_160",
                "dx_screen_160",
                "dy_screen_160",
                "p_slot",
                "p_shape",
            }
            assert preds is not None and full_preds is not None
            self.assertEqual(full_preds[1], [])
            for slot in (0, 1):
                for item in preds[slot]:
                    self.assertEqual(set(item.keys()), expected_keys)

            saved_meta = json.loads(meta_p.read_text(encoding="utf-8"))
            self.assertEqual(saved_meta["schema"], "teammate_dart160_v2")
            self.assertIn("fp32_sha256", saved_meta)
            self.assertIn("fp16_sha256", saved_meta)
