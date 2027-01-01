"""小地图队友残差热图推理与等变模型导出单元测试"""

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
    DEFAULT_HEATMAP_THRESHOLDS,
    HEATMAP_INPUT_SIZE,
    HEATMAP_OUTPUT_SIZE,
    TeammateHeatmapInferencer,
    build_teammate_heatmap_input_5ch,
    decode_teammate_heatmap_peaks,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_ONNX = importlib.util.find_spec("onnx") is not None


class TestReplayTeammateHeatmap(unittest.TestCase):
    """零 PyTorch 推理输入特征 峰值解码与缺失权重回退测试"""

    def test_zero_torch_import_boundary(self) -> None:
        """确认导入 replay 热图模块时不会触发 PyTorch 加载"""
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import replay.teammate_heatmap; assert 'torch' not in sys.modules",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_input_5ch_shape_mask_none_wrap_and_swap(self) -> None:
        """验证五通道形状 黑角清零 空色相清零 环形跨零匹配与双槽交换对称性"""
        mm = np.full((HEATMAP_INPUT_SIZE, HEATMAP_INPUT_SIZE, 3), 120, dtype=np.uint8)
        at = np.full((HEATMAP_INPUT_SIZE, HEATMAP_INPUT_SIZE, 3), 80, dtype=np.uint8)
        # 左上角写入无效黑角像素
        mm[:10, :10] = 0
        # 中心区域写入接近零度红色的饱和像素 用于检验三百五十五度与五度环绕
        red_bgr = cv2.cvtColor(np.uint8([[[178, 220, 220]]]), cv2.COLOR_HSV2BGR)[0, 0]
        mm[40:56, 40:56] = red_bgr

        # 验证跨零度环形色相匹配与无效黑角清零
        x_wrap_a = build_teammate_heatmap_input_5ch(mm, at, 355.0, 175.0)
        x_wrap_b = build_teammate_heatmap_input_5ch(mm, at, 5.0, 175.0)
        self.assertEqual(x_wrap_a.shape, (5, HEATMAP_INPUT_SIZE, HEATMAP_INPUT_SIZE))
        self.assertEqual(x_wrap_a.dtype, np.float32)
        self.assertTrue(np.all(x_wrap_a[:, :10, :10] == 0.0))
        self.assertGreater(float(x_wrap_a[3, 48, 48]), 0.90)
        self.assertGreater(float(x_wrap_b[3, 48, 48]), 0.90)

        # 验证近色相红绿色盲逐像素胜者独占与严格交换对称
        green_bgr = cv2.cvtColor(np.uint8([[[36, 220, 220]]]), cv2.COLOR_HSV2BGR)[0, 0]
        orange_bgr = cv2.cvtColor(np.uint8([[[19, 220, 220]]]), cv2.COLOR_HSV2BGR)[0, 0]
        mm_cb = np.full((HEATMAP_INPUT_SIZE, HEATMAP_INPUT_SIZE, 3), 80, dtype=np.uint8)
        mm_cb[20:32, 20:32] = green_bgr
        mm_cb[60:72, 60:72] = orange_bgr
        x_cb = build_teammate_heatmap_input_5ch(mm_cb, at, 72.0, 38.0)
        self.assertGreater(float(x_cb[3, 26, 26]), 0.90)
        self.assertEqual(float(x_cb[4, 26, 26]), 0.0)
        self.assertGreater(float(x_cb[4, 66, 66]), 0.90)
        self.assertEqual(float(x_cb[3, 66, 66]), 0.0)

        x_cb_sw = build_teammate_heatmap_input_5ch(mm_cb, at, 38.0, 72.0)
        np.testing.assert_array_equal(x_cb[:3], x_cb_sw[:3])
        np.testing.assert_array_equal(x_cb[3], x_cb_sw[4])
        np.testing.assert_array_equal(x_cb[4], x_cb_sw[3])

        # 任一槽位色相为空时对应通道必须全零
        x_none = build_teammate_heatmap_input_5ch(mm, at, None, 5.0)
        self.assertTrue(np.all(x_none[3] == 0.0))
        self.assertGreater(float(x_none[4, 48, 48]), 0.90)

    def test_decode_peaks_subpixel_dead_boundary_and_max_k(self) -> None:
        """验证亚像素质心精度 阵亡槽位屏蔽 旋转与固定边界过滤及数量截断"""
        yy, xx = np.meshgrid(
            np.arange(HEATMAP_OUTPUT_SIZE, dtype=np.float32),
            np.arange(HEATMAP_OUTPUT_SIZE, dtype=np.float32),
            indexing="ij",
        )
        probs = np.zeros((2, HEATMAP_OUTPUT_SIZE, HEATMAP_OUTPUT_SIZE), dtype=np.float32)

        # 槽位零植入三乘三窗口内完整支撑的非整数亚像素高斯峰值 验证软质心定位误差低于零点一五像素
        tx48, ty48 = 18.35, 29.60
        probs[0] = 0.88 * np.exp(-0.5 * ((xx - tx48) ** 2 + (yy - ty48) ** 2) / (0.75 * 0.75))
        # 再植入两个次峰与一个超界角峰
        probs[0] = np.maximum(probs[0], 0.55 * np.exp(-0.5 * ((xx - 10.0) ** 2 + (yy - 10.0) ** 2)))
        probs[0] = np.maximum(probs[0], 0.40 * np.exp(-0.5 * ((xx - 35.0) ** 2 + (yy - 35.0) ** 2)))
        # 左上角坐标在旋转圆内域之外但在固定北方形内域边缘之外
        probs[0, 1, 1] = 0.95
        # 位于旋转圆外但在固定北方形内域之内的角峰
        probs[0, 4, 4] = 0.72

        probs[1, 24, 24] = 0.92

        res_rot = decode_teammate_heatmap_peaks(probs, is_rot=True, min_prob=0.18, dead_slots=(1,), max_k=2)
        self.assertEqual(res_rot[1], [])
        self.assertEqual(len(res_rot[0]), 2)
        self.assertGreaterEqual(res_rot[0][0]["prob"], res_rot[0][1]["prob"])

        exp_dx = (2.0 * tx48 + 0.5) - 47.5
        exp_dy = (2.0 * ty48 + 0.5) - 47.5
        err = math.hypot(res_rot[0][0]["dx"] - exp_dx, res_rot[0][0]["dy"] - exp_dy)
        self.assertLess(err, 0.15)
        # 旋转模式不得包含圆外角峰
        for cand in res_rot[0]:
            self.assertLessEqual(cand["r_px"], 36.5)

        res_fix = decode_teammate_heatmap_peaks(probs, is_rot=False, min_prob=0.18, dead_slots=(), max_k=5)
        self.assertEqual(len(res_fix[1]), 1)
        # 固定模式保留方形内域角峰但过滤最外角点
        self.assertTrue(any(abs(c["dx"] - (-39.0)) < 1.5 and abs(c["dy"] - (-39.0)) < 1.5 for c in res_fix[0]))
        self.assertFalse(any(abs(c["dx"] - (-45.0)) < 1.5 for c in res_fix[0]))

    def test_inferencer_missing_weight_and_corrupt_meta(self) -> None:
        """验证缺权重优雅回退 严格模式抛错以及损坏元数据安全回退默认值"""
        with tempfile.TemporaryDirectory() as tmp:
            missing_dir = Path(tmp) / "不存在的目录"
            inf = TeammateHeatmapInferencer(model_dir=missing_dir, strict=False)
            self.assertFalse(inf.available)
            mm = np.zeros((HEATMAP_INPUT_SIZE, HEATMAP_INPUT_SIZE, 3), dtype=np.uint8)
            self.assertIsNone(inf.predict_frame(mm, mm, 120.0, 40.0))
            self.assertEqual(inf.thresholds, DEFAULT_HEATMAP_THRESHOLDS)

            with self.assertRaises(FileNotFoundError):
                TeammateHeatmapInferencer(model_dir=missing_dir, strict=True)


@unittest.skipUnless(HAS_TORCH and HAS_ONNX, "requires torch and onnx")
class TestTeammateHeatmapTorchExport(unittest.TestCase):
    """等变网络 批归一化折叠 中文路径 FP32 与 FP16 导出加载端到端测试"""

    def test_equivariance_fold_and_unicode_onnx_export(self) -> None:
        """校验严格双槽等变性 折叠误差 中文路径导出与 OpenCV dnn 数值对齐"""
        import torch
        import torch.nn as nn

        from model.teammate_heatmap import S2BlockCircUNet33, export_teammate_heatmap_onnx

        torch.manual_seed(7)
        model = S2BlockCircUNet33(c1_half=8, c2_half=16, c3_half=24, in_ch=5).cpu().train()
        n_params = sum(p.numel() for p in model.parameters())
        self.assertEqual(n_params, 8665)

        with torch.no_grad():
            for _ in range(4):
                _ = model(torch.rand(8, 5, HEATMAP_INPUT_SIZE, HEATMAP_INPUT_SIZE))
        model.eval()

        # 双精度与单精度交换等变性验证
        x = torch.rand(4, 5, HEATMAP_INPUT_SIZE, HEATMAP_INPUT_SIZE)
        x_sw = x.clone()
        x_sw[:, 3] = x[:, 4]
        x_sw[:, 4] = x[:, 3]
        with torch.no_grad():
            y = model(x)
            y_sw = model(x_sw)
            md = copy.deepcopy(model).double().eval()
            eq_f64 = float((md(x.double()) - torch.flip(md(x_sw.double()), dims=[1])).abs().max().item())
        eq_f32 = float((y - torch.flip(y_sw, dims=[1])).abs().max().item())
        self.assertLess(eq_f64, 1e-12)
        self.assertLess(eq_f32, 1e-5)

        # 部署态批归一化折叠误差验证
        deploy = model.to_deploy_module().cpu().eval()
        with torch.no_grad():
            yd = deploy(x)
        self.assertLess(float((y - yd).abs().max().item()), 1e-5)

        # 导出到含中文路径的临时目录
        with tempfile.TemporaryDirectory() as tmp:
            cn_dir = Path(tmp) / "测试中文路径"
            p32 = cn_dir / "teammate_heatmap_5ch_48.onnx"
            p16 = cn_dir / "teammate_heatmap_5ch_48_fp16.onnx"
            meta_p = Path(f"{p32}.meta.json")
            custom_thr = {"t_birth": 0.51, "t_birth_2f": 0.39, "t_keep": 0.21, "ctr_birth_margin": 0.25}
            info = export_teammate_heatmap_onnx(
                model,
                p32,
                out_fp16_path=p16,
                meta_path=meta_p,
                meta_extra={"recommended_thresholds": custom_thr},
            )
            for forbidden in ("BatchNormalization", "Slice", "Concat"):
                self.assertNotIn(forbidden, info["op_types"])

            inf32 = TeammateHeatmapInferencer(model_dir=cn_dir, strict=True)
            self.assertTrue(inf32.available)
            self.assertEqual(inf32.thresholds, custom_thr)

            # 写入同名前缀元数据给半精度权重并验证损坏元数据安全回退
            Path(f"{p16}.meta.json").write_text("{broken json", encoding="utf-8")
            inf16 = TeammateHeatmapInferencer(model_path=p16, strict=True)
            self.assertTrue(inf16.available)
            self.assertEqual(inf16.thresholds, DEFAULT_HEATMAP_THRESHOLDS)

            # 构造半精度权重量化参考网络 以验证图执行与权重数值一致
            ref16 = copy.deepcopy(deploy).cpu().eval()
            with torch.no_grad():
                for mod in ref16.modules():
                    if isinstance(mod, nn.Conv2d):
                        mod.weight.copy_(mod.weight.half().float())
                        if mod.bias is not None:
                            mod.bias.copy_(mod.bias.half().float())

            for bs in (1, 8):
                xb = torch.rand(bs, 5, HEATMAP_INPUT_SIZE, HEATMAP_INPUT_SIZE)
                with torch.no_grad():
                    ref_f32 = model(xb).numpy()
                    ref_f16 = ref16(xb).numpy()
                inp = xb.numpy()[0] if bs == 1 else xb.numpy()
                out32 = inf32.infer_logits(inp)
                out16 = inf16.infer_logits(inp)
                if bs == 1:
                    self.assertEqual(out32.shape, (2, HEATMAP_OUTPUT_SIZE, HEATMAP_OUTPUT_SIZE))
                    self.assertLess(float(np.abs(out32 - ref_f32[0]).max()), 1e-4)
                    self.assertLess(float(np.abs(out16 - ref_f16[0]).max()), 1e-4)
                else:
                    self.assertEqual(out32.shape, (8, 2, HEATMAP_OUTPUT_SIZE, HEATMAP_OUTPUT_SIZE))
                    self.assertLess(float(np.abs(out32 - ref_f32).max()), 1e-4)
                    self.assertLess(float(np.abs(out16 - ref_f16).max()), 1e-4)

            # 端到端单帧接口返回结构验证
            mm = np.full((HEATMAP_INPUT_SIZE, HEATMAP_INPUT_SIZE, 3), 100, dtype=np.uint8)
            at = np.full((HEATMAP_INPUT_SIZE, HEATMAP_INPUT_SIZE, 3), 90, dtype=np.uint8)
            preds = inf32.predict_frame(mm, at, 180.0, 45.0, is_rot=False, min_prob=0.0)
            self.assertIsNotNone(preds)
            assert preds is not None
            self.assertEqual(set(preds.keys()), {0, 1})
            for slot in (0, 1):
                for item in preds[slot]:
                    self.assertEqual(set(item.keys()), {"slot", "dx", "dy", "r_px", "prob"})

            # 确认写入的元数据 JSON 可正常反序列化且含摘要信息
            saved_meta = json.loads(meta_p.read_text(encoding="utf-8"))
            self.assertIn("fp32_sha256", saved_meta)
            self.assertIn("fp16_sha256", saved_meta)
