from __future__ import annotations

import unittest

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


class PreprocessCropTests(unittest.TestCase):
    def test_bg_dist_preserves_equiluminant_red_on_gray(self) -> None:
        from model.preprocess_crop import crop_bgr_to_tensor

        # Gray panel (75, 75, 75) with equiluminant-like red text (30, 30, 210) in BGR.
        img = np.full((32, 64, 3), 75, dtype=np.uint8)
        img[8:24, 16:48] = (30, 30, 210)
        t_gray = crop_bgr_to_tensor(img, input_mode="1ch_gray")
        t_dist = crop_bgr_to_tensor(img, input_mode="1ch_bg_dist")
        self.assertEqual(t_gray.shape, (1, 32, 96))
        self.assertEqual(t_dist.shape, (1, 32, 96))
        # Background distance must strongly separate red text from gray panel.
        fg_dist = float(t_dist[0, 10:22, 20:44].mean())
        bg_dist = float(t_dist[0, 0:4, 0:60].mean())
        self.assertGreater(fg_dist - bg_dist, 0.7)

    def test_bg_dist_preserves_white_and_black_on_red_panel(self) -> None:
        from model.preprocess_crop import crop_bgr_to_tensor

        for text_bgr in ((255, 255, 255), (20, 20, 20)):
            img = np.full((32, 64, 3), (30, 30, 200), dtype=np.uint8)
            img[8:24, 16:48] = text_bgr
            t_dist = crop_bgr_to_tensor(img, input_mode="1ch_bg_dist")
            fg_dist = float(t_dist[0, 10:22, 20:44].mean())
            bg_dist = float(t_dist[0, 0:4, 0:60].mean())
            self.assertGreater(fg_dist - bg_dist, 0.7)

    def test_all_input_modes_shapes(self) -> None:
        from model.preprocess_crop import INPUT_MODES, crop_bgr_to_tensor, input_channels_for_mode

        rng = np.random.default_rng(7)
        img = rng.integers(0, 256, size=(34, 48, 3), dtype=np.uint8)
        for mode in INPUT_MODES:
            t = crop_bgr_to_tensor(img, height=32, width=96, input_mode=mode, augment_shift=True)
            self.assertEqual(t.shape, (input_channels_for_mode(mode), 32, 96))
            self.assertEqual(t.dtype, np.float32)


@unittest.skipIf(torch is None, "PyTorch is not installed in this interpreter")
class ModelTests(unittest.TestCase):
    def test_charset_roundtrip(self) -> None:
        from model.charset import CHARSET, NUM_CLASSES, decode_text, encode_text

        self.assertEqual(CHARSET, "0123456789+-?")
        self.assertEqual(NUM_CLASSES, 14)
        text = "-48+?10"
        self.assertEqual(decode_text(encode_text(text)), text)

    def test_crnn_and_conv_ctc_output_shapes(self) -> None:
        from model.charset import NUM_CLASSES
        from model.conv_ctc import ConvCTC
        from model.crnn import CRNN

        for in_ch in (1, 2):
            model = CRNN(num_classes=NUM_CLASSES, in_channels=in_ch).eval()
            self.assertEqual(model.in_channels, in_ch)
            with torch.no_grad():
                logits = model(torch.randn(2, in_ch, 32, 96))
            self.assertEqual(tuple(logits.shape), (24, 2, 14))

            fast_model = ConvCTC(num_classes=NUM_CLASSES, in_channels=in_ch).eval()
            self.assertLess(sum(p.numel() for p in fast_model.parameters()), 90_000)
            with torch.no_grad():
                fast_logits = fast_model(torch.randn(2, in_ch, 32, 96))
            self.assertEqual(tuple(fast_logits.shape), (24, 2, 14))

    def test_conv_ctc_handles_non_32_heights(self) -> None:
        from model.charset import NUM_CLASSES
        from model.conv_ctc import ConvCTC

        fast_model = ConvCTC(num_classes=NUM_CLASSES, in_channels=1).eval()
        with torch.no_grad():
            logits_48 = fast_model(torch.randn(2, 1, 48, 96))
        self.assertEqual(tuple(logits_48.shape), (24, 2, 14))
        with self.assertRaises(ValueError):
            fast_model(torch.randn(1, 1, 16, 96))


class SplitAndDetectorRegressionTests(unittest.TestCase):
    def test_split_dedup_preserves_transitive_match_keys(self) -> None:
        from data_pipeline.split import deduplicate_and_group_rows

        rows = [
            {"id": "001", "field": "kills", "text": "1"},
            {"id": "002", "field": "kills", "text": "1"},
            {"id": "003", "field": "kills", "text": "2"},
        ]
        source_rows = {
            "001": {"id": "001", "sha256": "aaa111", "match_key": ""},
            "002": {"id": "002", "sha256": "aaa111", "match_key": "match_alpha"},
            "003": {"id": "003", "sha256": "bbb222", "match_key": "match_alpha"},
        }
        deduped, groups, file_matches, skipped = deduplicate_and_group_rows(rows, source_rows)
        self.assertEqual(skipped, 1)
        self.assertEqual(len(deduped), 2)
        self.assertEqual(list(groups.keys()), ["match_alpha"])
        self.assertEqual({r["id"] for r in groups["match_alpha"]}, {"001", "003"})
        self.assertEqual(file_matches["aaa111"], {"match_alpha"})

    def test_fast_early_exit_does_not_break_below_min_score(self) -> None:
        from preprocess.detector import HudDetector
        from preprocess.layout import AnchorSpec, CanvasSpec, LayoutConfig, MatcherSpec

        # Build a tiny synthetic feature map where template 1 scores ~0.78 (< min_score=0.85)
        # and template 2 matches identically (score=1.0). With early_exit_threshold=0.70,
        # detector must NOT exit on template 1 and falsely reject the anchor.
        rng = np.random.default_rng(123)
        feat = rng.uniform(0.0, 255.0, size=(40, 40)).astype(np.float32)
        tpl2 = feat[10:22, 10:22].copy()
        tpl1 = (tpl2 + rng.normal(0.0, 52.0, size=tpl2.shape)).clip(0.0, 255.0).astype(np.float32)

        from pathlib import Path

        detector = object.__new__(HudDetector)
        detector.fast_early_exit = True
        detector.early_exit_threshold = 0.70
        detector.config = LayoutConfig(
            canvas=CanvasSpec(width=40, height=40, min_aspect_ratio=0.5, max_aspect_ratio=2.0),
            matcher=MatcherSpec(blur_ksize=3, sobel_ksize=3),
            anchors=(),
            fields=(),
            config_path=Path("test.json"),
        )

        anchor = AnchorSpec(
            name="player",
            templates=(Path("player_red.png"), Path("player_light.png")),
            search_box=(0, 0, 40, 40),
            min_score=0.85,
        )
        detector._templates = {"player": (tpl1, tpl2)}
        det = detector._match_anchor(anchor, feat, 40, 40)
        self.assertTrue(det.accepted)
        self.assertEqual(det.template, "player_light.png")
        self.assertGreater(det.score, 0.99)


class V2UnifiedTests(unittest.TestCase):
    def test_v2_charset_and_confidence_decode(self) -> None:
        from model.charset import CHARSET_V2, decode_text, encode_text, num_classes_for_charset, resolve_charset
        from model.infer_onnx import decode_logits_with_confidence

        cs = resolve_charset("v2")
        self.assertEqual(cs, CHARSET_V2)
        self.assertEqual(num_classes_for_charset(cs), 16)
        sample = "12/8/15:09+-?"
        self.assertEqual(decode_text(encode_text(sample, cs), cs), sample)

        # Build synthetic logits [T=6, B=1, C=16] spelling "3/5" with high confidence
        logits = np.full((6, 1, 16), -8.0, dtype=np.float32)
        seq = [cs.index("3") + 1, 0, cs.index("/") + 1, cs.index("/") + 1, 0, cs.index("5") + 1]
        for t, cls_idx in enumerate(seq):
            logits[t, 0, cls_idx] = 6.0
        decoded = decode_logits_with_confidence(logits, charset=cs)
        self.assertEqual(len(decoded), 1)
        text, conf = decoded[0]
        self.assertEqual(text, "3/5")
        self.assertGreater(conf, 0.99)

    def test_screen_cropper_all_aspects_non_empty(self) -> None:
        from preprocess.screen_cropper import crop_summary_numeric, crop_xp_numeric

        for shape, asp in (
            ((1080, 1920, 3), "16:9"),
            ((1440, 2560, 3), "16:10"),
            ((1440, 2560, 3), "4:3-stretch"),
            ((1440, 3440, 3), "21:9"),
        ):
            img = np.zeros(shape, dtype=np.uint8)
            s_crops = crop_summary_numeric(img, aspect=asp, bars=None)
            x_crops = crop_xp_numeric(img, aspect=asp, bars=None)
            self.assertEqual(len(s_crops), 17)
            self.assertEqual(len(x_crops), 12)
            for crop in (*s_crops.values(), *x_crops.values()):
                self.assertGreater(crop.shape[0], 10)
                self.assertGreater(crop.shape[1], 10)

    @unittest.skipIf(torch is None, "PyTorch is not installed in this interpreter")
    def test_conv_ctc_dynamic_width_onnx_parity(self) -> None:
        import tempfile
        from pathlib import Path
        import onnxruntime as ort
        from model.conv_ctc import ConvCTC

        model = ConvCTC(num_classes=16, in_channels=1).eval()
        with tempfile.TemporaryDirectory() as td:
            onnx_path = Path(td) / "v2_dyn.onnx"
            torch.onnx.export(
                model,
                torch.zeros(1, 1, 32, 128),
                str(onnx_path),
                input_names=["input"],
                output_names=["logits"],
                dynamic_axes={"input": {0: "batch", 3: "width"}, "logits": {0: "time", 1: "batch"}},
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            for w, expected_t in ((96, 24), (128, 32)):
                x = np.random.default_rng(w).standard_normal((2, 1, 32, w)).astype(np.float32)
                with torch.no_grad():
                    pt_out = model(torch.from_numpy(x)).numpy()
                ort_out = sess.run(None, {"input": x})[0]
                self.assertEqual(ort_out.shape, (expected_t, 2, 16))
                self.assertLess(float(np.max(np.abs(pt_out - ort_out))), 1e-4)

    @unittest.skipIf(torch is None, "PyTorch is not installed in this interpreter")
    def test_conv_ctc_v2_rep_fusion_and_cv2_dnn_parity(self) -> None:
        import tempfile
        from pathlib import Path
        import cv2
        import onnxruntime as ort
        from model.conv_ctc_v2 import ConvCTCv2, ConvCTCv2OnnxWrapper

        cv2.setNumThreads(1)
        for use_stem, in_ch in ((False, 1), (True, 3)):
            model = ConvCTCv2(
                num_classes=16, in_channels=in_ch, use_border_stem=use_stem, stem_channels=4
            ).eval()
            x_t = torch.rand(2, in_ch, 32, 128)
            with torch.no_grad():
                pre_l, pre_v = model.forward_4d(x_t)
            model.switch_to_deploy()
            with torch.no_grad():
                post_l, post_v = model.forward_4d(x_t)
            self.assertLess(float((pre_l - post_l).abs().max()), 1e-4)
            self.assertLess(float((pre_v - post_v).abs().max()), 1e-4)

            wrapper = ConvCTCv2OnnxWrapper(model).eval()
            with tempfile.TemporaryDirectory() as td:
                onnx_path = Path(td) / f"v2_4d_stem{int(use_stem)}.onnx"
                torch.onnx.export(
                    wrapper,
                    torch.zeros(1, in_ch, 32, 96),
                    str(onnx_path),
                    input_names=["input"],
                    output_names=["logits", "valid_logit"],
                    dynamic_axes={
                        "input": {0: "batch", 3: "width"},
                        "logits": {0: "batch", 3: "time"},
                        "valid_logit": {0: "batch"},
                    },
                    opset_version=17,
                    do_constant_folding=True,
                    dynamo=False,
                )
                sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
                for w, expected_t in ((96, 24), (128, 32)):
                    net = cv2.dnn.readNetFromONNX(str(onnx_path))
                    x = np.random.default_rng(w + in_ch).uniform(0.0, 1.0, (2, in_ch, 32, w)).astype(np.float32)
                    ort_l, ort_v = sess.run(None, {"input": x})
                    net.setInput(x)
                    cv_l, cv_v = net.forward(["logits", "valid_logit"])
                    self.assertEqual(cv_l.shape, (2, 16, 1, expected_t))
                    self.assertEqual(cv_v.shape, (2, 1, 1, 1))
                    self.assertLess(float(np.max(np.abs(ort_l - cv_l))), 1e-4)
                    self.assertLess(float(np.max(np.abs(ort_v - cv_v))), 1e-4)
                # Verify GlobalMaxPool width invariance: narrow content zero-padded to W=96 vs W=128
                if not use_stem:
                    narrow = np.zeros((1, in_ch, 32, 128), dtype=np.float32)
                    narrow[:, :, 4:28, 4:32] = np.random.default_rng(7).uniform(0.2, 1.0, (1, in_ch, 24, 28)).astype(np.float32)
                    _, v96 = sess.run(None, {"input": narrow[:, :, :, :96]})
                    _, v128 = sess.run(None, {"input": narrow})
                    self.assertLess(float(np.max(np.abs(v96 - v128))), 1e-4)

    def test_decode_batch_v2_field_masking_and_rejection(self) -> None:
        from model.charset import CHARSET_V2
        from model.decode_v2 import decode_batch_v2

        # Build 4D [B=2, C=16, 1, T=6] logits:
        # Sample 0: integer field 'summary_damage' where '-' slightly edges 'blank' at t=0,
        # followed by '674'. Field masking removes '-' -> clean '674'!
        # Sample 1: valid_logit = -5.0 (clipped transition crop) -> cleanly rejected=True!
        cs = CHARSET_V2
        logits = np.full((2, 16, 1, 6), -6.0, dtype=np.float32)
        logits[0, 0, 0, :] = 3.0
        logits[0, cs.index("-") + 1, 0, 0] = 3.3  # slight illegal '-' glitch
        logits[0, cs.index("6") + 1, 0, 1] = 6.0
        logits[0, cs.index("7") + 1, 0, 3] = 6.0
        logits[0, cs.index("4") + 1, 0, 5] = 6.0
        logits[1, cs.index("1") + 1, 0, 2] = 6.0
        valid_l = np.array([[[[4.0]]], [[[-5.0]]]], dtype=np.float32)
        decs = decode_batch_v2(
            logits,
            fields=["summary_damage", "summary_damage"],
            valid_logits=valid_l,
            charset=cs,
        )
        self.assertEqual(decs[0].text, "674")
        self.assertFalse(decs[0].rejected)
        self.assertTrue(decs[1].rejected)

    def test_v21_low_contrast_watermark_and_pca_noise_floor(self) -> None:
        from model.preprocess_crop import crop_bgr_to_tensor

        # 构造类似冠军纯金空栏加极暗水印的低对比度裁片 验证 bg_dist_zpad 与 pca_fast 不会将其拉伸成满亮字符
        gold = np.full((32, 96, 3), (18, 72, 92), dtype=np.uint8)
        gold[8:26, 42:48] = (22, 82, 102)
        t_bg = crop_bgr_to_tensor(gold, height=32, width=128, input_mode="1ch_bg_dist_zpad")
        t_pca = crop_bgr_to_tensor(gold, height=32, width=128, input_mode="1ch_pca_fast")
        self.assertLess(float(t_bg.max()), 0.35)
        self.assertLess(float(t_pca.max()), 0.35)

    @unittest.skipIf(torch is None, "PyTorch is not installed in this interpreter")
    def test_dataset_real_negative_manifest_row(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        import cv2
        from model.dataset import OCRCTCDataset, ctc_collate_fn

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_p = root / "neg.png"
            cv2.imencode(".png", np.full((32, 96, 3), 40, dtype=np.uint8))[1].tofile(img_p)
            man_p = root / "neg.jsonl"
            row = {
                "id": "neg_001",
                "field": "summary_placement",
                "text": "",
                "crop": str(img_p),
                "domain": "real_neg",
                "valid_label": 0.0,
                "ctc_mask": 1.0,
            }
            man_p.write_text(json.dumps(row) + "\n", encoding="utf-8")
            ds = OCRCTCDataset(man_p, root, input_height=32, input_width=128, input_mode="1ch_bg_dist_zpad", charset="v2", augment=True, neg_ratio=0.1)
            item = ds[0]
            self.assertEqual(item["text"], "")
            self.assertEqual(item["target_length"], 0)
            self.assertEqual(item["valid_label"], 0.0)
            self.assertEqual(item["ctc_mask"], 1.0)
            batch = ctc_collate_fn([item])
            self.assertEqual(int(batch["targets"].numel()), 0)
            self.assertEqual(float(batch["valid_labels"][0].item()), 0.0)

    def test_vectorized_decode_exact_algebraic_parity_and_width_bucketing(self) -> None:
        from model.charset import CHARSET_V2, BLANK_INDEX
        from model.decode_v2 import _build_mask, decode_batch_v2, field_kind_for_name
        from model.infer_onnx import select_width_bucket

        # 验证代数消元后的批量解码与逐帧完整对数归一化在随机高维张量上完全等价
        rng = np.random.default_rng(2026)
        logits = rng.normal(0.0, 2.5, size=(17, 16, 1, 32)).astype(np.float32)
        v_logits = rng.normal(1.5, 2.0, size=(17, 1, 1, 1)).astype(np.float32)
        fields = [
            "damage", "kills", "players", "rp_delta", "summary_kda", "summary_survival_time",
            "ring_clock", "compass_heading", "summary_placement", "assists", "participation",
            "xp_entry_fee", "xp_progress", "summary_damage", "summary_revives", "summary_respawns", None,
        ]
        fast_out = decode_batch_v2(logits, fields=fields, valid_logits=v_logits, charset=CHARSET_V2, temp_ctc=1.25)
        tbc = np.transpose(logits[:, :, 0, :], (2, 0, 1))
        for b, dec in enumerate(fast_out):
            raw = tbc[:, b, :] / 1.25
            rs = raw - raw.max(axis=1, keepdims=True)
            free_lp = rs - np.log(np.maximum(np.exp(rs).sum(axis=1, keepdims=True), 1e-12))
            free_best = float(free_lp.max(axis=1).sum())
            mask = _build_mask(field_kind_for_name(fields[b]), CHARSET_V2)
            ml = raw + mask[None, :]
            chosen = ml.argmax(axis=1)
            ref_delta = float(free_lp[np.arange(len(chosen)), chosen].sum()) - free_best
            self.assertAlmostEqual(dec.grammar_delta, round(ref_delta, 4), places=3)

        # 验证不同宽高比裁片正确映射到四十八 六十四 九十六与一二八宽度桶
        self.assertEqual(select_width_bucket([np.zeros((32, 34, 3), dtype=np.uint8)]), 48)
        self.assertEqual(select_width_bucket([np.zeros((32, 50, 3), dtype=np.uint8)]), 64)
        self.assertEqual(select_width_bucket([np.zeros((32, 74, 3), dtype=np.uint8)]), 96)
        self.assertEqual(select_width_bucket([np.zeros((32, 118, 3), dtype=np.uint8)]), 128)

    def test_stage2_horizontal_clipped_negative_and_shift_alignment(self) -> None:
        import random
        import cv2
        from model.augment import make_synthetic_negative_bgr
        from model.preprocess_crop import crop_bgr_to_tensor

        # 构造带清晰居中数字的深底裁片 验证横劈半截字负样本与固定偏移量对齐接口
        img = np.full((32, 96, 3), 36, dtype=np.uint8)
        cv2.putText(img, "289", (18, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (238, 238, 238), 2)
        rng_state = random.getstate()
        random.seed(123)
        outs = [make_synthetic_negative_bgr(img, "clipped") for _ in range(24)]
        random.setstate(rng_state)
        self.assertTrue(all(o.shape == img.shape and o.dtype == np.uint8 for o in outs))
        # 验证至少有样本将字墨推至最左或最右边缘实现真实横向截断
        edge_hits = sum(
            1
            for o in outs
            if float(np.abs(o[:, :3, :].astype(np.float32) - 36.0).max()) > 60.0
            or float(np.abs(o[:, -3:, :].astype(np.float32) - 36.0).max()) > 60.0
        )
        self.assertGreater(edge_hits, 0)

        t_a = crop_bgr_to_tensor(img, 32, 128, "1ch_bg_dist_zpad", shift_xy=(1.5, -0.75))
        t_b = crop_bgr_to_tensor(img, 32, 128, "1ch_bg_dist_zpad", shift_xy=(1.5, -0.75))
        self.assertEqual(float(np.max(np.abs(t_a - t_b))), 0.0)

    @unittest.skipIf(torch is None, "PyTorch is not installed in this interpreter")
    def test_stage2_slim_conv_ctc_v2_deploy_and_clean_view_dataset(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        import cv2
        from model.conv_ctc_v2 import ConvCTCv2
        from model.dataset import OCRCTCDataset, ctc_collate_fn

        # 验证瘦身通道配置折叠前后输出严格一致且参数量低于五万
        m = ConvCTCv2(num_classes=16, in_channels=1, channels=(16, 32, 64, 80), deploy=False).eval()
        x = torch.randn(2, 1, 32, 96)
        with torch.no_grad():
            l0, v0 = m.forward_4d(x)
            m.switch_to_deploy()
            l1, v1 = m.forward_4d(x)
        self.assertLess(max(float((l0 - l1).abs().max()), float((v0 - v1).abs().max())), 1e-4)
        self.assertLess(sum(p.numel() for p in m.parameters()), 50000)

        # 验证纯净视图与退化视图双返回打包流程正常
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_p = root / "pos.png"
            im = np.full((32, 96, 3), 36, dtype=np.uint8)
            cv2.putText(im, "12", (20, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (238, 238, 238), 2)
            cv2.imencode(".png", im)[1].tofile(img_p)
            man_p = root / "pos.jsonl"
            row = {"id": "p1", "field": "kills", "text": "12", "crop": str(img_p), "domain": "hud_top"}
            man_p.write_text(json.dumps(row) + "\n", encoding="utf-8")
            ds = OCRCTCDataset(
                man_p,
                root,
                input_height=32,
                input_width=128,
                input_mode="1ch_bg_dist_zpad",
                charset="v2",
                augment=True,
                color_augment=True,
                return_clean_view=True,
            )
            batch = ctc_collate_fn([ds[0]])
            self.assertIn("clean_images", batch)
            self.assertEqual(tuple(batch["clean_images"].shape), (1, 1, 32, 128))

    def test_rp_delta_requires_explicit_sign_while_xp_signed_allows_bare(self) -> None:
        from model.charset import CHARSET_V2, charset_maps
        from model.decode_v2 import decode_batch_v2

        c2i, _ = charset_maps(CHARSET_V2)

        def make_logits(text: str) -> np.ndarray:
            t_steps = max(8, len(text) * 2 + 2)
            arr = np.full((1, len(CHARSET_V2) + 1, 1, t_steps), -10.0, dtype=np.float32)
            arr[:, 0, :, :] = 6.0
            for idx, ch in enumerate(text):
                pos = 1 + idx * 2
                arr[:, 0, :, pos] = -10.0
                arr[:, c2i[ch], :, pos] = 8.0
            return arr

        v_ok = np.array([[6.0]], dtype=np.float32)
        # 局内排位分与结算主排位分非零值必须显式带正负号 无符号纯数字视为漏负号风险而拒识
        bare_rp = decode_batch_v2(make_logits("53"), fields=["rp_delta"], valid_logits=v_ok)[0]
        self.assertFalse(bare_rp.grammar_ok)
        self.assertTrue(bare_rp.rejected)
        bare_xp_shown = decode_batch_v2(make_logits("53"), fields=["xp_rp_shown"], valid_logits=v_ok)[0]
        self.assertFalse(bare_xp_shown.grammar_ok)
        self.assertTrue(bare_xp_shown.rejected)

        for good_txt in ("-53", "+53", "0"):
            ok_rp = decode_batch_v2(make_logits(good_txt), fields=["rp_delta"], valid_logits=v_ok)[0]
            self.assertTrue(ok_rp.grammar_ok, good_txt)
            self.assertFalse(ok_rp.rejected, good_txt)
            self.assertEqual(ok_rp.text, good_txt)

        # 结算分项字段如战斗分和奖励分在正值时本来不带加号 必须保持正常放行
        for xp_f in ("xp_combat_total", "xp_bonus_total", "xp_placement_total", "xp_entry_fee"):
            xp_pos = decode_batch_v2(make_logits("160"), fields=[xp_f], valid_logits=v_ok)[0]
            self.assertTrue(xp_pos.grammar_ok, xp_f)
            self.assertFalse(xp_pos.rejected, xp_f)
            self.assertEqual(xp_pos.text, "160")


if __name__ == "__main__":
    unittest.main()
