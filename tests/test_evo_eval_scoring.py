"""端到端评测评分与延迟可比性（tools/evo_eval/scoring.py：覆盖率校验、淡入红线守恒、跨跑次拦截）

Requires ONLY stdlib + numpy (zero cv2/PIL, zero external drive, zero personal paths).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from evo_eval.models import DEFAULT_SUMMARY_DATASET_VERSION, HUD_KEYS, SUMMARY_FIELD_KEYS
from evo_eval import scoring as sc

CLEAN_RUNTIME: dict[str, Any] = {
    "git_sha": "aaaa1111",
    "effective_crnn_mode": "live",
    "rapidocr_model_hashes": {"det.onnx": "abc123", "rec.onnx": "def456"},
    "python": "3.13.12",
    "cv2": "5.0.0",
    "onnxruntime": "1.31.0",
    "numpy": "2.5.4",
    "cv_threads": 1,
    "platform": "Windows-11",
    "processor": "AMD64",
}

CANONICAL_SUMMARY_CSV_COLS: list[str] = [
    "idx",
    "sample_id",
    "file",
    "screen_type",
    "true_aspect",
    "true_lang",
    "true_mode",
    "page_detected",
    "evo_lang",
    "evo_mode",
    "evo_champion",
    "field",
    "evo_val",
    "evo_status",
    "evo_raw",
    "evo_score",
    "v2_called",
    "v2_used",
    "fallback_called",
    "v2_text",
    "v2_conf",
    "v2_valid_prob",
    "v2_ms",
    "rapid_ms",
]


def _make_summary_gt(frame_ids: list[int], overrides: dict[tuple[int, str], dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    ov = overrides or {}
    frames: list[dict[str, Any]] = []
    for idx in frame_ids:
        fields: dict[str, Any] = {}
        for k in SUMMARY_FIELD_KEYS:
            if (idx, k) in ov:
                fields[k] = dict(ov[(idx, k)])
            elif k.endswith(".kda"):
                fields[k] = {"existence": "present", "condition": "normal", "value": [2, 1, 3], "text": "2/1/3", "box": [10, 10, 40, 20]}
            else:
                fields[k] = {"existence": "present", "condition": "normal", "value": 10, "text": "10", "box": [10, 10, 40, 20]}
        frames.append(
            {
                "idx": idx,
                "file": f"f_{idx:03d}.png",
                "route_gt": {
                    "screen_type": "summary_br",
                    "is_br_summary": True,
                    "true_aspect": "16:9",
                    "true_bars": False,
                    "true_lang": "zh-CN",
                    "true_mode": "regular",
                    "true_champion": False,
                },
                "fields": fields,
            }
        )
    return frames


def _make_summary_arm(
    gt_frames: list[dict[str, Any]],
    *,
    overrides: dict[tuple[int, str], tuple[str, Any]] | None = None,
    runtime: dict[str, Any] | None = None,
    skip_keys: set[tuple[int, str]] | None = None,
) -> dict[str, Any]:
    ov = overrides or {}
    skip = skip_keys or set()
    rows: list[dict[str, str]] = []
    for fr in gt_frames:
        idx = int(fr["idx"])
        for k in SUMMARY_FIELD_KEYS:
            if (idx, k) in skip:
                continue
            fv = fr["fields"][k]
            default_val = fv["value"]
            st, val = ov.get((idx, k), ("ok", default_val))
            val_str = "" if val is None else json.dumps(val)
            rows.append(
                {
                    "idx": str(idx),
                    "sample_id": f"#{idx:03d}",
                    "file": fr["file"],
                    "screen_type": "summary_br",
                    "true_aspect": "16:9",
                    "true_lang": "zh-CN",
                    "true_mode": "regular",
                    "page_detected": "summary",
                    "evo_lang": "zh-CN",
                    "evo_mode": "regular",
                    "evo_champion": "False",
                    "field": k,
                    "evo_val": val_str,
                    "evo_status": st,
                    "evo_raw": val_str,
                    "evo_score": "0.99",
                    "v2_called": "True",
                    "v2_used": "True",
                    "fallback_called": "False",
                    "v2_text": val_str,
                    "v2_conf": "0.99",
                    "v2_valid_prob": "0.99",
                    "v2_ms": "0.5",
                    "rapid_ms": "0.0",
                }
            )
    return {
        "runtime": dict(CLEAN_RUNTIME if runtime is None else runtime),
        "summary": {},
        "fields_rows": rows,
        "raw_dir": "",
    }


def _hud_field(state: str, value: int | None, box: list[int] | None = None) -> dict[str, Any]:
    return {"state": state, "value": value, "text": "" if value is None else str(value), "box": box}


def _pred_cell(value: int | None, *, roi: list[int] | None = None, v2: bool = False) -> dict[str, Any]:
    return {
        "value": value,
        "score": 0.98 if value is not None else None,
        "roi": roi,
        "v2_called": v2,
        "v2_accepted": v2 and value is not None,
        "v2_dec": {"text": str(value) if value is not None else "", "conf": 0.96, "valid_prob": 0.95} if v2 else {},
        "rapid_called": not v2,
        "rapid_raw": [str(value)] if (not v2 and value is not None) else [],
    }


def _make_lat_arm(
    *,
    p50_ms: float = 10.0,
    spread: float = 0.2,
    n_per_round: int = 96,
    rounds: int = 6,
    errors: int = 0,
    admitted_per_round: float | None = None,
    admitted_total: int | None = None,
    rapid_calls: float = 100.0,
) -> dict[str, Any]:
    d: dict[str, Any] = {
        "n_per_round": n_per_round,
        "n_total": n_per_round * rounds,
        "rounds": rounds,
        "errors": errors,
        "p50_ms": p50_ms,
        "p95_ms": p50_ms + 2.0,
        "mean_ms": p50_ms + 0.1,
        "round_p50_spread": spread,
        "rapid_calls_per_round": rapid_calls,
    }
    if admitted_per_round is not None:
        d["admitted_per_round"] = admitted_per_round
    if admitted_total is not None:
        d["admitted_total"] = admitted_total
    return d


class TestP01CoverageAndVerdict(unittest.TestCase):
    def test_empty_compare_is_invalid(self) -> None:
        analysis = sc.compare_two_versions(base_label="base", cand_label="cand")
        self.assertEqual(analysis["verdict"]["status"], "invalid")
        self.assertTrue(analysis["verdict"]["invalid_reasons"])

    def test_identical_300_frame_summary_is_parity_not_better(self) -> None:
        gt_300 = _make_summary_gt(list(range(1, 301)))
        arm = _make_summary_arm(gt_300)
        analysis = sc.compare_two_versions(
            base_label="v1",
            cand_label="v1_copy",
            base_summary=arm,
            cand_summary=arm,
            summary_gt_frames=gt_300,
        )
        self.assertTrue(analysis["meta"]["coverage_valid"])
        self.assertTrue(analysis["summary_v3"]["diff"]["coverage_valid"])
        self.assertEqual(analysis["summary_v3"]["diff"]["real_redline_delta"], 0)
        self.assertEqual(analysis["verdict"]["status"], "parity")
        self.assertEqual(analysis["verdict"]["improvements"], [])
        self.assertEqual(analysis["verdict"]["regressions"], [])

    def test_empty_0_frame_summary_is_invalid_not_better(self) -> None:
        gt_10 = _make_summary_gt(list(range(1, 11)))
        empty_arm = {"runtime": dict(CLEAN_RUNTIME), "summary": {}, "fields_rows": [], "raw_dir": ""}
        analysis = sc.compare_two_versions(
            base_summary=empty_arm,
            cand_summary=empty_arm,
            summary_gt_frames=gt_10,
        )
        self.assertFalse(analysis["meta"]["coverage_valid"])
        self.assertFalse(analysis["summary_v3"]["diff"]["coverage_valid"])
        self.assertIsNone(analysis["summary_v3"]["diff"]["real_redline_delta"])
        self.assertIsNone(analysis["summary_v3"]["diff"]["raw_redline_delta"])
        self.assertEqual(analysis["verdict"]["status"], "invalid")

    def test_mismatched_300_vs_20_summary_frames_is_invalid_not_fix(self) -> None:
        gt_300 = _make_summary_gt(list(range(1, 301)))
        # Base has 30 real redlines on frames 21..50; cand only ran frames 1..20 (missing 280 frames!)
        base_ov = {(idx, "self.damage"): ("ok", 999) for idx in range(21, 51)}
        base_arm = _make_summary_arm(gt_300, overrides=base_ov)
        cand_arm = _make_summary_arm(gt_300[:20])
        analysis = sc.compare_two_versions(
            base_summary=base_arm,
            cand_summary=cand_arm,
            summary_gt_frames=gt_300,
        )
        sdiff = analysis["summary_v3"]["diff"]
        self.assertFalse(sdiff["coverage_valid"])
        self.assertFalse(analysis["meta"]["coverage_valid"])
        self.assertIsNone(sdiff["real_redline_delta"])
        self.assertIsNone(sdiff["raw_redline_delta"])
        self.assertIsNone(sdiff["strict_ok_delta"])
        self.assertIsNone(sdiff["clear_normal_delta"])
        self.assertEqual(sdiff["missing_in_cand_count"], 280 * len(SUMMARY_FIELD_KEYS))
        self.assertEqual(sdiff["missing_in_base_count"], 0)
        self.assertEqual(analysis["verdict"]["status"], "invalid")

    def test_truncated_single_frame_fields_is_invalid(self) -> None:
        gt_2 = _make_summary_gt([1, 2])
        base_arm = _make_summary_arm(gt_2)
        cand_arm = _make_summary_arm(gt_2, skip_keys={(2, "self.damage")})
        analysis = sc.compare_two_versions(
            base_summary=base_arm,
            cand_summary=cand_arm,
            summary_gt_frames=gt_2,
        )
        self.assertFalse(analysis["summary_v3"]["diff"]["coverage_valid"])
        self.assertEqual(analysis["summary_v3"]["diff"]["missing_in_cand"], [[2, "self.damage"]])
        self.assertEqual(analysis["verdict"]["status"], "invalid")

    def test_nonsummary_missing_frame_not_disguised_as_fix(self) -> None:
        box = [100, 50, 60, 24]
        gt_main = [
            {
                "sid": sid,
                "file": f"{sid}.png",
                "lang": "zh-CN",
                "true_aspect": "16:9",
                "has_bars": "N",
                "fields": {k: _hud_field("present", 10, box) for k in HUD_KEYS},
            }
            for sid in ("S1", "S2")
        ]
        # Base got S2 wrong; cand omits S2 completely!
        meas_ok = {"admitted": True, "fields": {k: _pred_cell(10, roi=box) for k in HUD_KEYS}}
        meas_bad = {"admitted": True, "fields": {k: _pred_cell(99, roi=box) for k in HUD_KEYS}}
        base_ns = {
            "runtime": dict(CLEAN_RUNTIME),
            "main": {
                "S1": {"sid": "S1", "measurements": {"verified": meas_ok}},
                "S2": {"sid": "S2", "measurements": {"verified": meas_bad}},
            },
            "xp": {},
            "other": {},
        }
        cand_ns = {
            "runtime": dict(CLEAN_RUNTIME),
            "main": {
                "S1": {"sid": "S1", "measurements": {"verified": meas_ok}},
            },
            "xp": {},
            "other": {},
        }
        analysis = sc.compare_two_versions(
            base_nonsummary=base_ns,
            cand_nonsummary=cand_ns,
            gt_main=gt_main,
            bootstrap_draws=200,
        )
        self.assertFalse(analysis["meta"]["coverage_valid"])
        self.assertFalse(analysis["nonsummary"]["main"]["verified"]["diff"]["coverage_valid"])
        self.assertEqual(analysis["nonsummary"]["coverage"]["main"]["missing_in_cand"], ["S2"])
        self.assertEqual(analysis["verdict"]["status"], "invalid")

    def test_nonsummary_xp_and_other_missing_sids_are_invalid(self) -> None:
        gt_xp = [{"sid": "X1", "scene": "xp", "fields": {}}, {"sid": "X2", "scene": "xp", "fields": {}}]
        gt_oth = [{"sid": "O1", "scene": "spectate", "fields": {}}, {"sid": "O2", "scene": "spectate", "fields": {}}]
        xp_m = {"auto": {"detected_page": "xp", "xp": {}}}
        oth_m = {"auto": {"detected_page": None, "admitted": False, "spectating": True, "fields": {}}}
        base_ns = {
            "runtime": dict(CLEAN_RUNTIME),
            "main": {},
            "xp": {"X1": {"sid": "X1", "measurements": xp_m}, "X2": {"sid": "X2", "measurements": xp_m}},
            "other": {"O1": {"sid": "O1", "measurements": oth_m}, "O2": {"sid": "O2", "measurements": oth_m}},
        }
        cand_ns = {
            "runtime": dict(CLEAN_RUNTIME),
            "main": {},
            "xp": {"X1": {"sid": "X1", "measurements": xp_m}},
            "other": {"O1": {"sid": "O1", "measurements": oth_m}},
        }
        analysis = sc.compare_two_versions(
            base_nonsummary=base_ns,
            cand_nonsummary=cand_ns,
            gt_xp=gt_xp,
            gt_other=gt_oth,
        )
        self.assertFalse(analysis["meta"]["coverage_valid"])
        self.assertEqual(analysis["nonsummary"]["coverage"]["xp"]["missing_in_cand"], ["X2"])
        self.assertEqual(analysis["nonsummary"]["coverage"]["other"]["missing_in_cand"], ["O2"])
        self.assertEqual(analysis["verdict"]["status"], "invalid")


class TestLoadersAndDuplicateRejection(unittest.TestCase):
    def test_duplicate_sid_in_nonsummary_jsonl_raises_value_error(self) -> None:
        for fname in ("main.jsonl", "other.jsonl", "xp.jsonl"):
            with tempfile.TemporaryDirectory() as td:
                d = Path(td)
                rec = json.dumps({"sid": "DUP1", "measurements": {}})
                (d / fname).write_text(f"{rec}\n{rec}\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    sc.load_nonsummary_arm(d)

    def test_load_summary_arm_requires_fields_csv_and_rejects_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "summary.json").write_text(json.dumps({"n_frames": 1}), encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                sc.load_summary_arm(d)

            # Write duplicate (idx, field) in fields.csv
            with (d / "fields.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=CANONICAL_SUMMARY_CSV_COLS)
                w.writeheader()
                row = {c: "" for c in CANONICAL_SUMMARY_CSV_COLS}
                row.update({"idx": "4", "field": "team.placement", "evo_val": "5", "page_detected": "summary"})
                w.writerow(row)
                w.writerow(row)
            with self.assertRaises(ValueError):
                sc.load_summary_arm(d)

    def test_score_summary_v3_rejects_in_memory_duplicate_cell(self) -> None:
        gt = _make_summary_gt([4])
        arm = _make_summary_arm(gt)
        arm["fields_rows"].append(dict(arm["fields_rows"][0]))
        with self.assertRaises(ValueError):
            sc.score_summary_v3(arm, gt)


class TestP02FadeInExclusionsAndDatasetVersion(unittest.TestCase):
    def _gt_frame4_and_131(self) -> list[dict[str, Any]]:
        return _make_summary_gt(
            [4, 131],
            overrides={
                (4, "team.placement"): {"existence": "not_shown", "condition": "normal", "value": None, "text": None, "box": None},
                (4, "team.squad_kills"): {"existence": "not_shown", "condition": "normal", "value": None, "text": None, "box": None},
            },
        )

    def test_fadein_5_to_wrong_6_is_new_real_redline_and_reverse_is_fixed(self) -> None:
        gt = self._gt_frame4_and_131()
        arm_5 = _make_summary_arm(gt, overrides={(4, "team.placement"): ("ok", 5)})
        arm_6 = _make_summary_arm(gt, overrides={(4, "team.placement"): ("ok", 6)})

        # Forward: 5 (exempted fade-in) -> 6 (real wrong write!)
        fwd = sc.compare_two_versions(
            base_summary=arm_5,
            cand_summary=arm_6,
            summary_gt_frames=gt,
            summary_dataset_version=DEFAULT_SUMMARY_DATASET_VERSION,
        )
        d_fwd = fwd["summary_v3"]["diff"]
        self.assertTrue(d_fwd["coverage_valid"])
        self.assertEqual(d_fwd["raw_redline_delta"], 0)
        self.assertEqual(d_fwd["real_redline_delta"], 1)
        self.assertEqual(len(d_fwd["new_real_redlines"]), 1)
        self.assertEqual(len(d_fwd["fixed_real_redlines"]), 0)
        item = d_fwd["new_real_redlines"][0]
        self.assertEqual((item["idx"], item["field"], item["base_val"], item["cand_val"]), (4, "team.placement", 5, 6))
        self.assertTrue(item["base_is_fadein_exclusion"])
        self.assertFalse(item["cand_is_fadein_exclusion"])
        self.assertFalse(item["base_is_real_redline"])
        self.assertTrue(item["cand_is_real_redline"])
        self.assertEqual(fwd["verdict"]["status"], "worse")

        # Reverse: 6 (real wrong write) -> 5 (exempted fade-in!)
        rev = sc.compare_two_versions(
            base_summary=arm_6,
            cand_summary=arm_5,
            summary_gt_frames=gt,
            summary_dataset_version=DEFAULT_SUMMARY_DATASET_VERSION,
        )
        d_rev = rev["summary_v3"]["diff"]
        self.assertEqual(d_rev["raw_redline_delta"], 0)
        self.assertEqual(d_rev["real_redline_delta"], -1)
        self.assertEqual(len(d_rev["new_real_redlines"]), 0)
        self.assertEqual(len(d_rev["fixed_real_redlines"]), 1)
        self.assertEqual(rev["verdict"]["status"], "better")

    def test_custom_dataset_version_does_not_apply_v3_exclusions(self) -> None:
        gt = self._gt_frame4_and_131()
        arm = _make_summary_arm(
            gt,
            overrides={
                (4, "team.placement"): ("ok", 5),
                (131, "self.damage"): ("not_found", None),
            },
        )
        # Under default V3: #131 is excluded from excl131_frames, and (4, team.placement, 5) is fade-in excluded.
        v3 = sc.score_summary_v3(arm, gt, dataset_version=DEFAULT_SUMMARY_DATASET_VERSION)
        self.assertEqual(v3["frame_level"]["all_frames"], 2)
        self.assertEqual(v3["frame_level"]["excl131_frames"], 1)
        self.assertEqual(v3["raw_redline_count"], 1)
        self.assertEqual(v3["excluded_fadein_count"], 1)
        self.assertEqual(v3["real_redline_count"], 0)

        # Under custom/none: ZERO V3 exclusions apply!
        for custom_ver in ("custom", "none"):
            custom = sc.score_summary_v3(arm, gt, dataset_version=custom_ver)
            self.assertEqual(custom["frame_level"]["all_frames"], 2)
            self.assertEqual(custom["frame_level"]["excl131_frames"], 2)
            self.assertEqual(custom["raw_redline_count"], 1)
            self.assertEqual(custom["excluded_fadein_count"], 0)
            self.assertEqual(custom["real_redline_count"], 1)

    def test_real_redline_accounting_identity_under_mixed_transitions(self) -> None:
        gt = self._gt_frame4_and_131()
        base_arm = _make_summary_arm(
            gt,
            overrides={
                (4, "team.placement"): ("ok", 5),      # fade-in -> becomes 6 (new real +1)
                (4, "team.squad_kills"): ("ok", 88),   # real -> becomes 4 (fixed real -1)
                (4, "self.damage"): ("ok", 777),       # real -> becomes 10 (fixed real -1)
            },
        )
        cand_arm = _make_summary_arm(
            gt,
            overrides={
                (4, "team.placement"): ("ok", 6),      # real
                (4, "team.squad_kills"): ("ok", 4),    # fade-in
                (4, "self.revives"): ("ok", 99),       # new real (+1)
            },
        )
        sb = sc.score_summary_v3(base_arm, gt)
        sc_res = sc.score_summary_v3(cand_arm, gt)
        diff = sc.diff_summary_v3(sb, sc_res)
        self.assertEqual(len(diff["new_real_redlines"]), 2)
        self.assertEqual(len(diff["fixed_real_redlines"]), 2)
        self.assertEqual(diff["real_redline_delta"], 0)
        self.assertEqual(len(diff["new_real_redlines"]) - len(diff["fixed_real_redlines"]), diff["real_redline_delta"])


class TestP04LatencyComparabilityAndRuntimeParity(unittest.TestCase):
    def _wrap_lat(self, base_arm: dict[str, Any], cand_arm: dict[str, Any], *, arms_rt: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "schema_version": "2.0",
            "rounds": base_arm.get("rounds", 6),
            "cv_threads": 1,
            "arms": arms_rt if arms_rt is not None else {"base": dict(CLEAN_RUNTIME), "cand": dict(CLEAN_RUNTIME)},
            "suites": {"main_hud_fixed": {"base": base_arm, "cand": cand_arm}},
        }

    def test_cross_run_unequal_n_errors_rounds_admitted_never_better(self) -> None:
        # 1. Cross-run separate latency JSONs (even with huge apparent speedup 50ms -> 5ms)
        lat_base = self._wrap_lat(_make_lat_arm(p50_ms=50.0), _make_lat_arm(p50_ms=50.0))
        lat_cand = self._wrap_lat(_make_lat_arm(p50_ms=5.0), _make_lat_arm(p50_ms=5.0))
        a_cross = sc.compare_two_versions(latency_data=lat_base, cand_latency_data=lat_cand)
        s_cross = a_cross["latency"]["suites"]["main_hud_fixed"]
        self.assertFalse(a_cross["latency"]["same_run"])
        self.assertFalse(s_cross["comparable"])
        self.assertFalse(s_cross["interpretable"])
        self.assertIn("cross_run", s_cross["non_comparable_reasons"])
        self.assertEqual(a_cross["verdict"]["status"], "invalid")

        # 2. Unequal n_per_round (100 vs 1)
        a_n = sc.compare_two_versions(
            latency_data=self._wrap_lat(_make_lat_arm(p50_ms=50.0, n_per_round=100), _make_lat_arm(p50_ms=5.0, n_per_round=1))
        )
        s_n = a_n["latency"]["suites"]["main_hud_fixed"]
        self.assertFalse(s_n["comparable"])
        self.assertFalse(s_n["interpretable"])
        self.assertTrue(any("unequal_n_per_round" in r for r in s_n["non_comparable_reasons"]))
        self.assertEqual(a_n["verdict"]["status"], "invalid")

        # 3. Errors = 1 on cand
        a_err = sc.compare_two_versions(
            latency_data=self._wrap_lat(_make_lat_arm(p50_ms=50.0, errors=0), _make_lat_arm(p50_ms=5.0, errors=1))
        )
        s_err = a_err["latency"]["suites"]["main_hud_fixed"]
        self.assertFalse(s_err["errors_ok"])
        self.assertFalse(s_err["comparable"])
        self.assertFalse(s_err["interpretable"])
        self.assertEqual(a_err["verdict"]["status"], "invalid")

        # 4. Unequal rounds (6 vs 3)
        a_rnd = sc.compare_two_versions(
            latency_data=self._wrap_lat(_make_lat_arm(p50_ms=50.0, rounds=6), _make_lat_arm(p50_ms=5.0, rounds=3))
        )
        s_rnd = a_rnd["latency"]["suites"]["main_hud_fixed"]
        self.assertFalse(s_rnd["comparable"])
        self.assertFalse(s_rnd["interpretable"])
        self.assertEqual(a_rnd["verdict"]["status"], "invalid")

        # 5. Unequal admitted_per_round (50.0 vs 10.0)
        a_adm = sc.compare_two_versions(
            latency_data=self._wrap_lat(
                _make_lat_arm(p50_ms=50.0, admitted_per_round=50.0),
                _make_lat_arm(p50_ms=5.0, admitted_per_round=10.0),
            )
        )
        s_adm = a_adm["latency"]["suites"]["main_hud_fixed"]
        self.assertFalse(s_adm["comparable"])
        self.assertFalse(s_adm["interpretable"])
        self.assertTrue(any("unequal_admitted" in r for r in s_adm["non_comparable_reasons"]))
        self.assertEqual(a_adm["verdict"]["status"], "invalid")

    def test_valid_same_run_latency_speedup_slowdown_and_noise(self) -> None:
        a_fast = sc.compare_two_versions(
            latency_data=self._wrap_lat(
                _make_lat_arm(p50_ms=50.0, spread=1.0, admitted_per_round=96.0),
                _make_lat_arm(p50_ms=5.0, spread=0.5, admitted_per_round=96.0),
            )
        )
        self.assertTrue(a_fast["latency"]["suites"]["main_hud_fixed"]["comparable"])
        self.assertTrue(a_fast["latency"]["suites"]["main_hud_fixed"]["interpretable"])
        self.assertEqual(a_fast["verdict"]["status"], "better")

        a_slow = sc.compare_two_versions(
            latency_data=self._wrap_lat(
                _make_lat_arm(p50_ms=5.0, spread=0.5),
                _make_lat_arm(p50_ms=15.0, spread=0.5),
            )
        )
        self.assertEqual(a_slow["verdict"]["status"], "worse")

        a_noise = sc.compare_two_versions(
            latency_data=self._wrap_lat(
                _make_lat_arm(p50_ms=20.0, spread=2.5),
                _make_lat_arm(p50_ms=19.2, spread=1.0),
            )
        )
        self.assertTrue(a_noise["latency"]["suites"]["main_hud_fixed"]["comparable"])
        self.assertFalse(a_noise["latency"]["suites"]["main_hud_fixed"]["interpretable"])
        self.assertEqual(a_noise["verdict"]["status"], "parity")

    def test_runtime_parity_extracted_from_latency_arms(self) -> None:
        # Mismatched RapidOCR hashes inside latency_data["arms"]
        bad_hash_rt = {**CLEAN_RUNTIME, "rapidocr_model_hashes": {"det.onnx": "abc123", "rec.onnx": "DIFFERENT"}}
        a_hash = sc.compare_two_versions(
            latency_data=self._wrap_lat(
                _make_lat_arm(p50_ms=50.0),
                _make_lat_arm(p50_ms=5.0),
                arms_rt={"base": dict(CLEAN_RUNTIME), "cand": bad_hash_rt},
            )
        )
        self.assertFalse(a_hash["runtime_parity"]["ok"])
        self.assertEqual(a_hash["verdict"]["status"], "parity_warning")
        checks = {f["check"]: f["severity"] for f in a_hash["runtime_parity"]["findings"]}
        self.assertEqual(checks["rapidocr_model_hashes"], "critical")

        # cv_threads != 1 inside latency_data["arms"]
        bad_threads_rt = {**CLEAN_RUNTIME, "cv_threads": 8}
        a_thr = sc.compare_two_versions(
            latency_data=self._wrap_lat(
                _make_lat_arm(p50_ms=50.0),
                _make_lat_arm(p50_ms=5.0),
                arms_rt={"base": dict(CLEAN_RUNTIME), "cand": bad_threads_rt},
            )
        )
        self.assertFalse(a_thr["runtime_parity"]["ok"])
        self.assertEqual(a_thr["verdict"]["status"], "parity_warning")
        checks_t = {f["check"]: f["severity"] for f in a_thr["runtime_parity"]["findings"]}
        self.assertEqual(checks_t["cv_threads"], "critical")


class TestAllDiffTransitionsAndArtifacts(unittest.TestCase):
    def test_all_8_main_diff_types_xp_other_and_artifact_writing(self) -> None:
        box = [1000, 50, 80, 32]
        gt_main = [
            {
                "sid": "S001",
                "file": "m1.png",
                "event": "test",
                "lang": "zh-CN",
                "recorded_lang": "zh-CN",
                "true_aspect": "16:9",
                "has_bars": "N",
                "width": 1280,
                "height": 720,
                "popup": "knock",
                "fields": {
                    "squads_left": _hud_field("present", 15, box),
                    "kills": _hud_field("present", 3, box),
                    "assists": _hud_field("present", 2, box),
                    "participation": _hud_field("present", 1, box),
                    "damage": _hud_field("present", 500, box),
                    "rp_delta": _hud_field("present", 25, box),
                },
            },
            {
                "sid": "S002",
                "file": "m2.png",
                "event": "test",
                "lang": "zh-TW",
                "recorded_lang": "zh-TW",
                "true_aspect": "16:9",
                "has_bars": "N",
                "width": 1280,
                "height": 720,
                "popup": "none",
                "fields": {
                    "squads_left": _hud_field("present", 10, box),
                    "kills": _hud_field("present", 1, box),
                    "assists": _hud_field("absent", None, None),
                    "participation": _hud_field("absent", None, None),
                    "damage": _hud_field("present", 200, box),
                    "rp_delta": _hud_field("absent", None, None),
                },
            },
        ]

        def wrap_main(s1: dict[str, int | None], s2: dict[str, int | None], *, v2: bool) -> dict[str, Any]:
            def meas(vals: dict[str, int | None]) -> dict[str, Any]:
                return {
                    "admitted": True,
                    "own_legend": True,
                    "spectating": False,
                    "knocked": False,
                    "popup": "knock",
                    "lang": "zh-CN",
                    "fields": {k: _pred_cell(vals[k], roi=box, v2=v2) for k in HUD_KEYS},
                }

            return {
                "S001": {"sid": "S001", "measurements": {"verified": meas(s1), "auto": meas(s1)}},
                "S002": {"sid": "S002", "measurements": {"verified": meas(s2), "auto": meas(s2)}},
            }

        base_ns = {
            "runtime": dict(CLEAN_RUNTIME),
            "main": wrap_main(
                {"squads_left": 15, "kills": 3, "assists": None, "participation": 7, "damage": None, "rp_delta": 99},
                {"squads_left": 10, "kills": 2, "assists": None, "participation": 4, "damage": 200, "rp_delta": None},
                v2=False,
            ),
            "xp": {},
            "other": {},
        }
        cand_ns = {
            "runtime": dict(CLEAN_RUNTIME),
            "main": wrap_main(
                {"squads_left": 14, "kills": None, "assists": 9, "participation": 1, "damage": 500, "rp_delta": None},
                {"squads_left": 10, "kills": 2, "assists": 5, "participation": None, "damage": 200, "rp_delta": None},
                v2=True,
            ),
            "xp": {},
            "other": {},
        }

        gt_sum = _make_summary_gt(list(range(1, 21)))
        base_sum = _make_summary_arm(gt_sum)
        cand_sum = _make_summary_arm(gt_sum)

        # Cross-run latency alongside valid accuracy suites to test honest Markdown heading
        lat_base = {"rounds": 6, "cv_threads": 1, "suites": {"main_hud_fixed": {"base": _make_lat_arm(p50_ms=30.0)}}}
        lat_cand = {"rounds": 6, "cv_threads": 1, "suites": {"main_hud_fixed": {"cand": _make_lat_arm(p50_ms=10.0)}}}

        analysis = sc.compare_two_versions(
            base_label="v1",
            cand_label="v2",
            base_nonsummary=base_ns,
            cand_nonsummary=cand_ns,
            gt_main=gt_main,
            base_summary=base_sum,
            cand_summary=cand_sum,
            summary_gt_frames=gt_sum,
            latency_data=lat_base,
            cand_latency_data=lat_cand,
            bootstrap_draws=200,
        )

        vdiff = analysis["nonsummary"]["main"]["verified"]["diff"]
        self.assertTrue(vdiff["coverage_valid"])
        self.assertEqual(
            {r["diff_type"] for r in vdiff["regressions"]},
            {"NEW_BLANK_HALLUC", "NEW_WRONG_VAL", "NEW_MISS", "MISS_TO_WRONG"},
        )
        self.assertEqual(
            {w["diff_type"] for w in vdiff["wins"]},
            {"WRONG_TO_CORRECT", "MISS_TO_CORRECT", "WRONG_TO_MISS", "BLANK_FP_FIXED"},
        )
        self.assertEqual(vdiff["cand_wrong_count"], 4)

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            written = sc.write_diff_artifacts(analysis, out_dir)
            self.assertGreaterEqual(len(written), 11)

            rep_json = json.loads((out_dir / "diff_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep_json["meta"]["base_label"], "v1")
            self.assertTrue(rep_json["meta"]["coverage_valid"])

            md = (out_dir / "diff_report.md").read_text(encoding="utf-8")
            # Dynamic denominator (20 frames, NOT hardcoded 299!)
            self.assertIn("20/20", md)
            self.assertNotIn("/299", md)
            # Honest cross-run latency heading
            self.assertIn("跨跑次延迟参考", md)
            self.assertNotIn("同机交替延迟对比", md)

            with (out_dir / "main_verified_regressions.csv").open("r", encoding="utf-8") as fh:
                self.assertEqual(len(list(csv.DictReader(fh))), 4)


if __name__ == "__main__":
    unittest.main()
