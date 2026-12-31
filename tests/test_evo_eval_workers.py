"""Offline behavioral tests for Layer-1 loader, adapter, and worker scripts.

Zero external drive, zero Windows host, zero Layer-2 deps, and zero cv2/PIL required
(pure stdlib + numpy; byte-for-byte syncable into EVO-CRNN).
"""

from __future__ import annotations

import ast
import base64
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from typing import Any
import unittest
from unittest import mock
import warnings

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
_PKG_PARENT = (_ROOT / "tools") if (_ROOT / "tools" / "evo_eval").is_dir() else _ROOT
if str(_PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(_PKG_PARENT))

from evo_eval.win_worker import (
    adapter,
    constants,
    latency_worker,
    loader,
    run_latency,
    run_nonsummary,
    run_summary,
)


def _create_fake_evo_source(root: Path, *, extra_files: dict[str, str] | None = None) -> Path:
    """Create a minimal fake Evo `code/` directory for offline bootstrap tests."""
    code_dir = root / "code"
    code_dir.mkdir(parents=True, exist_ok=True)
    stubs: dict[str, str] = {
        "paths.py": "CONFIG_DIR = 'config'\n",
        "ocr.py": "MODEL_DIR = ''\nSMALL_CROP_PARAMS = {}\n",
        "layout.py": "def set_game_aspect(v): pass\ndef set_bars(v): pass\n",
        "game_aspect.py": "",
        "game_lang.py": "def languages(): return ['zh-CN', 'en']\n",
        "screens.py": "",
        "hud.py": "KP_ROW = ('kills', 'assists', 'participation')\n",
        "in_match.py": "class InMatchWatcher:\n    def __init__(self, hud, post, name_cfg, weapons=None): pass\n",
        "summary_page.py": "CONFIG_NAME = 'summary.json'\n",
        "teammates.py": "",
        "xp_page.py": "",
        "lobby.py": "",
        "eliminated.py": "",
        "match_start.py": "",
        "pack_vision.py": "",
        "legends.py": "",
        "weapons.py": "",
        "storage.py": "APP_VERSION = '0.9.9-test'\n",
    }
    if extra_files:
        stubs.update(extra_files)
    for fname, content in stubs.items():
        (code_dir / fname).write_text(content, encoding="utf-8")
    return root


class _IsolatedImports:
    """Context manager isolating `sys.modules`, `sys.path`, and `os.environ` during bootstrap tests."""

    def __init__(self, *, fake_cv2: bool = True):
        self._fake_cv2 = fake_cv2
        self._orig_env: dict[str, str] = {}
        self._orig_path: list[str] = []
        self._orig_modules: dict[str, Any] = {}

    def __enter__(self) -> _IsolatedImports:
        self._orig_env = os.environ.copy()
        self._orig_path = list(sys.path)
        self._orig_modules = dict(sys.modules)
        # Strip any pre-existing Evo code/ dir (e.g. added by tests/run_all.py -> fake_game)
        # so optional-module probes never fall through to the host repository's real code/.
        sys.path[:] = [p for p in sys.path if not (Path(p) / "hud.py").is_file()]
        # Evict any prior Evo stub modules so imports resolve cleanly from temp code_dir.
        for name in (
            *loader._CORE_MODULES,
            *loader._OPTIONAL_MODULES,
            "storage",
        ):
            sys.modules.pop(name, None)
        if self._fake_cv2:
            cv2_stub = ModuleType("cv2")
            cv2_stub.__version__ = "4.11.0-stub"  # type: ignore[attr-defined]
            cv2_stub._threads = 1  # type: ignore[attr-defined]
            cv2_stub.setNumThreads = lambda n: setattr(cv2_stub, "_threads", n)  # type: ignore[attr-defined]
            cv2_stub.getNumThreads = lambda: cv2_stub._threads  # type: ignore[attr-defined]
            sys.modules["cv2"] = cv2_stub
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        os.environ.clear()
        os.environ.update(self._orig_env)
        sys.path[:] = self._orig_path
        for name in list(sys.modules.keys()):
            if name not in self._orig_modules:
                sys.modules.pop(name, None)
        sys.modules.update(self._orig_modules)


class TestBootstrapLoader(unittest.TestCase):
    def test_refuses_explicit_crnn_mode_when_crnn_runtime_absent(self):
        with tempfile.TemporaryDirectory() as td, _IsolatedImports():
            root = _create_fake_evo_source(Path(td) / "evo")
            for mode in ("crnn_fusion", "crnn_only"):
                with self.assertRaises(RuntimeError) as ctx:
                    loader.bootstrap_evo_target(
                        label="no-rt",
                        load_mode="source_dir",
                        target_root=root,
                        rt_dir=Path(td) / f"rt_{mode}",
                        crnn_mode=mode,
                    )
                self.assertIn("crnn_runtime", str(ctx.exception))

    def test_refuses_explicit_crnn_mode_when_hot_inferencer_returns_none_or_replay_missing(self):
        with tempfile.TemporaryDirectory() as td, _IsolatedImports():
            root = _create_fake_evo_source(
                Path(td) / "evo",
                extra_files={"crnn_runtime.py": "def load_hot_inferencer(model_dir=None): return None\n"},
            )
            with self.assertRaises(RuntimeError) as ctx:
                loader.bootstrap_evo_target(
                    label="none-eng",
                    load_mode="source_dir",
                    target_root=root,
                    rt_dir=Path(td) / "rt1",
                    crnn_mode="crnn_fusion",
                )
            self.assertIn("returned None", str(ctx.exception))

            with self.assertRaises(RuntimeError) as ctx2:
                loader.bootstrap_evo_target(
                    label="no-replay",
                    load_mode="source_dir",
                    target_root=root,
                    rt_dir=Path(td) / "rt2",
                    crnn_mode="crnn_fusion",
                    require_replay_analysis=True,
                )
            self.assertIn("replay_analysis", str(ctx2.exception))

    def test_refuses_overriding_evo_data_dir_and_protects_isolation_env(self):
        with tempfile.TemporaryDirectory() as td, _IsolatedImports():
            root = _create_fake_evo_source(Path(td) / "evo")
            for bad_env in (
                {"EVO_DATA_DIR": "/some/real/db"},
                {"evo_data_dir": "/some/real/db"},
                {"FORCE:EVO_DATA_DIR": "/some/real/db"},
                {"OMP_NUM_THREADS": "8"},
            ):
                with self.assertRaises(ValueError):
                    loader.bootstrap_evo_target(
                        label="env-guard",
                        load_mode="source_dir",
                        target_root=root,
                        rt_dir=Path(td) / "rt",
                        crnn_mode="live",
                        extra_env=bad_env,
                    )

            # FORCE: on non-DB isolation var succeeds with warning.
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                handle = loader.bootstrap_evo_target(
                    label="force-ok",
                    load_mode="source_dir",
                    target_root=root,
                    rt_dir=Path(td) / "rt_ok",
                    crnn_mode="live",
                    extra_env={"FORCE:OMP_NUM_THREADS": "2"},
                )
            self.assertEqual(os.environ["OMP_NUM_THREADS"], "2")
            self.assertEqual(handle.runtime_info["schema_version"], constants.RAW_SCHEMA_VERSION)
            self.assertTrue(any("OMP_NUM_THREADS" in str(w.message) for w in caught))

    def test_reraises_internal_import_error_in_optional_module(self):
        with tempfile.TemporaryDirectory() as td, _IsolatedImports():
            root = _create_fake_evo_source(
                Path(td) / "evo",
                extra_files={"crnn_runtime.py": "import nonexistent_internal_dep_xyz\n"},
            )
            with self.assertRaises(ModuleNotFoundError) as ctx:
                loader.bootstrap_evo_target(
                    label="broken-opt",
                    load_mode="source_dir",
                    target_root=root,
                    rt_dir=Path(td) / "rt",
                    crnn_mode="live",
                )
            self.assertEqual(ctx.exception.name, "nonexistent_internal_dep_xyz")

    def test_verifies_model_path_lives_under_explicit_model_dir(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            model_dir = td_path / "models"
            outside_dir = td_path / "outside"
            model_dir.mkdir()
            outside_dir.mkdir()
            good_model = model_dir / "v23.onnx"
            bad_model = outside_dir / "sneaky.onnx"
            good_model.write_bytes(b"GOOD_WEIGHTS")
            bad_model.write_bytes(b"OUTSIDE_WEIGHTS")

            # Outside model_dir must raise RuntimeError
            with _IsolatedImports():
                root = _create_fake_evo_source(
                    td_path / "evo_bad",
                    extra_files={
                        "crnn_runtime.py": (
                            f"from pathlib import Path\n"
                            f"class _E:\n"
                            f"    model_path = Path({str(bad_model)!r})\n"
                            f"    def model_summary(self): return {{'filename': 'sneaky.onnx'}}\n"
                            f"def load_hot_inferencer(model_dir=None): return _E()\n"
                        )
                    },
                )
                with self.assertRaises(RuntimeError) as ctx:
                    loader.bootstrap_evo_target(
                        label="outside",
                        load_mode="source_dir",
                        target_root=root,
                        rt_dir=td_path / "rt_bad",
                        crnn_mode="crnn_fusion",
                        model_dir=model_dir,
                    )
                self.assertIn("outside model_dir", str(ctx.exception))

            # Inside model_dir succeeds and records SHA-256
            with _IsolatedImports():
                root = _create_fake_evo_source(
                    td_path / "evo_good",
                    extra_files={
                        "crnn_runtime.py": (
                            f"from pathlib import Path\n"
                            f"class _E:\n"
                            f"    model_path = Path({str(good_model)!r})\n"
                            f"    def model_summary(self): return {{'filename': 'v23.onnx'}}\n"
                            f"def load_hot_inferencer(model_dir=None): return _E()\n"
                        )
                    },
                )
                handle = loader.bootstrap_evo_target(
                    label="inside",
                    load_mode="source_dir",
                    target_root=root,
                    rt_dir=td_path / "rt_good",
                    crnn_mode="crnn_fusion",
                    model_dir=model_dir,
                )
                self.assertEqual(handle.runtime_info["crnn_model_path"], str(good_model.resolve()))
                self.assertEqual(handle.runtime_info["crnn_model_sha256"], loader.sha256_file(good_model))

    def test_detect_live_uses_crnn_runtime_without_source(self):
        # Dynamic module with no source file on disk (simulates PYZ bytecode module)
        mod_attr = ModuleType("hud_dyn_attr")
        mod_attr.crnn_runtime = object()  # type: ignore[attr-defined]
        self.assertTrue(loader._detect_live_uses_crnn_runtime(mod_attr))

        mod_lazy = ModuleType("hud_dyn_lazy")
        exec("class Hud:\n    def read_top(self):\n        import crnn_runtime\n        return crnn_runtime\n", mod_lazy.__dict__)
        self.assertTrue(loader._detect_live_uses_crnn_runtime(mod_lazy))

        mod_plain = ModuleType("hud_dyn_plain")
        exec("class Hud:\n    def read_top(self): return 1\n", mod_plain.__dict__)
        self.assertFalse(loader._detect_live_uses_crnn_runtime(mod_plain))

    def test_pyz_mode_raises_clear_error_when_pyz_loader_absent(self):
        with mock.patch.object(loader.importlib, "import_module") as m_imp:
            def _fail(name: str):
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)

            m_imp.side_effect = _fail
            with self.assertRaises(RuntimeError) as ctx:
                loader._import_pyz_loader()
            self.assertIn("pyz_loader", str(ctx.exception))

    def test_bootstrap_accepts_replay_crops_and_aligns_pyz_exe_dir(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # 1. Target providing ONLY replay_crops.extract_hud_field_crops passes require_replay_analysis=True
            with _IsolatedImports():
                root = _create_fake_evo_source(
                    td_path / "evo_rc",
                    extra_files={
                        "crnn_runtime.py": (
                            "class _E:\n"
                            "    def model_summary(self): return {}\n"
                            "def load_hot_inferencer(model_dir=None): return _E()\n"
                        ),
                        "replay_crops.py": "def extract_hud_field_crops(h, s): return {}\n",
                    },
                )
                handle = loader.bootstrap_evo_target(
                    label="rc-only",
                    load_mode="source_dir",
                    target_root=root,
                    rt_dir=td_path / "rt_rc",
                    crnn_mode="crnn_fusion",
                    require_replay_analysis=True,
                )
                self.assertIsNotNone(handle.modules["replay_crops"])
                self.assertIsNone(handle.modules["replay_analysis"])

            # 2. load_mode='pyz' aligns paths.EXE_DIR to resolved app_dir
            with _IsolatedImports():
                fake_src = _create_fake_evo_source(
                    td_path / "evo_pyz",
                    extra_files={"paths.py": "from pathlib import Path\nCONFIG_DIR = 'config'\nEXE_DIR = Path('/wrong/python/dir')\n"},
                )
                app_dir = (td_path / "packaged_app").resolve()
                app_dir.mkdir()
                fake_exe = app_dir / "Evo.exe"
                fake_exe.write_bytes(b"FAKE_EXE")

                def _fake_install(ad: Path, set_frozen: bool = True) -> Path:
                    _ = (ad, set_frozen)
                    sys.path.insert(0, str(fake_src / "code"))
                    return fake_exe

                fake_pyz_loader = SimpleNamespace(
                    resolve_packaged_app_dir=lambda p: app_dir,
                    _install_pyz_finder=_fake_install,
                )
                with mock.patch.object(loader, "_import_pyz_loader", return_value=fake_pyz_loader):
                    h_pyz = loader.bootstrap_evo_target(
                        label="pyz-exe-dir",
                        load_mode="pyz",
                        target_root=app_dir,
                        rt_dir=td_path / "rt_pyz",
                        crnn_mode="live",
                    )
                self.assertEqual(h_pyz.modules["paths"].EXE_DIR, app_dir)


class TestAdapterSummaryParityAndHelpers(unittest.TestCase):
    def _build_mock_summary_env(self, *, crnn_mode: str) -> tuple[Any, Any, dict[str, Any], dict[str, list[str]]]:
        """Build realistic mock `summary_page` and `teammates` modules that mirror Evo production."""
        call_log: dict[str, list[str]] = {
            "rapid_fields": [],
            "crnn_fields": [],
            "teammate_names": [],
            "teammate_ids": [],
            "summary_problems": [],
        }

        cfg = {
            "base_resolution": [1920, 1080],
            "anchor": "center",
            "upscale": 2,
            "replace": {},
            "fields": {
                "placement": {"label": "名次", "roi": [1428, 152, 160, 66], "expect": "integer", "range": [1, 20]},
                "squad_kills": {"label": "小队击杀", "roi": [1716, 152, 136, 66], "expect": "integer", "range": [0, 60]},
                "kda": {"label": "KDA", "roi": [748, 407, 136, 37], "expect": "kda", "range": [0, 60]},
                "damage": {"label": "伤害", "roi": [748, 479, 138, 37], "expect": "integer", "range": [0, 20000]},
                "survival_time": {"label": "生存时间", "roi": [748, 549, 136, 37], "expect": "duration", "range": None},
                "revives": {"label": "急救", "roi": [748, 619, 100, 35], "expect": "integer", "range": [0, 20]},
                "respawns": {"label": "重生", "roi": [748, 689, 100, 35], "expect": "integer", "range": [0, 20]},
            },
            "teammates": {
                "offsets": {"left": -500, "right": 500},
                "fields": ["kda", "damage", "survival_time", "revives", "respawns"],
            },
        }

        def _field_value(name: str, text: str, spec: dict[str, Any], _cfg: dict[str, Any], *, strict: bool = False):
            _ = strict
            if spec["expect"] == "kda":
                parts = text.split("/")
                return tuple(int(p) for p in parts) if len(parts) == 3 else None
            if spec["expect"] == "duration":
                return text if ":" in text else None
            return int(text) if text.isdigit() else None

        def _in_range(val: Any, bounds: Any) -> bool:
            if bounds is None:
                return True
            vals = val if isinstance(val, tuple) else (val,)
            return all(bounds[0] <= v <= bounds[1] for v in vals)

        sp = ModuleType("summary_page")
        tm = ModuleType("teammates")

        def _orig_read_field(engine, img, name, spec, c, save_crops=False, memo=None, roi_overrides=None, *, pixel_roi=None, strict=False):
            _ = (img, save_crops, memo, roi_overrides, pixel_roi)
            engine(np.zeros((8, 8, 3), dtype=np.uint8))
            dx = spec["roi"][0] - c["fields"][name]["roi"][0]
            slot = "self" if dx == 0 else ("left" if dx < 0 else "right")
            call_log["rapid_fields"].append(f"{slot}.{name}")
            if name == "kda":
                # Simulate low_score on left teammate at upscale=2 to exercise KDA retry
                if slot == "left" and c.get("upscale", 1) > 1:
                    return {"name": name, "label": spec["label"], "value": (2, 1, 2), "raw": "2/1/2", "score": 0.70, "ms": 1.0, "status": "low_score"}
                val = (3, 1, 2) if slot == "self" else (2, 1, 2)
                return {"name": name, "label": spec["label"], "value": val, "raw": "/".join(map(str, val)), "score": 0.99, "ms": 1.0, "status": "ok"}
            if name == "survival_time":
                return {"name": name, "label": spec["label"], "value": "12:34", "raw": "12:34", "score": 0.99, "ms": 1.0, "status": "ok"}
            val_map = {"placement": 2, "squad_kills": 2, "damage": 900, "revives": 1, "respawns": 0}
            v = val_map[name]
            return {"name": name, "label": spec["label"], "value": v, "raw": str(v), "score": 0.99, "ms": 1.0, "status": "ok"}

        def _read_summary(engine, img, c):
            # Calls sp.read_field dynamically (just like Evo summary_page.read_summary)
            res = {n: sp.read_field(engine, img, n, s, c, False) for n, s in c["fields"].items()}
            probs = []
            # Consistency check: self kills > squad_kills
            if res["kda"]["status"] == "ok" and res["squad_kills"]["status"] == "ok":
                if res["kda"]["value"][0] > res["squad_kills"]["value"]:
                    probs.append("kills_gt_squad")
            call_log["summary_problems"].extend(probs)
            return res, probs

        def _summary_to_match(results, problems, ended_at, mode=None, skip=()):
            _ = (ended_at, mode, skip)
            kda = results["kda"]["value"] or (None, None, None)
            return {
                "placement": results["placement"]["value"],
                "squad_kills": results["squad_kills"]["value"],
                "kills": kda[0],
                "assists": kda[1],
                "knockdowns": kda[2],
                "damage": results["damage"]["value"],
                "survival_time": 754 if results["survival_time"]["value"] else None,
                "revives": results["revives"]["value"],
                "respawns": results["respawns"]["value"],
                "needs_review": int(bool(problems)),
                "review_note": ";".join(problems) or None,
            }

        sp.field_value = _field_value  # type: ignore[attr-defined]
        sp.in_range = _in_range  # type: ignore[attr-defined]
        sp.read_field = _orig_read_field  # type: ignore[attr-defined]
        sp.read_summary = _read_summary  # type: ignore[attr-defined]
        sp.is_champion = lambda eng, img, c: (eng(img), False)[1]  # type: ignore[attr-defined]
        sp.detect_mode = lambda eng, img, c: None  # type: ignore[attr-defined]
        sp.skip_fields = lambda c, m: ()  # type: ignore[attr-defined]
        sp.summary_to_match = _summary_to_match  # type: ignore[attr-defined]

        # Mirror teammates.py: bound `tm.read_field` + reads teammate names & IDs + KDA retry!
        tm.read_field = _orig_read_field  # type: ignore[attr-defined]

        def _read_teammates(engine, img, c, mode=None):
            _ = mode
            mates = []
            for slot, dx in c["teammates"]["offsets"].items():
                vals = {}
                for fname in c["teammates"]["fields"]:
                    spec = {**c["fields"][fname], "roi": [c["fields"][fname]["roi"][0] + dx, *c["fields"][fname]["roi"][1:]]}
                    r = tm.read_field(engine, img, fname, spec, c, False)
                    if fname == "kda" and r["status"] == "low_score" and c["upscale"] > 1:
                        retry = tm.read_field(engine, img, fname, spec, {**c, "upscale": 1}, False, strict=True)
                        vals[fname] = retry["value"] if retry["status"] == "ok" and retry["value"] == r["value"] else None
                    else:
                        vals[fname] = r["value"] if r["status"] == "ok" else None
                # Teammate name + player_id OCR calls (must happen on BOTH arms!)
                engine(np.zeros((8, 8, 3), dtype=np.uint8))
                call_log["teammate_names"].append(slot)
                engine(np.zeros((8, 8, 3), dtype=np.uint8))
                call_log["teammate_ids"].append(slot)
                kda = vals["kda"] or (None, None, None)
                mates.append(
                    {
                        "slot": slot,
                        "name": f"mate_{slot}",
                        "player_id": f"10000{slot}",
                        "kills": kda[0],
                        "assists": kda[1],
                        "knockdowns": kda[2],
                        "damage": vals["damage"],
                        "survival_time": 754 if vals["survival_time"] else None,
                        "revives": vals["revives"],
                        "respawns": vals["respawns"],
                    }
                )
            return mates

        tm.read_teammates = _read_teammates  # type: ignore[attr-defined]

        def _fake_crnn_infer(crops, fields, width=128):
            _ = (crops, width)
            out = []
            for f in fields:
                call_log["crnn_fields"].append(f)
                # Reject `damage` on purpose to verify fusion fallback into RapidOCR!
                if f == "summary_damage":
                    out.append(SimpleNamespace(text="", confidence=0.2, valid_prob=0.1, rejected=True))
                elif f == "summary_kda":
                    out.append(SimpleNamespace(text="3/1/2", confidence=0.98, valid_prob=0.99, rejected=False))
                elif f == "summary_survival_time":
                    out.append(SimpleNamespace(text="12:34", confidence=0.98, valid_prob=0.99, rejected=False))
                elif f == "summary_placement":
                    out.append(SimpleNamespace(text="2", confidence=0.98, valid_prob=0.99, rejected=False))
                elif f == "summary_squad_kills":
                    out.append(SimpleNamespace(text="2", confidence=0.98, valid_prob=0.99, rejected=False))
                else:
                    out.append(SimpleNamespace(text="1", confidence=0.97, valid_prob=0.99, rejected=False))
            return out

        crnn_rt_eng = SimpleNamespace(infer_crops=_fake_crnn_infer) if crnn_mode != "live" else None
        layout_stub = SimpleNamespace(cut=lambda im, roi, base, anc: np.ones((16, 32, 3), dtype=np.uint8))

        handle = loader.EvoRuntimeHandle(
            label=crnn_mode,
            load_mode="source_dir",
            root=Path("/tmp"),
            rt_dir=Path("/tmp"),
            crnn_mode=crnn_mode,
            crnn_variant="",
            model_dir=None,
            modules={"summary_page": sp, "teammates": tm, "layout": layout_stub},
            capabilities={
                "live_wires_crnn_runtime": False,
                "crnn_rt_engine": crnn_rt_eng,
                "crnn_v2_engine": None,
            },
            runtime_info={"schema_version": constants.RAW_SCHEMA_VERSION},
        )
        lazy_eng = adapter.LazyOcrEngine(lambda img: SimpleNamespace(txts=[], scores=[]))
        return handle, lazy_eng, cfg, call_log

    def test_p0_3_summary_full_frame_runs_identical_production_chain_on_both_arms(self):
        """Directly verifies P0-3: BOTH `live` and `crnn_fusion` run sp.read_summary + tm.read_teammates."""
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)

        # Arm 1: live
        h_live, eng_live, cfg_live, log_live = self._build_mock_summary_env(crnn_mode="live")
        orig_sp_live = h_live.summary_page.read_field
        orig_tm_live = h_live.teammates.read_field
        with adapter.patch_summary_crnn(h_live, eng_live):
            # Zero-hook rule for live latency: read_field untouched!
            self.assertIs(h_live.summary_page.read_field, orig_sp_live)
            self.assertIs(h_live.teammates.read_field, orig_tm_live)
            _, probs_live, _, _, _, match_live, mates_live = adapter.run_summary_full_frame(
                h_live, eng_live, img, cfg_live
            )

        # Arm 2: crnn_fusion (latency mode, trace_log=None)
        h_fus, eng_fus, cfg_fus, log_fus = self._build_mock_summary_env(crnn_mode="crnn_fusion")
        orig_sp_fus = h_fus.summary_page.read_field
        orig_tm_fus = h_fus.teammates.read_field
        rt_stats = [0, 0]
        with adapter.patch_summary_crnn(h_fus, eng_fus, stats_box=rt_stats):
            # Both sp.read_field AND tm.read_field are patched!
            self.assertIsNot(h_fus.summary_page.read_field, orig_sp_fus)
            self.assertIs(h_fus.summary_page.read_field, h_fus.teammates.read_field)
            _, probs_fus, _, _, _, match_fus, mates_fus = adapter.run_summary_full_frame(
                h_fus, eng_fus, img, cfg_fus
            )
        # Clean restoration in finally
        self.assertIs(h_fus.summary_page.read_field, orig_sp_fus)
        self.assertIs(h_fus.teammates.read_field, orig_tm_fus)

        # BOTH arms executed teammate name & ID reading!
        self.assertEqual(log_live["teammate_names"], ["left", "right"])
        self.assertEqual(log_fus["teammate_names"], ["left", "right"])
        self.assertEqual(log_live["teammate_ids"], ["left", "right"])
        self.assertEqual(log_fus["teammate_ids"], ["left", "right"])

        # BOTH arms propagated summary_problems (self kills=3 > squad_kills=2 -> needs_review=1)
        self.assertEqual(probs_live, ["kills_gt_squad"])
        self.assertEqual(probs_fus, ["kills_gt_squad"])
        self.assertEqual(match_live["needs_review"], 1)
        self.assertEqual(match_fus["needs_review"], 1)
        self.assertEqual(len(mates_live), 2)
        self.assertEqual(len(mates_fus), 2)

        # CRNN handled 14/17 stat fields and fell back to RapidOCR on the 3 rejected `damage` cells
        self.assertEqual(len(log_fus["crnn_fields"]), 17)
        self.assertEqual(rt_stats, [14, 3])
        self.assertEqual(log_fus["rapid_fields"], ["self.damage", "left.damage", "right.damage"])
        # Fusion RapidOCR calls = 3 damage fallbacks + 1 is_champion + 2 names + 2 IDs = 8 (vs 23 on live!)
        self.assertEqual(eng_fus.calls, 8)
        self.assertGreater(eng_live.calls, eng_fus.calls)

    def test_summary_stat17_and_traced_patch_restore(self):
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        h_fus, eng_fus, cfg_fus, _ = self._build_mock_summary_env(crnn_mode="crnn_fusion")
        specs = adapter.summary_stat17_specs(cfg_fus)
        self.assertEqual(len(specs), 17)
        trace_log: list[dict[str, Any]] = []
        with adapter.patch_summary_crnn(h_fus, eng_fus, trace_log=trace_log):
            outs = adapter.run_summary_stat17_frame(h_fus, eng_fus, img, cfg_fus, specs)
        self.assertEqual(len(outs), 17)
        self.assertEqual(len(trace_log), 17)
        self.assertEqual(sum(1 for r in trace_log if r["v2_used"]), 14)
        self.assertEqual(sum(1 for r in trace_log if r["fallback_called"]), 3)

    def test_resolve_xp_rois_prefers_target_xp_page(self):
        custom_xp = {"xp_rp_shown": ((1, 2, 3, 4), "top")}
        custom_v2 = {"xp_rp_shown": ((9, 9, 9, 9), "top")}
        h1 = SimpleNamespace(modules={"xp_page": SimpleNamespace(XP_V2_ROIS=custom_xp), "crnn_v2": SimpleNamespace(XP_V2_ROIS=custom_v2)})
        self.assertIs(adapter.resolve_xp_rois(h1), custom_xp)

        h2 = SimpleNamespace(modules={"xp_page": SimpleNamespace(), "crnn_v2": SimpleNamespace(XP_V2_ROIS=custom_v2)})
        self.assertIs(adapter.resolve_xp_rois(h2), custom_v2)

        h3 = SimpleNamespace(modules={"xp_page": SimpleNamespace(), "crnn_v2": None})
        self.assertIs(adapter.resolve_xp_rois(h3), constants.XP_V2_ROIS)

    def test_lazy_ocr_engine_preserves_isinstance_without_double_counting(self):
        class FakeEvoLazyEngine:
            def __init__(self, params=None):
                self.params = params
                self.calls = 0

            def __call__(self, img, **kwargs):
                _ = (img, kwargs)
                self.calls += 1
                return "ok"

        handle = SimpleNamespace(
            ocr=SimpleNamespace(LazyEngine=FakeEvoLazyEngine, SMALL_CROP_PARAMS={"a": 1}),
            np=np,
        )
        eng = adapter.LazyOcrEngine.from_handle(handle, warmup=True)
        self.assertIsInstance(eng, FakeEvoLazyEngine)
        self.assertIsInstance(eng, adapter.LazyOcrEngine)
        self.assertEqual(eng.calls, 0)
        self.assertEqual(eng(np.zeros((4, 4, 3), dtype=np.uint8)), "ok")
        self.assertEqual(eng.calls, 1)

    def test_run_summary_has_exact_24_columns_and_no_duplicate_scoring(self):
        self.assertEqual(len(run_summary.FIELDS_CSV_COLUMNS), 24)
        self.assertNotIn("gt_val", run_summary.FIELDS_CSV_COLUMNS)
        self.assertNotIn("outcome", run_summary.FIELDS_CSV_COLUMNS)
        self.assertFalse(hasattr(run_summary, "classify_summary_cell"))
        self.assertFalse(hasattr(run_summary, "is_fadein_exclusion"))

    def test_parse_json_or_b64_and_nonsummary_helpers(self):
        payload = {"FOO": "bar", "n": 3}
        b64 = "b64:" + base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
        self.assertEqual(adapter.parse_json_or_b64(b64), payload)
        self.assertEqual(adapter.parse_json_or_b64(""), {})
        self.assertEqual(run_nonsummary.scope_for({"scene": "in_match"}), "hud")
        self.assertEqual(run_nonsummary.scope_for({"scene": "account"}), "xp")
        row = {"true_aspect": "16:9", "aspect_basis": "pixels", "has_bars": "N", "lang": "zh-CN", "aspect": "16:9"}
        self.assertEqual([v[0] for v in run_nonsummary.variants_for(row, "main")], ["auto", "verified", "recorded"])

    def test_hud_and_xp_crnn_runtime_fast_and_trace_paths(self):
        # HUD CRNN runtime test: accepts `damage`, falls back on `kills`
        crop_stub = np.ones((16, 32, 3), dtype=np.uint8)

        def _infer_hud(crops, fields, width=128):
            _ = (crops, width)
            out = []
            for f in fields:
                if f == "damage":
                    out.append(SimpleNamespace(text="777", confidence=0.98, valid_prob=0.99, grammar_ok=True, grammar_delta=0.0, rejected=False))
                else:
                    out.append(SimpleNamespace(text="", confidence=0.1, valid_prob=0.1, grammar_ok=False, grammar_delta=0.0, rejected=True))
            return out

        hud_cfg = {
            "top_right": {
                "upscale": 2,
                "pad": 2,
                "fields": {
                    "squads_left": {"roi": [0, 0, 10, 10], "pattern": r"\d+", "range": [1, 20]},
                    "rp_delta": {"roi": [0, 0, 10, 10], "pattern": r"[+-]?\d+", "range": [-200, 1000]},
                },
                "kp_row": {"area": [0, 0, 40, 10], "digits": [0, 10], "digit_width": 10, "gap_before_next": 1, "range": [0, 60]},
                "damage": {"cell": [0, 0, 40, 10], "template_box": [0, 0, 5, 5], "min_similarity": 0.5, "range": [0, 20000]},
            }
        }
        lazy_eng = adapter.LazyOcrEngine(lambda img: SimpleNamespace(txts=[], scores=[]))
        hud_inst = SimpleNamespace(
            cfg=hud_cfg,
            _kp_icons=lambda snip, kc: {"kills": (0, 5)},
            _kp_number=lambda snip, top, icons, k: (4, 0.95) if k == "kills" else (None, None),
            _damage=lambda snip, top: (None, None, None),
            _texts=lambda piece: (lazy_eng(piece), [])[1],
            _number_from_texts=lambda texts, pat, rng, top: (None, None),
        )
        snip = SimpleNamespace(
            x0=100, y0=20, img=np.zeros((60, 200, 3), dtype=np.uint8), custom=False,
            region=lambda roi: SimpleNamespace(
                crop=lambda r, u, pad=0: crop_stub,
                gray=lambda r: np.zeros((10, 10), dtype=np.uint8),
                map=SimpleNamespace(box=lambda b: (0, 0, 10, 10)),
            ),
        )
        hud_handle = SimpleNamespace(
            crnn_mode="crnn_fusion",
            hud=SimpleNamespace(KP_ROW=("kills", "assists", "participation"), MIN_DIGIT_WIDTH=6),
            modules={"replay_analysis": SimpleNamespace(extract_hud_field_crops=lambda h, s: {"damage": crop_stub, "kills": crop_stub})},
            capabilities={"crnn_rt_engine": SimpleNamespace(infer_crops=_infer_hud)},
        )

        vals_fast, stats_fast = adapter.run_hud_crnn_runtime(hud_handle, hud_inst, snip, lazy_eng, fusion=True, collect_trace=False)
        self.assertEqual(vals_fast["damage"], 777)
        self.assertEqual(vals_fast["kills"], 4)
        self.assertEqual(stats_fast, (1, 5))

        trace_out, stats_tr = adapter.run_hud_crnn_runtime(hud_handle, hud_inst, snip, lazy_eng, fusion=True, collect_trace=True)
        self.assertEqual(trace_out["fields"]["damage"]["value"], 777)
        self.assertTrue(trace_out["fields"]["damage"]["v2_accepted"])
        self.assertEqual(trace_out["fields"]["kills"]["value"], 4)
        self.assertTrue(trace_out["fields"]["kills"]["fallback_entered"])
        self.assertEqual(stats_tr, (1, 5))

        # XP CRNN runtime test: respects target `xp_page.XP_V2_ROIS`
        seen_rois: list[tuple[int, int, int, int]] = []
        custom_xp_rois = {
            "xp_rp_shown": ((11, 22, 33, 44), "top"),
            "xp_combat_total": ((1, 2, 3, 4), "bottom"),
            "xp_bonus_total": ((2, 2, 3, 4), "bottom"),
            "xp_placement_total": ((3, 2, 3, 4), "bottom"),
        }
        xp_vals = {"xp_rp_shown": "50", "xp_combat_total": "20", "xp_bonus_total": "10", "xp_placement_total": "20"}

        def _cut(img, roi, base, anc):
            _ = (img, base, anc)
            seen_rois.append(roi)
            return crop_stub

        xp_handle = SimpleNamespace(
            crnn_mode="crnn_fusion",
            layout=SimpleNamespace(cut=_cut),
            xp_page=SimpleNamespace(
                XP_V2_ROIS=custom_xp_rois,
                read_rp=lambda eng, img, c: (None, {}),
                read_xp=lambda eng, img, c, known=None: ({"rp_shown": 50, "rp_delta": 50, "raw": dict(known or {})}, []),
            ),
            modules={},
            capabilities={
                "crnn_rt_engine": SimpleNamespace(
                    infer_crops=lambda crops, fields, width=128: [
                        SimpleNamespace(text=xp_vals[f], confidence=0.99, valid_prob=0.99, grammar_ok=True, grammar_delta=0.0, rejected=False)
                        for f in fields
                    ]
                )
            },
        )
        xp_handle.modules["xp_page"] = xp_handle.xp_page
        xp_cfg = {"base_resolution": [1920, 1080], "patterns": {"points": r"([+-]?\d+)", "placement_points": r"#(\d+)"}}
        tr_xp, st_xp = adapter.run_xp_crnn_runtime(xp_handle, crop_stub, xp_cfg, lazy_eng, prod_chain=True, fusion=True, collect_trace=True)
        self.assertIn((11, 22, 33, 44), seen_rois)
        self.assertEqual(tr_xp["xp"]["rp_verified"], 50)
        self.assertEqual(st_xp[0], 4)

    def test_crnn_only_summary_rejection_returns_not_found_and_compatible_with_status_text(self):
        status_text = {"ok": "ok", "low_score": "low", "not_found": "nf", "parse_fail": "pf", "out_of_range": "oor"}
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        h_only, eng_only, cfg_only, _ = self._build_mock_summary_env(crnn_mode="crnn_only")

        # Rejected CRNN decision on `damage` -> status="not_found", score=0.2 (NEVER "empty"!)
        trace_log: list[dict[str, Any]] = []
        with adapter.patch_summary_crnn(h_only, eng_only, trace_log=trace_log):
            out_rej = h_only.summary_page.read_field(eng_only, img, "damage", cfg_only["fields"]["damage"], cfg_only, False)
        self.assertEqual(out_rej["status"], "not_found")
        self.assertIn(out_rej["status"], status_text)
        self.assertAlmostEqual(out_rej["score"], 0.2)

        # Empty crop (`dec is None`) -> status="not_found", score=None
        h_only.modules["layout"] = SimpleNamespace(cut=lambda im, roi, base, anc: np.zeros((0, 0, 3), dtype=np.uint8))
        with adapter.patch_summary_crnn(h_only, eng_only):
            out_none = h_only.summary_page.read_field(eng_only, img, "damage", cfg_only["fields"]["damage"], cfg_only, False)
        self.assertEqual(out_none["status"], "not_found")
        self.assertIsNone(out_none["score"])
        self.assertEqual(status_text[out_none["status"]], "nf")

    def test_wrapped_read_field_forwards_extra_args_and_kwargs(self):
        seen: dict[str, Any] = {}
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        h_live, eng_live, cfg_live, _ = self._build_mock_summary_env(crnn_mode="live")

        def _extended_read_field(engine, im, name, spec, c, save_crops=False, memo=None, roi_overrides=None, extra_pos=None, *, pixel_roi=None, strict=False, future_flag=False):
            _ = (engine, im, name, spec, c, save_crops, memo, roi_overrides, pixel_roi, strict)
            seen["extra_pos"] = extra_pos
            seen["future_flag"] = future_flag
            return {"name": name, "label": spec["label"], "value": 99, "raw": "99", "score": 0.99, "ms": 0.1, "status": "ok"}

        h_live.summary_page.read_field = _extended_read_field
        trace_log: list[dict[str, Any]] = []
        with adapter.patch_summary_crnn(h_live, eng_live, trace_log=trace_log):
            out = h_live.summary_page.read_field(
                eng_live, img, "damage", cfg_live["fields"]["damage"], cfg_live, False, None, None, "POS_ARG", future_flag=True
            )
        self.assertEqual(out["value"], 99)
        self.assertEqual(seen, {"extra_pos": "POS_ARG", "future_flag": True})

    def test_hud_prefers_replay_crops_and_participation_only_kp_row_fallback(self):
        crop_stub = np.ones((16, 32, 3), dtype=np.uint8)
        called_modules: list[str] = []
        kp_fallback_keys: list[str] = []

        hud_cfg = {
            "top_right": {
                "upscale": 2,
                "pad": 2,
                "fields": {
                    "squads_left": {"roi": [0, 0, 10, 10], "pattern": r"\d+", "range": [1, 20]},
                    "rp_delta": {"roi": [0, 0, 10, 10], "pattern": r"[+-]?\d+", "range": [-200, 1000]},
                },
                "kp_row": {"area": [0, 0, 40, 10], "digits": [0, 10], "digit_width": 10, "gap_before_next": 1, "range": [0, 60]},
                "damage": {"cell": [0, 0, 40, 10], "template_box": [0, 0, 5, 5], "min_similarity": 0.5, "range": [0, 20000]},
            }
        }
        lazy_eng = adapter.LazyOcrEngine(lambda img: SimpleNamespace(txts=[], scores=[]))

        def _kp_number(snip, top, icons, k):
            _ = (snip, top, icons)
            kp_fallback_keys.append(k)
            return (3, 0.96) if k == "participation" else (None, None)

        hud_inst = SimpleNamespace(
            cfg=hud_cfg,
            _kp_icons=lambda snip, kc: {"participation": (10, 15)},
            _kp_number=_kp_number,
            _damage=lambda snip, top: (None, None, None),
            _texts=lambda piece: [],
            _number_from_texts=lambda texts, pat, rng, top: (None, None),
        )
        snip = SimpleNamespace(
            x0=100, y0=20, img=np.zeros((60, 200, 3), dtype=np.uint8), custom=False,
            region=lambda roi: SimpleNamespace(
                crop=lambda r, u, pad=0: crop_stub,
                gray=lambda r: np.zeros((10, 10), dtype=np.uint8),
                map=SimpleNamespace(box=lambda b: (0, 0, 10, 10)),
            ),
        )
        hud_handle = SimpleNamespace(
            crnn_mode="crnn_fusion",
            hud=SimpleNamespace(KP_ROW=("kills", "assists", "participation"), MIN_DIGIT_WIDTH=6),
            modules={
                "replay_crops": SimpleNamespace(extract_hud_field_crops=lambda h, s: (called_modules.append("replay_crops"), {"participation": crop_stub})[1]),
                "replay_analysis": SimpleNamespace(extract_hud_field_crops=lambda h, s: (called_modules.append("replay_analysis"), {"participation": crop_stub})[1]),
            },
            capabilities={
                "crnn_rt_engine": SimpleNamespace(
                    infer_crops=lambda crops, fields, width=128: [
                        SimpleNamespace(text="", confidence=0.1, valid_prob=0.1, grammar_ok=False, grammar_delta=0.0, rejected=True)
                        for _ in fields
                    ]
                )
            },
        )

        # Fast path: replay_crops preferred AND participation-only kp_row enters fallback!
        vals, _ = adapter.run_hud_crnn_runtime(hud_handle, hud_inst, snip, lazy_eng, fusion=True, collect_trace=False)
        self.assertEqual(called_modules, ["replay_crops"])
        self.assertEqual(vals["participation"], 3)
        self.assertIn("participation", kp_fallback_keys)

        # Trace path: participation-only kp_row populates field_rois["participation"]
        tr, _ = adapter.run_hud_crnn_runtime(hud_handle, hud_inst, snip, lazy_eng, fusion=True, collect_trace=True)
        self.assertEqual(tr["fields"]["participation"]["value"], 3)
        self.assertIsNotNone(tr["field_rois"]["participation"])

        # Live observed path in run_nonsummary also treats participation-only as row_shown
        hud_live_inst = SimpleNamespace(
            cfg=hud_cfg,
            _kp_icons=lambda s, kc: {"participation": (10, 15)},
            read_top=lambda s: (hud_live_inst._kp_icons(s, hud_cfg["top_right"]["kp_row"]), {"participation": 3}, {"participation": 0.95}, {"participation"})[1:],
        )
        live_handle = SimpleNamespace(hud=hud_handle.hud, capabilities={"crnn_v2_engine": None})
        live_tr = run_nonsummary._run_hud_live_observed(live_handle, hud_live_inst, snip, lazy_eng)
        self.assertIsNotNone(live_tr["field_rois"]["participation"])

    def test_run_summary_v2_counters_preserves_teammate_kda_retries(self):
        counters: Counter[str] = Counter()
        trace_log = [
            {"field": "left.kda", "v2_called": True, "v2_used": False, "fallback_called": True},
            {"field": "left.kda", "v2_called": True, "v2_used": True, "fallback_called": False},
            {"field": "self.damage", "v2_called": False, "v2_used": False, "fallback_called": True},
        ]
        run_summary.tally_v2_counters(trace_log, counters)
        self.assertEqual(counters["v2_called"], 2)
        self.assertEqual(counters["v2_fallback"], 1)
        self.assertEqual(counters["v2_used"], 1)
        self.assertEqual(counters["rapid_only"], 1)

    def test_run_nonsummary_require_replay_analysis_covers_other_dataset(self):
        captured: list[bool] = []

        def _stop_bootstrap(**kwargs: Any) -> Any:
            captured.append(bool(kwargs.get("require_replay_analysis")))
            raise RuntimeError("STOP_AFTER_BOOTSTRAP")

        with tempfile.TemporaryDirectory() as td, mock.patch.object(loader, "bootstrap_evo_target", side_effect=_stop_bootstrap):
            for ds_arg in ("other", "xp", "main,xp"):
                with self.assertRaisesRegex(RuntimeError, "STOP_AFTER_BOOTSTRAP"):
                    run_nonsummary.main(
                        [
                            "--label", "t",
                            "--load-mode", "source_dir",
                            "--target-root", td,
                            "--stage", td,
                            "--out", td,
                            "--datasets", ds_arg,
                        ]
                    )
        self.assertEqual(captured, [True, False, True])


class TestRunLatencyDriver(unittest.TestCase):
    def test_alternating_order_summarize_and_no_compare_suite_arms(self):
        self.assertFalse(hasattr(run_latency, "compare_suite_arms"))
        self.assertEqual(run_latency.alternating_order(1), ("base", "cand"))
        self.assertEqual(run_latency.alternating_order(2), ("cand", "base"))
        self.assertEqual(run_latency.alternating_order(3), ("base", "cand"))

        arm_sum = run_latency.summarize_arm_rounds(
            "cand",
            [
                {"round": 1, "n": 10, "admitted": 8, "errors": 0, "p50": 10.0, "rapid_calls": 2, "v2_hits": 40, "v2_fallbacks": 2},
                {"round": 2, "n": 10, "admitted": 9, "errors": 0, "p50": 12.0, "rapid_calls": 4, "v2_hits": 38, "v2_fallbacks": 4},
            ],
            [9.0, 11.0, 11.0, 13.0],
        )
        self.assertEqual(arm_sum["admitted_total"], 17)
        self.assertEqual(arm_sum["admitted_per_round"], 8.5)
        self.assertEqual(arm_sum["round_p50_spread"], 2.0)
        self.assertEqual(arm_sum["rapid_calls_per_round"], 3.0)

    def test_rounds_zero_rejected(self):
        with self.assertRaises(SystemExit) as ctx:
            run_latency.main(
                [
                    "--base-spec-json", '{"label":"b","load_mode":"source_dir","target_root":"/tmp/b"}',
                    "--cand-spec-json", '{"label":"c","load_mode":"source_dir","target_root":"/tmp/c"}',
                    "--stage", "/tmp/stage",
                    "--out", "/tmp/out",
                    "--rounds", "0",
                ]
            )
        self.assertNotEqual(ctx.exception.code, 0)

    def test_readline_with_timeout_reads_line_and_kills_hung_subprocess(self):
        # Fast child succeeds
        fast_proc = subprocess.Popen(
            [sys.executable, "-u", "-c", "print('{\"ok\": true}', flush=True)"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            line = run_latency._readline_with_timeout(fast_proc, timeout_s=5.0)
            self.assertEqual(json.loads(line), {"ok": True})
        finally:
            run_latency._terminate_process(fast_proc)
            if fast_proc.stdout:
                fast_proc.stdout.close()
            if fast_proc.stderr:
                fast_proc.stderr.close()

        # Hung child times out cleanly and is terminated/killed
        hung_proc = subprocess.Popen(
            [sys.executable, "-u", "-c", "import time; time.sleep(30)"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            with self.assertRaises(TimeoutError):
                run_latency._readline_with_timeout(hung_proc, timeout_s=0.25)
            self.assertIsNotNone(hung_proc.poll())
        finally:
            run_latency._terminate_process(hung_proc)
            if hung_proc.stdout:
                hung_proc.stdout.close()
            if hung_proc.stderr:
                hung_proc.stderr.close()

    def test_run_latency_sets_utf8_env_when_spawning_worker(self):
        env = run_latency._worker_env()
        self.assertEqual(env["PYTHONUTF8"], "1")
        self.assertEqual(env["PYTHONIOENCODING"], "utf-8")

        captured_envs: list[dict[str, str]] = []

        def _fake_popen(*args: Any, **kwargs: Any) -> Any:
            _ = args
            captured_envs.append(dict(kwargs.get("env") or {}))
            raise RuntimeError("STOP_AFTER_POPEN")

        with tempfile.TemporaryDirectory() as td, mock.patch.object(run_latency.subprocess, "Popen", side_effect=_fake_popen):
            with self.assertRaisesRegex(RuntimeError, "STOP_AFTER_POPEN"):
                run_latency.main(
                    [
                        "--base-spec-json", '{"label":"b","load_mode":"source_dir","target_root":"/tmp/b"}',
                        "--cand-spec-json", '{"label":"c","load_mode":"source_dir","target_root":"/tmp/c"}',
                        "--stage", td,
                        "--out", td,
                        "--rounds", "2",
                    ]
                )
        self.assertEqual(len(captured_envs), 1)
        self.assertEqual(captured_envs[0]["PYTHONUTF8"], "1")
        self.assertEqual(captured_envs[0]["PYTHONIOENCODING"], "utf-8")

    def test_latency_worker_redirects_os_fd1_to_stderr_protecting_json_pipe(self):
        """Native C++/ORT stdout writes to OS fd 1 must land on stderr, never corrupting JSON protocol stdout."""
        child_code = (
            f"import json, os, sys\n"
            f"from types import SimpleNamespace\n"
            f"sys.path.insert(0, {str(_PKG_PARENT)!r})\n"
            f"import numpy as np\n"
            f"from evo_eval.win_worker import adapter, latency_worker, loader\n"
            f"def _fake_bootstrap(**kw):\n"
            f"    os.write(1, b'ORT_CPP_NATIVE_NOISE\\n')\n"
            f"    print('PYTHON_PRINT_NOISE', flush=True)\n"
            f"    return SimpleNamespace(\n"
            f"        cv2=SimpleNamespace(setNumThreads=lambda n: None),\n"
            f"        np=np,\n"
            f"        ocr=SimpleNamespace(LazyEngine=None, SMALL_CROP_PARAMS=None, create_engine=lambda p: (lambda im: None), load_config=lambda *a: {{}}),\n"
            f"        hud=SimpleNamespace(), xp_page=SimpleNamespace(), screens=SimpleNamespace(),\n"
            f"        game_aspect=SimpleNamespace(), layout=SimpleNamespace(), summary_page=SimpleNamespace(),\n"
            f"        legends=SimpleNamespace(LegendDetector=lambda: None),\n"
            f"        weapons=SimpleNamespace(WeaponDetector=lambda: None),\n"
            f"        crnn_mode='live',\n"
            f"        capabilities={{'crnn_v2_engine': None, 'crnn_rt_engine': None, 'live_wires_crnn_runtime': False}},\n"
            f"        runtime_info={{'label': 'fd1-test'}},\n"
            f"        filtered_languages=lambda: ['zh-CN'],\n"
            f"    )\n"
            f"loader.bootstrap_evo_target = _fake_bootstrap\n"
            f"rc = latency_worker.main([\n"
            f"    '--label', 'fd1-test', '--load-mode', 'source_dir', '--target-root', '.',\n"
            f"    '--stage', '.', '--rt-dir', '.', '--suites', '',\n"
            f"])\n"
            f"raise SystemExit(rc)\n"
        )
        proc = subprocess.run(
            [sys.executable, "-u", "-c", child_code],
            input='{"cmd":"quit"}\n',
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr:\n{proc.stderr}")
        out_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        self.assertEqual(len(out_lines), 2, msg=f"stdout was:\n{proc.stdout!r}")
        ready_msg = json.loads(out_lines[0])
        bye_msg = json.loads(out_lines[1])
        self.assertTrue(ready_msg["ready"])
        self.assertTrue(bye_msg["bye"])
        self.assertIn("ORT_CPP_NATIVE_NOISE", proc.stderr)
        self.assertIn("PYTHON_PRINT_NOISE", proc.stderr)


class TestStaticHygieneAndCleanImports(unittest.TestCase):
    OWNED_FILES: tuple[Path, ...] = (
        _PKG_PARENT / "evo_eval" / "models.py",
        _PKG_PARENT / "evo_eval" / "scoring.py",
        _PKG_PARENT / "evo_eval" / "win_worker" / "constants.py",
        _PKG_PARENT / "evo_eval" / "win_worker" / "loader.py",
        _PKG_PARENT / "evo_eval" / "win_worker" / "adapter.py",
        _PKG_PARENT / "evo_eval" / "win_worker" / "run_nonsummary.py",
        _PKG_PARENT / "evo_eval" / "win_worker" / "run_summary.py",
        _PKG_PARENT / "evo_eval" / "win_worker" / "latency_worker.py",
        _PKG_PARENT / "evo_eval" / "win_worker" / "run_latency.py",
        Path(__file__).resolve(),
    )

    def test_zero_unused_imports_and_variables_ast(self):
        """AST check matching Ruff F401/F841 across all owned files."""
        for fpath in self.OWNED_FILES:
            if not fpath.is_file():
                continue
            tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))

            # Collect all loaded names in the module (excluding __all__ strings? include __all__ exports!).
            exported: set[str] = set()
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and tgt.id == "__all__" and isinstance(node.value, (ast.List, ast.Tuple)):
                            for elt in node.value.elts:
                                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                    exported.add(elt.value)

            loaded_names: set[str] = set(exported)
            for node in ast.walk(tree):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    loaded_names.add(node.id)

            # Check top-level imports (excluding `from __future__ import annotations`)
            imported: list[tuple[str, int]] = []
            for node in tree.body:
                stmts = [node]
                if isinstance(node, ast.Try):
                    stmts = list(node.body) + [s for h in node.handlers for s in h.body]
                for st in stmts:
                    if isinstance(st, ast.Import):
                        for alias in st.names:
                            bound = alias.asname or alias.name.split(".")[0]
                            imported.append((bound, st.lineno))
                    elif isinstance(st, ast.ImportFrom) and st.module != "__future__":
                        for alias in st.names:
                            bound = alias.asname or alias.name
                            imported.append((bound, st.lineno))
            unused_imports = [(n, ln) for n, ln in imported if n not in loaded_names]
            self.assertEqual(unused_imports, [], f"Unused imports in {fpath.name}: {unused_imports}")

            # Check function-local unused variables (F841)
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                assigned_local: dict[str, int] = {}
                loaded_local: set[str] = set()

                def _walk_body(stmts_list):
                    for st in stmts_list:
                        for sub in ast.iter_child_nodes(st):
                            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                                # Nested defs may capture outer locals (free vars)
                                for inner in ast.walk(sub):
                                    if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Load):
                                        loaded_local.add(inner.id)
                            else:
                                for inner in ast.walk(sub):
                                    if isinstance(inner, ast.Name):
                                        if isinstance(inner.ctx, ast.Load):
                                            loaded_local.add(inner.id)
                                        elif isinstance(inner.ctx, ast.Store) and not inner.id.startswith("_"):
                                            assigned_local.setdefault(inner.id, inner.lineno)
                        if isinstance(st, ast.Assign):
                            for t in st.targets:
                                for inner in ast.walk(t):
                                    if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store) and not inner.id.startswith("_"):
                                        assigned_local.setdefault(inner.id, inner.lineno)
                        elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and not st.target.id.startswith("_"):
                            assigned_local.setdefault(st.target.id, st.target.lineno)

                _walk_body(node.body)
                # Exclude attribute-store / subscript-store false positives already filtered by ast.Name(ctx=Store)
                unused_vars = [(k, ln) for k, ln in assigned_local.items() if k not in loaded_local]
                self.assertEqual(unused_vars, [], f"Unused locals in {fpath.name}:{node.name}: {unused_vars}")

    def test_clean_import_without_cv2_or_pil_and_without_stdout_hijack(self):
        """All Layer-1 modules import cleanly when cv2 and PIL are blocked, and latency_worker does not hijack stdout."""
        script = (
            f"import sys\n"
            f"sys.path.insert(0, {str(_PKG_PARENT)!r})\n"
            f"sys.modules['cv2'] = None\n"
            f"sys.modules['PIL'] = None\n"
            f"from evo_eval import models, scoring\n"
            f"from evo_eval.win_worker import constants, loader, adapter, run_nonsummary, run_summary, latency_worker, run_latency\n"
            f"assert models and scoring and constants and loader and adapter and run_nonsummary and run_summary and latency_worker and run_latency\n"
            f"print('CLEAN_IMPORT_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(_PKG_PARENT),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr:\n{proc.stderr}")
        self.assertEqual(proc.stdout.strip(), "CLEAN_IMPORT_OK")

    def test_latency_worker_import_preserves_stdout(self):
        self.assertIsNotNone(latency_worker.ALL_LATENCY_SUITES)

    def test_standalone_flat_workers_dir_import_without_package_or_cv2(self):
        """Simulate remote Windows flat workers/ sync without evo_eval package or cv2/PIL."""
        import shutil

        with tempfile.TemporaryDirectory() as td:
            flat = Path(td)
            sources = [
                _PKG_PARENT / "evo_eval" / "win_worker" / "constants.py",
                _PKG_PARENT / "evo_eval" / "win_worker" / "loader.py",
                _PKG_PARENT / "evo_eval" / "win_worker" / "adapter.py",
                _PKG_PARENT / "evo_eval" / "win_worker" / "run_nonsummary.py",
                _PKG_PARENT / "evo_eval" / "win_worker" / "run_summary.py",
                _PKG_PARENT / "evo_eval" / "win_worker" / "latency_worker.py",
                _PKG_PARENT / "evo_eval" / "win_worker" / "run_latency.py",
            ]
            for src in sources:
                shutil.copy2(src, flat / src.name)

            script = (
                "import sys\n"
                "sys.modules['cv2'] = None\n"
                "sys.modules['PIL'] = None\n"
                "import constants, loader, adapter, run_nonsummary, run_summary, latency_worker, run_latency\n"
                "print('FLAT_OK')\n"
            )
            proc = subprocess.run(
                [sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(flat)!r})\n{script}"],
                cwd=str(flat),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"stderr:\n{proc.stderr}")
            self.assertEqual(proc.stdout.strip(), "FLAT_OK")


def main() -> bool:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return result.wasSuccessful()


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
