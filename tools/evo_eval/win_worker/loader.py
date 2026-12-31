"""Unified Evo target loader, capability probe, and runtime fingerprinting.

Runs inside a fresh worker subprocess for a single Evo target so two versions never
collide in `sys.modules` or global layout/CRNN singletons. `source_dir` loads natively;
`pyz` dynamically delegates to `evo_eval.local_ops.pyz_loader` (or sibling `pyz_loader.py`).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib
import inspect
import os
from pathlib import Path
import platform
import subprocess
import sys
from types import SimpleNamespace
from typing import Any
import warnings

try:
    from evo_eval.win_worker.constants import RAW_SCHEMA_VERSION
except ModuleNotFoundError as _exc:
    if _exc.name not in ("evo_eval", "evo_eval.win_worker", "evo_eval.win_worker.constants"):
        raise
    _WORKER_DIR = str(Path(__file__).resolve().parent)
    if _WORKER_DIR not in sys.path:
        sys.path.insert(0, _WORKER_DIR)
    from constants import RAW_SCHEMA_VERSION

_CORE_ISOLATION_ENV = frozenset({"EVO_DATA_DIR", "EVO_VIDEOCONFIG", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"})
_FORCED_ENV_PREFIX = "FORCE:"
_VALID_CRNN_MODES = frozenset({"auto", "live", "crnn_fusion", "crnn_only"})
_CORE_MODULES: tuple[str, ...] = (
    "paths", "ocr", "layout", "game_aspect", "game_lang", "screens", "hud", "in_match",
    "summary_page", "teammates", "xp_page", "lobby", "eliminated", "match_start",
    "pack_vision", "legends", "weapons",
)
_OPTIONAL_MODULES: tuple[str, ...] = ("crnn_v2", "crnn_runtime", "replay_crops", "replay_analysis", "evo_log")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _import_pyz_loader() -> Any:
    try:
        return importlib.import_module("evo_eval.local_ops.pyz_loader")
    except ModuleNotFoundError as exc:
        if exc.name not in ("evo_eval", "evo_eval.local_ops", "evo_eval.local_ops.pyz_loader"):
            raise
    worker_dir = str(Path(__file__).resolve().parent)
    if worker_dir not in sys.path:
        sys.path.insert(0, worker_dir)
    try:
        return importlib.import_module("pyz_loader")
    except ModuleNotFoundError as exc:
        if exc.name == "pyz_loader":
            raise RuntimeError(
                "load_mode='pyz' requires evo_eval.local_ops.pyz_loader (or sibling pyz_loader.py)."
            ) from exc
        raise


def _apply_extra_env(extra_env: dict[str, str] | None) -> None:
    for raw_k, raw_v in (extra_env or {}).items():
        k, v = str(raw_k).strip(), str(raw_v)
        upper_k = k.upper()
        if upper_k in ("EVO_DATA_DIR", f"{_FORCED_ENV_PREFIX}EVO_DATA_DIR"):
            raise ValueError("Refusing to override EVO_DATA_DIR via extra_env (isolated rt_dir is mandatory).")
        if upper_k in _CORE_ISOLATION_ENV:
            raise ValueError(
                f"Refusing to override protected isolation env var {k!r}; prefix with '{_FORCED_ENV_PREFIX}' only if intentional."
            )
        if upper_k.startswith(_FORCED_ENV_PREFIX):
            real_k = k[len(_FORCED_ENV_PREFIX) :]
            if real_k.upper() == "EVO_DATA_DIR":
                raise ValueError("Refusing to override EVO_DATA_DIR even with FORCE: prefix.")
            warnings.warn(f"Overriding protected isolation env var {real_k!r} via {k!r}.", RuntimeWarning, stacklevel=2)
            os.environ[real_k] = v
        else:
            os.environ[k] = v


def _code_mentions_name(code_obj: Any, target: str) -> bool:
    if target in getattr(code_obj, "co_names", ()):
        return True
    return any(hasattr(c, "co_names") and _code_mentions_name(c, target) for c in getattr(code_obj, "co_consts", ()))


def _detect_live_uses_crnn_runtime(hud_mod: Any) -> bool:
    """Check whether live `hud.py` natively wires `crnn_runtime` (works on source and PYZ bytecode)."""
    mod_dict = getattr(hud_mod, "__dict__", None)
    if (isinstance(mod_dict, dict) and "crnn_runtime" in mod_dict) or getattr(hud_mod, "crnn_runtime", None) is not None:
        return True
    try:
        if "crnn_runtime" in inspect.getsource(hud_mod):
            return True
    except (OSError, TypeError):
        pass
    if isinstance(mod_dict, dict):
        for obj in mod_dict.values():
            code_obj = getattr(obj, "__code__", None)
            if code_obj is not None and _code_mentions_name(code_obj, "crnn_runtime"):
                return True
            if inspect.isclass(obj):
                for attr in obj.__dict__.values():
                    fn_code = getattr(attr, "__code__", None)
                    if fn_code is not None and _code_mentions_name(fn_code, "crnn_runtime"):
                        return True
    return False


@dataclass
class EvoRuntimeHandle:
    """Loaded Evo modules + probed capabilities + immutable runtime fingerprint."""

    label: str
    load_mode: str
    root: Path
    rt_dir: Path
    crnn_mode: str
    crnn_variant: str
    model_dir: Path | None
    modules: dict[str, Any]
    capabilities: dict[str, Any]
    runtime_info: dict[str, Any]

    def __getattr__(self, name: str) -> Any:
        if name in self.modules:
            return self.modules[name]
        raise AttributeError(name)

    def reset_frame_state(self) -> None:
        self.layout.set_game_aspect(None)
        self.layout.set_bars(None)
        crnn_v2 = self.modules.get("crnn_v2")
        hub = getattr(crnn_v2, "LIVE_DPS_HUB", None) if crnn_v2 is not None else None
        if hub is not None and hasattr(hub, "reset_live"):
            hub.reset_live()

    def make_in_match_watcher(self, hud_inst: Any, *, name_cfg: dict | None = None, weapons: Any = None) -> Any:
        cls = self.in_match.InMatchWatcher
        post = SimpleNamespace(player_name=None, on_legend=lambda *a, **kw: None, finish=lambda *a, **kw: None)
        params = inspect.signature(cls.__init__).parameters
        kwargs: dict[str, Any] = {"weapons": weapons} if ("weapons" in params and weapons is not None) else {}
        if "log" in params:
            return cls(hud_inst, post, lambda *_a, **_kw: None, name_cfg or {}, **kwargs)
        return cls(hud_inst, post, name_cfg or {}, **kwargs)

    def filtered_languages(self) -> list[str]:
        return [lg for lg in self.game_lang.languages() if lg and not str(lg).startswith("._")]


def _resolve_and_verify_rt_model(
    crnn_rt_eng: Any,
    crnn_summary: dict[str, Any] | None,
    resolved_model_dir: Path | None,
) -> tuple[str, str]:
    mp = (
        getattr(crnn_rt_eng, "model_path", None)
        or getattr(crnn_rt_eng, "_model_path", None)
        or (crnn_summary or {}).get("model_path")
        or (crnn_summary or {}).get("path")
    )
    if mp is None and resolved_model_dir is not None and crnn_summary and crnn_summary.get("filename"):
        cand_mp = resolved_model_dir / str(crnn_summary["filename"])
        if cand_mp.is_file():
            mp = cand_mp
    if mp is None:
        if resolved_model_dir is not None:
            raise RuntimeError(
                f"Requested model_dir={resolved_model_dir}, but crnn_runtime inferencer exposed no resolvable model path."
            )
        return "", ""
    mp_resolved = Path(mp).resolve()
    if resolved_model_dir is not None and not mp_resolved.is_relative_to(resolved_model_dir):
        raise RuntimeError(
            f"Requested model_dir={resolved_model_dir}, but crnn_runtime loaded model outside model_dir: {mp_resolved}"
        )
    if not mp_resolved.is_file():
        if resolved_model_dir is not None:
            raise RuntimeError(f"Resolved CRNN model file does not exist: {mp_resolved}")
        return "", ""
    return str(mp_resolved), sha256_file(mp_resolved)


def bootstrap_evo_target(
    *,
    label: str,
    load_mode: str,
    target_root: str | Path,
    rt_dir: str | Path,
    crnn_mode: str = "auto",
    crnn_variant: str = "",
    model_dir: str | Path | None = None,
    extra_env: dict[str, str] | None = None,
    require_replay_analysis: bool = False,
) -> EvoRuntimeHandle:
    """Bootstrap one Evo target in isolation, pin single-threaded runtime, and fingerprint it."""
    if crnn_mode not in _VALID_CRNN_MODES:
        raise ValueError(f"Unsupported crnn_mode: {crnn_mode!r}")
    for _stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8")
            except Exception:
                pass

    rt_path = Path(rt_dir).resolve()
    rt_path.mkdir(parents=True, exist_ok=True)
    root_path = Path(target_root).resolve()

    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["EVO_DATA_DIR"] = str(rt_path)
    os.environ["EVO_VIDEOCONFIG"] = str(rt_path / "no-videoconfig")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

    resolved_model_dir: Path | None = None
    if model_dir:
        resolved_model_dir = Path(model_dir).resolve()
        if not resolved_model_dir.exists():
            raise FileNotFoundError(f"Model directory does not exist: {resolved_model_dir}")
        os.environ["EVO_CRNN_MODEL_DIR"] = str(resolved_model_dir)
    else:
        os.environ.pop("EVO_CRNN_MODEL_DIR", None)

    if crnn_variant:
        os.environ["EVO_CRNN_VARIANT"] = crnn_variant
    else:
        os.environ.pop("EVO_CRNN_VARIANT", None)
    _apply_extra_env(extra_env)

    exe_sha256, git_sha = "", ""
    pyz_app_dir: Path | None = None
    if load_mode == "pyz":
        pyz_loader = _import_pyz_loader()
        root_path = Path(pyz_loader.resolve_packaged_app_dir(root_path))
        pyz_app_dir = root_path
        exe_sha256 = sha256_file(pyz_loader._install_pyz_finder(root_path, set_frozen=True))
    elif load_mode == "source_dir":
        code_dir = root_path / "code"
        if not code_dir.is_dir():
            raise FileNotFoundError(f"Missing code/ directory under Evo source repo: {root_path}")
        if str(code_dir) not in sys.path:
            sys.path.insert(0, str(code_dir))
        try:
            proc = subprocess.run(["git", "-C", str(root_path), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, check=False)
            if proc.returncode == 0:
                git_sha = proc.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    else:
        raise ValueError(f"Unsupported load_mode: {load_mode!r}")

    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    try:
        import onnxruntime as ort
        ort_version = getattr(ort, "__version__", "")
    except ModuleNotFoundError as exc:
        if exc.name != "onnxruntime":
            raise
        ort, ort_version = None, ""

    modules: dict[str, Any] = {"cv2": cv2, "np": np, "ort": ort}
    for name in _CORE_MODULES:
        modules[name] = importlib.import_module(name)
        if name == "paths" and load_mode == "pyz" and pyz_app_dir is not None and hasattr(modules["paths"], "EXE_DIR"):
            try:
                modules["paths"].EXE_DIR = pyz_app_dir
            except Exception:
                pass
    for opt_name in _OPTIONAL_MODULES:
        try:
            modules[opt_name] = importlib.import_module(opt_name)
        except ModuleNotFoundError as exc:
            if exc.name == opt_name:
                modules[opt_name] = None
            else:
                raise

    crnn_v2, crnn_rt = modules["crnn_v2"], modules["crnn_runtime"]
    live_wires_crnn_rt = _detect_live_uses_crnn_runtime(modules["hud"])
    v2_eng = crnn_rt_eng = None
    crnn_model_path = crnn_model_sha256 = ""
    crnn_summary: dict[str, Any] | None = None
    cropper_info: dict[str, Any] | None = None

    if crnn_v2 is not None:
        if hasattr(crnn_v2, "reset_engine_cache"):
            crnn_v2.reset_engine_cache()
        if hasattr(crnn_v2, "get_engine"):
            v2_eng = crnn_v2.get_engine()
            if v2_eng is not None:
                mp = getattr(v2_eng, "model_path", None) or getattr(v2_eng, "_model_path", None)
                if mp and Path(mp).is_file():
                    crnn_model_path, crnn_model_sha256 = str(Path(mp).resolve()), sha256_file(Path(mp))
                crnn_summary = {
                    "kind": "crnn_v2",
                    "variant": crnn_variant or getattr(v2_eng, "variant", "default"),
                    "min_conf": getattr(v2_eng, "min_conf", None),
                    "min_valid_prob": getattr(v2_eng, "min_valid_prob", None),
                }

    effective_mode = crnn_mode
    if effective_mode == "auto":
        effective_mode = "crnn_fusion" if (crnn_rt is not None and resolved_model_dir is not None and not live_wires_crnn_rt) else "live"

    explicit_crnn_rt = effective_mode in ("crnn_fusion", "crnn_only")
    has_hud_cropper = any(
        callable(getattr(modules.get(mod_name), "extract_hud_field_crops", None))
        for mod_name in ("replay_crops", "replay_analysis")
    )
    if explicit_crnn_rt:
        if crnn_rt is None:
            raise RuntimeError(f"crnn_mode={effective_mode!r} requested, but target {label!r} has no crnn_runtime module.")
        if require_replay_analysis and not live_wires_crnn_rt and not has_hud_cropper:
            raise RuntimeError(
                f"crnn_mode={effective_mode!r} requested for HUD evaluation, but target {label!r} "
                "has neither replay_crops nor replay_analysis providing extract_hud_field_crops."
            )

    if crnn_rt is not None and (resolved_model_dir is not None or explicit_crnn_rt):
        loader_fn = getattr(crnn_rt, "load_hot_inferencer", None)
        if callable(loader_fn):
            crnn_rt_eng = loader_fn(model_dir=resolved_model_dir) if resolved_model_dir else loader_fn()
        if crnn_rt_eng is None:
            if explicit_crnn_rt:
                raise RuntimeError(
                    f"crnn_mode={effective_mode!r} requested, but crnn_runtime.load_hot_inferencer() returned None (model_dir={resolved_model_dir})."
                )
        else:
            summary_fn = getattr(crnn_rt_eng, "model_summary", None)
            if callable(summary_fn):
                crnn_summary = dict(summary_fn())
            crnn_model_path, crnn_model_sha256 = _resolve_and_verify_rt_model(crnn_rt_eng, crnn_summary, resolved_model_dir)
        get_cropper = getattr(crnn_rt, "get_canonical_hud_cropper", None)
        cropper = get_cropper() if callable(get_cropper) else None
        if cropper is not None:
            cropper_info = {
                k: getattr(cropper, k, None)
                for k in ("width", "height", "min_aspect", "max_aspect", "dynamic_remaining_squads")
            }

    model_root = Path(getattr(modules["ocr"], "MODEL_DIR", ""))
    rapid_hashes = {
        p.name: sha256_file(p)
        for p in (sorted(model_root.glob("*.onnx")) if model_root.is_dir() else ())
        if not p.name.startswith("._") and p.is_file()
    }

    app_version = ""
    try:
        app_version = str(getattr(importlib.import_module("storage"), "APP_VERSION", "") or "")
    except ModuleNotFoundError as exc:
        if exc.name != "storage":
            raise

    capabilities = {
        "has_crnn_v2": crnn_v2 is not None,
        "crnn_v2_active": v2_eng is not None,
        "has_crnn_runtime": crnn_rt is not None,
        "crnn_runtime_active": crnn_rt_eng is not None,
        "live_wires_crnn_runtime": live_wires_crnn_rt,
        "has_evo_log": modules["evo_log"] is not None,
        "effective_crnn_mode": effective_mode,
        "crnn_v2_engine": v2_eng,
        "crnn_rt_engine": crnn_rt_eng,
    }
    runtime_info = {
        "schema_version": RAW_SCHEMA_VERSION,
        "label": label,
        "load_mode": load_mode,
        "target_root": str(root_path),
        "app_version": app_version,
        "git_sha": git_sha,
        "exe_sha256": exe_sha256,
        "config_dir": str(getattr(modules["paths"], "CONFIG_DIR", "")),
        "effective_crnn_mode": effective_mode,
        "crnn_variant": crnn_variant,
        "rapidocr_model_hashes": rapid_hashes,
        "crnn_model_path": crnn_model_path,
        "crnn_model_sha256": crnn_model_sha256,
        "crnn_summary": crnn_summary,
        "cropper": cropper_info,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "cv2": getattr(cv2, "__version__", ""),
        "cv_threads": cv2.getNumThreads(),
        "numpy": getattr(np, "__version__", ""),
        "onnxruntime": ort_version,
    }
    return EvoRuntimeHandle(
        label=label, load_mode=load_mode, root=root_path, rt_dir=rt_path,
        crnn_mode=effective_mode, crnn_variant=crnn_variant, model_dir=resolved_model_dir,
        modules=modules, capabilities=capabilities, runtime_info=runtime_info,
    )
