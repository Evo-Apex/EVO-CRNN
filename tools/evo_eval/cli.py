"""Command-line entrypoint for version-agnostic two-version Evo evaluation.

Core module (Layer 1): stdlib + `evo_eval.models` only at import time. Standalone
Layer 1 (`EVO-CRNN/tools/evo_eval`) supports `verify-dataset`, `local-compare`,
and `analyze` without `evo_eval.local_ops`. Layer 2 SSH/remote orchestration
(`compare`, `stage-datasets`), legacy archive loaders (`analyze --legacy`), HTML
visuals, and `render-plain` are imported lazily and guarded via `_require_local_ops`.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import dataclasses
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any

from evo_eval.models import (
    ALL_SUITES,
    CrnnMode,
    DEFAULT_SUMMARY_DATASET_VERSION,
    DatasetPaths,
    PreparedTarget,
    RAW_SCHEMA_VERSION,
    SuiteName,
    TargetInput,
    TargetSpec,
    require_external_mount,
)


def _slugify(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text.strip()).strip("-._")[:64] or "evo-target"


def redact_env(env: dict[str, str]) -> dict[str, str]:
    """Replace raw env values with deterministic short hashes for plans, logs, and stdout."""
    return {k: f"<sha256:{hashlib.sha256(str(v).encode('utf-8')).hexdigest()[:8]}>" for k, v in sorted(env.items())}


def _redacted_dict(obj: TargetSpec | PreparedTarget) -> dict[str, Any]:
    data = obj.to_dict()
    if data.get("extra_env"):
        data["extra_env"] = redact_env(data["extra_env"])
    return data


def _has_local_ops() -> bool:
    """Return True iff Layer 2 package `evo_eval.local_ops` is importable."""
    try:
        return importlib.util.find_spec("evo_eval.local_ops") is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _require_local_ops(feature: str) -> None:
    if not _has_local_ops():
        raise SystemExit(
            f"Error: {feature} requires Layer 2 (`evo_eval.local_ops`), which is not available in this standalone Layer 1 installation. "
            "Run from the full `evo-eval` repo, or use Layer 1 commands (`verify-dataset`, `local-compare`, `analyze`)."
        )


def _load_settings(config_path: str = "") -> Any:
    if not _has_local_ops():
        if config_path:
            _require_local_ops(f"--config {config_path}")
        return SimpleNamespace(
            win_host="",
            win_python="python",
            win_work_root="",
            archive_root="",
            artifact_root="",
            innounp_zip="",
        )
    from evo_eval.local_ops.config import load_local_settings

    return load_local_settings(config_path)


def _parse_kv_pairs(items: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Expected KEY=VALUE for --*-env, got: {item!r}")
        k, v = item.split("=", 1)
        if not k.strip():
            raise ValueError(f"Empty env key in {item!r}")
        out[k.strip()] = v
    return out


def _resolve_suites(raw_suites: str) -> tuple[SuiteName, ...]:
    ordered: list[SuiteName] = []
    for s in (x.strip().lower() for x in str(raw_suites).split(",") if x.strip()):
        if s not in ALL_SUITES:
            raise ValueError(f"Unknown suite {s!r}; expected subset of {', '.join(ALL_SUITES)}")
        if s not in ordered:
            ordered.append(s)  # type: ignore[arg-type]
    if not ordered:
        raise ValueError("At least one evaluation suite must be enabled.")
    return tuple(ordered)


def _validate_compare_limits(args: argparse.Namespace) -> None:
    if int(args.rounds) < 1:
        raise ValueError(f"--rounds must be >= 1, got {args.rounds}")
    if int(args.max_nonsummary_frames) < 0:
        raise ValueError(f"--max-nonsummary-frames must be >= 0, got {args.max_nonsummary_frames}")
    if int(args.max_summary_frames) < 0:
        raise ValueError(f"--max-summary-frames must be >= 0, got {args.max_summary_frames}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_file_entries(entries: list[tuple[Path, str]]) -> str:
    h = hashlib.sha256()
    for full, rel in sorted(entries, key=lambda x: x[1]):
        h.update(rel.encode("utf-8") + b"\x00" + _sha256_file(full).encode("ascii") + b"\n")
    return h.hexdigest()


def _resolve_latency_ids_path(stage: Path) -> Path:
    for cand in (
        stage / "latency_main_ids.json",
        stage / "non-summary-090b2-eval" / "bench-090b2" / "scripts" / "latency_main_ids.json",
    ):
        if cand.is_file():
            return cand
    return stage / "latency_main_ids.json"


def _required_dataset_groups(suites: tuple[SuiteName, ...]) -> list[str]:
    suite_set = set(suites)
    groups: list[str] = []
    if "nonsummary" in suite_set or "latency" in suite_set:
        groups.append("nonsummary")
    if "summary" in suite_set or "latency" in suite_set:
        groups.append("summary")
    if "latency" in suite_set:
        groups.append("latency_ids")
    return groups


def _diagnose_stage_nesting(stage: Path) -> list[str]:
    """Detect common wrong-root / double-nested stage directory mistakes."""
    hints: list[str] = []
    if (stage / "frozen" / "main.jsonl").is_file() or (stage / "gt_v3_finegrained.json").is_file():
        hints.append(
            f"{stage} looks like a nested dataset subdirectory (found frozen/main.jsonl or gt_v3_finegrained.json directly); "
            f"pass its parent stage root ({stage.parent}) instead."
        )
    try:
        children = sorted(c for c in stage.iterdir() if c.is_dir())
    except OSError:
        children = []
    for child in children:
        if (child / "non-summary-v2-20261230-2146" / "frozen" / "main.jsonl").is_file() or (
            child / "v3-finegrained" / "gt_v3_finegrained.json"
        ).is_file():
            hints.append(
                f"Detected double-nested dataset root under {child}; pass --stage {child} instead."
            )
    return hints


def verify_stage_dataset(
    stage: Path,
    suites: tuple[SuiteName, ...],
    *,
    skip_image_hash: bool = False,
) -> dict[str, Any]:
    """Pure-stdlib dataset layout, image-existence, and `.stage_ready.json` SHA-256 verifier."""
    stage_dir = stage.expanduser().resolve()
    needed = _required_dataset_groups(suites)
    errors: list[str] = []
    mismatches: list[dict[str, Any]] = []
    groups_info: dict[str, dict[str, Any]] = {}

    manifest_path = stage_dir / ".stage_ready.json"
    manifest_present = manifest_path.is_file()
    manifest_groups: dict[str, Any] = {}

    if not stage_dir.is_dir():
        errors.append(f"Stage directory does not exist: {stage_dir}")
        return {
            "ok": False,
            "stage": str(stage_dir),
            "suites": list(suites),
            "manifest_present": False,
            "skip_image_hash": bool(skip_image_hash),
            "groups": groups_info,
            "errors": errors,
            "mismatches": mismatches,
        }

    if manifest_present:
        try:
            raw_mf = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(raw_mf, dict) or not isinstance(raw_mf.get("groups"), dict):
                errors.append(f"Malformed .stage_ready.json (expected object with 'groups' dict): {manifest_path}")
            else:
                manifest_groups = raw_mf["groups"]
        except Exception as exc:
            errors.append(f"Failed parsing {manifest_path}: {exc}")

    ns_root = stage_dir / "non-summary-v2-20261230-2146"
    ns_frozen = ns_root / "frozen"
    sum_gt = stage_dir / "v3-finegrained" / "gt_v3_finegrained.json"
    sum_imgs_dir = stage_dir / "summary-20261228-2058"
    lat_ids_path = _resolve_latency_ids_path(stage_dir)

    missing_structural = False

    def _compare_manifest_field(grp: str, field: str, actual: Any) -> None:
        if not manifest_present or not manifest_groups:
            return
        expected_grp = manifest_groups.get(grp)
        if not isinstance(expected_grp, dict):
            return
        if field not in expected_grp:
            mismatches.append({"group": grp, "field": field, "expected": "<present>", "actual": "<missing in manifest>"})
            return
        if expected_grp[field] != actual:
            mismatches.append({"group": grp, "field": field, "expected": expected_grp[field], "actual": actual})

    if "nonsummary" in needed:
        req_jsonls = {
            "main_jsonl_sha256": ns_frozen / "main.jsonl",
            "other_jsonl_sha256": ns_frozen / "other.jsonl",
            "xp_jsonl_sha256": ns_frozen / "xp.jsonl",
        }
        missing_j = [str(p) for p in req_jsonls.values() if not p.is_file()]
        if missing_j:
            missing_structural = True
            errors.append(f"Missing non-summary frozen GT files: {', '.join(missing_j)}")
        else:
            rels: set[str] = set()
            gt_hashes: dict[str, str] = {}
            for key, p in req_jsonls.items():
                gt_hashes[key] = _sha256_file(p)
                for line_no, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError as exc:
                        errors.append(f"Invalid JSON at {p}:{line_no}: {exc}")
                        continue
                    rel = str(rec.get("file") or "")
                    if not rel:
                        errors.append(f"Missing 'file' field at {p}:{line_no}")
                    else:
                        rels.add(rel)

            sorted_rels = sorted(rels)
            found_entries: list[tuple[Path, str]] = []
            missing_imgs: list[str] = []
            for rel in sorted_rels:
                cand = next((r / rel for r in (stage_dir, ns_root) if (r / rel).is_file()), None)
                if cand is None:
                    missing_imgs.append(rel)
                else:
                    found_entries.append((cand, rel))

            if missing_imgs:
                errors.append(
                    f"Missing {len(missing_imgs)} non-summary image(s) referenced in frozen JSONLs "
                    f"(first {min(len(missing_imgs), 10)}: {', '.join(missing_imgs[:10])})"
                )

            grp_info: dict[str, Any] = {
                **gt_hashes,
                "image_count": len(sorted_rels),
                "missing_images": len(missing_imgs),
            }
            if manifest_present and manifest_groups:
                if "nonsummary" not in manifest_groups:
                    mismatches.append({"group": "nonsummary", "field": "<group>", "expected": "present", "actual": "missing in .stage_ready.json"})
                else:
                    for key, digest in gt_hashes.items():
                        _compare_manifest_field("nonsummary", key, digest)
                    _compare_manifest_field("nonsummary", "image_count", len(sorted_rels))
                    if not skip_image_hash and not missing_imgs:
                        img_sha = _hash_file_entries(found_entries)
                        grp_info["images_sha256"] = img_sha
                        _compare_manifest_field("nonsummary", "images_sha256", img_sha)
            groups_info["nonsummary"] = grp_info

    if "summary" in needed:
        missing_s = []
        if not sum_gt.is_file():
            missing_s.append(str(sum_gt))
        if not sum_imgs_dir.is_dir():
            missing_s.append(str(sum_imgs_dir))
        if missing_s:
            missing_structural = True
            errors.append(f"Missing Summary V3 files/directories: {', '.join(missing_s)}")
        else:
            sum_gt_sha = _sha256_file(sum_gt)
            try:
                gt_obj = json.loads(sum_gt.read_text(encoding="utf-8-sig"))
                frames = gt_obj.get("frames") if isinstance(gt_obj, dict) else None
                if not isinstance(frames, list):
                    raise ValueError("Expected 'frames' list in gt_v3_finegrained.json")
            except Exception as exc:
                errors.append(f"Failed parsing {sum_gt}: {exc}")
                frames = []

            sorted_rels = sorted({str(fr["file"]) for fr in frames if isinstance(fr, dict) and fr.get("file")})
            found_entries = []
            missing_imgs = []
            for rel in sorted_rels:
                cand = next((r / rel for r in (sum_imgs_dir, stage_dir) if (r / rel).is_file()), None)
                if cand is None:
                    missing_imgs.append(rel)
                else:
                    found_entries.append((cand, rel))

            if missing_imgs:
                errors.append(
                    f"Missing {len(missing_imgs)} Summary V3 image(s) under {sum_imgs_dir} "
                    f"(first {min(len(missing_imgs), 10)}: {', '.join(missing_imgs[:10])})"
                )

            grp_info = {
                "summary_gt_sha256": sum_gt_sha,
                "image_count": len(sorted_rels),
                "missing_images": len(missing_imgs),
            }
            if manifest_present and manifest_groups:
                if "summary" not in manifest_groups:
                    mismatches.append({"group": "summary", "field": "<group>", "expected": "present", "actual": "missing in .stage_ready.json"})
                else:
                    _compare_manifest_field("summary", "summary_gt_sha256", sum_gt_sha)
                    _compare_manifest_field("summary", "image_count", len(sorted_rels))
                    if not skip_image_hash and not missing_imgs:
                        img_sha = _hash_file_entries(found_entries)
                        grp_info["images_sha256"] = img_sha
                        _compare_manifest_field("summary", "images_sha256", img_sha)
            groups_info["summary"] = grp_info

    if "latency_ids" in needed:
        if not lat_ids_path.is_file():
            missing_structural = True
            errors.append(f"Missing latency ID list: {lat_ids_path}")
        else:
            lat_sha = _sha256_file(lat_ids_path)
            try:
                lat_obj = json.loads(lat_ids_path.read_text(encoding="utf-8"))
                if not isinstance(lat_obj, list):
                    errors.append(f"Expected JSON list in {lat_ids_path}")
            except Exception as exc:
                errors.append(f"Failed parsing {lat_ids_path}: {exc}")
            groups_info["latency_ids"] = {"path": str(lat_ids_path), "latency_main_ids_sha256": lat_sha}
            if manifest_present and manifest_groups:
                if "latency_ids" not in manifest_groups:
                    mismatches.append({"group": "latency_ids", "field": "<group>", "expected": "present", "actual": "missing in .stage_ready.json"})
                else:
                    _compare_manifest_field("latency_ids", "latency_main_ids_sha256", lat_sha)

    if missing_structural:
        errors.extend(_diagnose_stage_nesting(stage_dir))

    return {
        "ok": not errors and not mismatches,
        "stage": str(stage_dir),
        "suites": list(suites),
        "manifest_present": manifest_present,
        "skip_image_hash": bool(skip_image_hash),
        "groups": groups_info,
        "errors": errors,
        "mismatches": mismatches,
    }


def _cache_key(
    target: PreparedTarget,
    suite: str,
    dataset_hash: str,
    max_frames: int,
    *,
    worker_sha: str,
    win_python: str,
    schema_version: str = RAW_SCHEMA_VERSION,
    suite_subset: str = "",
) -> str:
    payload = json.dumps(
        {
            "fingerprint": target.fingerprint,
            "suite": suite,
            "dataset_hash": dataset_hash,
            "max_frames": int(max_frames),
            "worker_sha": worker_sha,
            "win_python": win_python,
            "schema_version": schema_version,
            "suite_subset": suite_subset,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return f"{_slugify(target.label)}__{target.fingerprint[:10]}__{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:12]}"


def _read_cache_if_valid(cache_dir: Path, required_files: tuple[str, ...]) -> Path | None:
    if not (cache_dir / ".cache_ready.json").is_file():
        return None
    return cache_dir if all((cache_dir / name).is_file() for name in required_files) else None


def _rename_with_retry(src: Path, dst: Path) -> None:
    for attempt in range(5):
        try:
            src.rename(dst)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.15 * (attempt + 1))


def _copy_dir_atomic(src: Path, dst: Path, meta: dict[str, Any]) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tok = f"{os.getpid()}.{secrets.token_hex(3)}"
    tmp = dst.with_name(f"{dst.name}.tmp.{tok}")
    old = dst.with_name(f"{dst.name}.old.{tok}")
    shutil.rmtree(tmp, ignore_errors=True)
    moved_old = False
    try:
        shutil.copytree(src, tmp)
        (tmp / ".cache_ready.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        if dst.exists():
            _rename_with_retry(dst, old)
            moved_old = True
        _rename_with_retry(tmp, dst)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        if moved_old and old.exists() and not dst.exists():
            try:
                _rename_with_retry(old, dst)
            except OSError:
                pass
        raise
    if moved_old:
        shutil.rmtree(old, ignore_errors=True)
    return dst


def _with_crnn_mode(prep: PreparedTarget, mode: CrnnMode) -> PreparedTarget:
    if prep.crnn_mode == mode:
        return prep
    fp = hashlib.sha256(f"{prep.fingerprint}:crnn_mode={mode}".encode("utf-8")).hexdigest()[:16]
    return dataclasses.replace(prep, crnn_mode=mode, fingerprint=fp)


def _run_cached_suite(
    *,
    suite: str,
    required_files: tuple[str, ...],
    targets: tuple[tuple[str, PreparedTarget], ...],
    ds_hash: str,
    max_frames: int,
    worker_sha: str,
    win_python: str,
    cache_root: Path,
    out_dir: Path,
    use_cache: bool,
    run_fn: Callable[[PreparedTarget, Path], Path],
) -> dict[str, Path]:
    outputs: dict[str, Path] = {}
    for role, prep in targets:
        ck = _cache_key(prep, suite, ds_hash, max_frames, worker_sha=worker_sha, win_python=win_python, schema_version=RAW_SCHEMA_VERSION)
        cdir = cache_root / suite / ck
        cached = _read_cache_if_valid(cdir, required_files) if use_cache else None
        dest = out_dir / "raw" / suite / role
        if cached is not None:
            print(f"  - {role} ({prep.label}): cache hit ({ck})", flush=True)
            shutil.copytree(cached, dest, dirs_exist_ok=True)
        else:
            print(f"  - {role} ({prep.label}): executing on Windows ...", flush=True)
            run_fn(prep, dest)
            if use_cache:
                _copy_dir_atomic(dest, cdir, {"schema_version": RAW_SCHEMA_VERSION, "worker_sha": worker_sha, "win_python": win_python, "dataset_hash": ds_hash, "target": _redacted_dict(prep)})
        outputs[role] = dest
    return outputs


def _maybe_build_visuals(args: argparse.Namespace, analysis: dict[str, Any], out_dir: Path, datasets: DatasetPaths | None) -> dict[str, Any]:
    if args.skip_visuals:
        return {}
    if not _has_local_ops():
        if args.allow_full_frame or args.copy_html_to:
            _require_local_ops("visual report generation (--allow-full-frame / --copy-html-to)")
        print("Note: evo_eval.local_ops not installed; skipping visual HTML report.", file=sys.stderr, flush=True)
        return {}
    from evo_eval.local_ops.visual_report import build_visual_report

    visual_dir = out_dir / "visual-report"
    meta = build_visual_report(
        analysis,
        visual_dir,
        nonsummary_image_root=datasets.archive_root if datasets else None,
        summary_image_root=datasets.summary_images if datasets else None,
        allow_full_frame=bool(args.allow_full_frame),
    )
    if args.copy_html_to:
        dest = Path(args.copy_html_to).expanduser()
        dest.mkdir(parents=True, exist_ok=True)
        for item in visual_dir.iterdir():
            if item.is_file() and item.suffix.lower() in (".html", ".jpg", ".jpeg", ".png"):
                shutil.copy2(item, dest / item.name)
    return meta


def _target_input_from_args(args: argparse.Namespace, prefix: str) -> TargetInput:
    return TargetInput(
        spec=getattr(args, prefix),
        label=getattr(args, f"{prefix}_label"),
        ref=getattr(args, f"{prefix}_ref"),
        model_dir=getattr(args, f"{prefix}_model_dir"),
        model_release=getattr(args, f"{prefix}_model_release"),
        crnn_variant=getattr(args, f"{prefix}_crnn_variant"),
        crnn_mode=getattr(args, f"{prefix}_crnn_mode"),
        extra_env=_parse_kv_pairs(getattr(args, f"{prefix}_env")),
    )


def _add_target_args(parser: argparse.ArgumentParser, p: str) -> None:
    parser.add_argument(f"--{p}", required=True, help=f"{p} Evo target (Git URL/repo, Windows/Mac dir, Evo.exe, or setup .exe)")
    parser.add_argument(f"--{p}-label", default="", help=f"Display label for {p}")
    parser.add_argument(f"--{p}-ref", default="", help=f"Git branch/tag/SHA for {p} (remote git targets only)")
    parser.add_argument(f"--{p}-model-dir", default="", help=f"Local CRNN model directory for {p}")
    parser.add_argument(f"--{p}-model-release", default="", help=f"GitHub Release model spec owner/repo@tag for {p}")
    parser.add_argument(f"--{p}-crnn-variant", default="", help=f"EVO_CRNN_VARIANT for {p}")
    parser.add_argument(f"--{p}-crnn-mode", default="auto", choices=("auto", "live", "crnn_fusion", "crnn_only"))
    parser.add_argument(f"--{p}-env", action="append", default=[], help=f"Extra KEY=VALUE env var for {p} (repeatable)")


def _add_remote_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default="", help="Optional local JSON settings file (default: evo-eval.local.json)")
    parser.add_argument("--host", default="", help="Windows SSH host (or EVO_EVAL_HOST)")
    parser.add_argument("--local-windows", action="store_true", help="Run directly on local Windows host without SSH")
    parser.add_argument("--win-python", default="", help="Windows python executable (or EVO_EVAL_WIN_PYTHON)")
    parser.add_argument("--win-work-root", default="", help="Windows workspace root (or EVO_EVAL_WIN_WORK_ROOT)")
    parser.add_argument("--archive-root", default="", help="Frozen datasets root (or EVO_EVAL_ARCHIVE_ROOT)")


def _add_local_target_args(parser: argparse.ArgumentParser, p: str) -> None:
    parser.add_argument(f"--{p}", required=True, help=f"Local {p} Evo source repository directory (must contain code/hud.py and config/)")
    parser.add_argument(f"--{p}-label", default="", help=f"Display label for {p}")
    parser.add_argument(f"--{p}-model-dir", default="", help=f"Optional local CRNN model directory for {p}")
    parser.add_argument(f"--{p}-crnn-mode", default="auto", choices=("auto", "live", "crnn_fusion", "crnn_only"))
    parser.add_argument(f"--{p}-crnn-variant", default="", help=f"EVO_CRNN_VARIANT for {p}")
    parser.add_argument(f"--{p}-env", action="append", default=[], help=f"Extra KEY=VALUE env var for {p} (repeatable)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evo-eval", description="Version-agnostic two-version Evo recognition & latency comparator.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ver = sub.add_parser("verify-dataset", help="Verify staged frozen dataset layout, images, and .stage_ready.json SHA-256 (Layer 1).")
    p_ver.add_argument("--stage", required=True, help="Path to staged frozen dataset root directory")
    p_ver.add_argument("--suites", default=",".join(ALL_SUITES), help="Comma-separated suites: nonsummary,summary,latency")
    p_ver.add_argument("--skip-image-hash", action="store_true", help="Skip image byte SHA-256 check (still checks existence, count, and GT SHA-256)")

    p_loc = sub.add_parser("local-compare", help="Run pure local two-version comparison without SSH or local_ops (Layer 1).")
    _add_local_target_args(p_loc, "base")
    _add_local_target_args(p_loc, "cand")
    p_loc.add_argument("--stage", required=True, help="Path to local staged frozen dataset root directory")
    p_loc.add_argument("--out", required=True, help="Output directory for raw outputs and diff artifacts")
    p_loc.add_argument("--suites", default=",".join(ALL_SUITES), help="Comma-separated suites: nonsummary,summary,latency")
    p_loc.add_argument("--rounds", type=int, default=6, help="Alternating latency rounds (>= 1, default: 6)")
    p_loc.add_argument("--latency-suites", default="", help="Optional comma-separated subset of latency suites")
    p_loc.add_argument("--max-nonsummary-frames", type=int, default=0, help="Cap non-summary frames per split (0 = full)")
    p_loc.add_argument("--max-summary-frames", type=int, default=0, help="Cap summary V3 frames (0 = full)")
    p_loc.add_argument("--summary-dataset-version", default=DEFAULT_SUMMARY_DATASET_VERSION)
    p_loc.add_argument("--with-crnn-only", action="store_true", help="Also run a 2nd nonsummary pass in crnn_only mode into <out>/ablation_crnn_only")
    p_loc.add_argument("--python", default=sys.executable, help="Python executable for running worker subprocesses (default: sys.executable)")
    p_loc.add_argument("--dry-run", action="store_true", help="Validate repos and dataset layout, then print redacted plan without executing workers")

    p_cmp = sub.add_parser("compare", help="Run end-to-end comparison between two Evo versions (Layer 2).")
    _add_target_args(p_cmp, "base")
    _add_target_args(p_cmp, "cand")
    _add_remote_args(p_cmp)
    p_cmp.add_argument("--suites", default=",".join(ALL_SUITES), help="Comma-separated suites: nonsummary,summary,latency")
    p_cmp.add_argument("--artifact-root", default="", help="Artifact/cache root (or EVO_EVAL_ARTIFACT_ROOT)")
    p_cmp.add_argument("--innounp-zip", default="", help="Optional local innounp .zip path (or EVO_EVAL_INNOUNP_ZIP)")
    p_cmp.add_argument("--out", default="", help="Output directory (defaults under artifact-root/runs/<run_id>)")
    p_cmp.add_argument("--rounds", type=int, default=6, help="Alternating latency rounds (>= 1, default: 6)")
    p_cmp.add_argument("--latency-suites", default="", help="Optional comma-separated subset of latency suites")
    p_cmp.add_argument("--max-nonsummary-frames", type=int, default=0, help="Cap non-summary frames per split (0 = full)")
    p_cmp.add_argument("--max-summary-frames", type=int, default=0, help="Cap summary V3 frames (0 = full)")
    p_cmp.add_argument("--summary-dataset-version", default=DEFAULT_SUMMARY_DATASET_VERSION)
    p_cmp.add_argument("--with-crnn-only", action="store_true", help="Also run a 2nd nonsummary pass in crnn_only mode into <out>/ablation_crnn_only")
    p_cmp.add_argument("--no-cache", action="store_true", help="Ignore cached accuracy outputs and re-run both versions")
    p_cmp.add_argument("--skip-visuals", action="store_true", help="Skip montage image & HTML generation")
    p_cmp.add_argument("--allow-full-frame", action="store_true", help="Allow full uncropped frames in montages (off by default)")
    p_cmp.add_argument("--copy-html-to", default="", help="Optional extra folder to copy generated HTML + montage JPGs")
    p_cmp.add_argument("--dry-run", action="store_true", help="Validate inputs and print redacted plan without running Windows jobs")

    p_ana = sub.add_parser("analyze", help="Compute diff CSVs, JSON/Markdown, and optional HTML from existing raw outputs.")
    p_ana.add_argument("--config", default="")
    p_ana.add_argument("--base-label", default="base")
    p_ana.add_argument("--cand-label", default="cand")
    p_ana.add_argument("--base-nonsummary", default="")
    p_ana.add_argument("--cand-nonsummary", default="")
    p_ana.add_argument("--base-summary", default="")
    p_ana.add_argument("--cand-summary", default="")
    p_ana.add_argument("--legacy", action="store_true", help="Use local_ops.legacy_compat loaders for historical raw archives")
    p_ana.add_argument("--base-sub-key", default="", help="Historical combined-arm sub_key for base (implies legacy loader)")
    p_ana.add_argument("--cand-sub-key", default="", help="Historical combined-arm sub_key for cand (implies legacy loader)")
    p_ana.add_argument("--base-summary-csv", default="", help="Historical base summary CSV filename inside --base-summary (requires --legacy)")
    p_ana.add_argument("--cand-summary-csv", default="", help="Historical cand summary CSV filename inside --cand-summary (requires --legacy)")
    p_ana.add_argument("--base-summary-json", default="", help="Historical base summary JSON filename inside --base-summary (requires --legacy)")
    p_ana.add_argument("--cand-summary-json", default="", help="Historical cand summary JSON filename inside --cand-summary (requires --legacy)")
    p_ana.add_argument("--latency", default="")
    p_ana.add_argument("--cand-latency", default="")
    p_ana.add_argument("--latency-base-key", default="base")
    p_ana.add_argument("--latency-cand-key", default="cand")
    p_ana.add_argument("--archive-root", default="")
    p_ana.add_argument("--summary-dataset-version", default=DEFAULT_SUMMARY_DATASET_VERSION)
    p_ana.add_argument("--config-dir", default="")
    p_ana.add_argument("--out", required=True)
    p_ana.add_argument("--skip-visuals", action="store_true")
    p_ana.add_argument("--allow-full-frame", action="store_true")
    p_ana.add_argument("--copy-html-to", default="")

    p_stg = sub.add_parser("stage-datasets", help="Idempotently stage frozen datasets to Windows (Layer 2).")
    _add_remote_args(p_stg)
    p_stg.add_argument("--suites", default=",".join(ALL_SUITES))

    p_rp = sub.add_parser("render-plain", help="Render deterministic plain-Chinese HTML evaluation report (Layer 2).")
    p_rp.add_argument("--print-schema", action="store_true", help="Print PLAIN_REPORT_SCHEMA JSON and exit 0")
    p_rp.add_argument("--spec", default="", help="Path to JSON report spec file")
    p_rp.add_argument("--out", default="", help="Output directory for rendered HTML and crop images")
    p_rp.add_argument("--scratch-dir", default="", help="Optional secondary output directory (e.g. chat scratch dir)")
    p_rp.add_argument("--no-jargon-check", action="store_true", help="Disable plain-Chinese jargon linter check")
    return parser


def _require_archive_root(raw_root: str) -> DatasetPaths:
    if not raw_root:
        raise ValueError("Archive root required: pass --archive-root or set archive_root / EVO_EVAL_ARCHIVE_ROOT.")
    return DatasetPaths.from_archive_root(Path(raw_root))


def _validate_local_evo_source(raw_path: str, role: str) -> Path:
    p = Path(raw_path).expanduser().resolve()
    if not p.is_dir():
        raise ValueError(f"--{role} directory does not exist: {p}")
    if not ((p / "code" / "hud.py").is_file() and (p / "config").is_dir()):
        raise ValueError(
            f"--{role} ({p}) is not a valid Evo source repository: expected both code/hud.py and config/."
        )
    return p


def _cmd_verify_dataset(args: argparse.Namespace) -> int:
    suites = _resolve_suites(args.suites)
    report = verify_stage_dataset(
        Path(args.stage),
        suites,
        skip_image_hash=bool(args.skip_image_hash),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


def _run_local_worker(py_exe: str, worker_script: Path, argv: list[str], *, label: str) -> None:
    if not worker_script.is_file():
        raise FileNotFoundError(f"Missing sibling worker script: {worker_script}")
    child_env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    proc = subprocess.run([py_exe, "-u", str(worker_script), *argv], env=child_env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Local worker {worker_script.name} ({label}) failed with exit code {proc.returncode}")


def _cmd_local_compare(args: argparse.Namespace) -> int:
    suites = _resolve_suites(args.suites)
    _validate_compare_limits(args)

    base_dir = _validate_local_evo_source(args.base, "base")
    cand_dir = _validate_local_evo_source(args.cand, "cand")
    base_model_dir = Path(args.base_model_dir).expanduser().resolve() if args.base_model_dir else None
    cand_model_dir = Path(args.cand_model_dir).expanduser().resolve() if args.cand_model_dir else None
    if base_model_dir is not None and not base_model_dir.is_dir():
        raise ValueError(f"--base-model-dir does not exist: {base_model_dir}")
    if cand_model_dir is not None and not cand_model_dir.is_dir():
        raise ValueError(f"--cand-model-dir does not exist: {cand_model_dir}")

    base_env = _parse_kv_pairs(args.base_env)
    cand_env = _parse_kv_pairs(args.cand_env)
    base_label = args.base_label.strip() or base_dir.name or "base"
    cand_label = args.cand_label.strip() or cand_dir.name or "cand"
    lat_suites = [s.strip() for s in str(args.latency_suites).split(",") if s.strip()]
    py_exe = str(args.python or sys.executable)

    stage_dir = Path(args.stage).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    verify_suites: tuple[SuiteName, ...] = (
        tuple(dict.fromkeys((*suites, "nonsummary"))) if args.with_crnn_only else suites
    )
    ds_check = verify_stage_dataset(stage_dir, verify_suites, skip_image_hash=True)
    if not ds_check["ok"]:
        details = "; ".join([*ds_check["errors"], *(json.dumps(m, ensure_ascii=False) for m in ds_check["mismatches"])])
        raise ValueError(f"Invalid --stage dataset layout ({stage_dir}): {details}")

    plan = {
        "schema_version": RAW_SCHEMA_VERSION,
        "mode": "local-compare",
        "suites": list(suites),
        "with_crnn_only": bool(args.with_crnn_only),
        "python": py_exe,
        "stage": str(stage_dir),
        "out_dir": str(out_dir),
        "rounds": int(args.rounds),
        "latency_suites": lat_suites,
        "max_nonsummary_frames": int(args.max_nonsummary_frames),
        "max_summary_frames": int(args.max_summary_frames),
        "base": {
            "label": base_label,
            "path": str(base_dir),
            "model_dir": str(base_model_dir) if base_model_dir else "",
            "crnn_mode": args.base_crnn_mode,
            "crnn_variant": args.base_crnn_variant,
            "extra_env": redact_env(base_env),
        },
        "cand": {
            "label": cand_label,
            "path": str(cand_dir),
            "model_dir": str(cand_model_dir) if cand_model_dir else "",
            "crnn_mode": args.cand_crnn_mode,
            "crnn_variant": args.cand_crnn_variant,
            "extra_env": redact_env(cand_env),
        },
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    require_external_mount(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs_dir = out_dir / "specs"
    specs_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")

    worker_dir = Path(__file__).resolve().parent / "win_worker"
    arms = (
        ("base", base_label, base_dir, base_model_dir, args.base_crnn_mode, args.base_crnn_variant, base_env),
        ("cand", cand_label, cand_dir, cand_model_dir, args.cand_crnn_mode, args.cand_crnn_variant, cand_env),
    )

    def _write_spec_file(filename: str, payload: dict[str, Any]) -> Path:
        sp = specs_dir / filename
        sp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return sp

    env_spec_files: dict[str, Path] = {}
    for role, _lbl, _dir, _mdir, _cmode, _cvar, env_map in arms:
        if env_map:
            env_spec_files[role] = _write_spec_file(f"{role}_extra_env.json", env_map)

    def _worker_common_argv(
        role: str,
        label: str,
        target_dir: Path,
        model_dir: Path | None,
        crnn_mode: str,
        crnn_variant: str,
        dest_dir: Path,
        max_frames: int,
    ) -> list[str]:
        argv = [
            "--label", label,
            "--load-mode", "source_dir",
            "--target-root", str(target_dir),
            "--stage", str(stage_dir),
            "--out", str(dest_dir),
            "--crnn-mode", crnn_mode,
            "--max-frames", str(max_frames),
        ]
        if crnn_variant:
            argv.extend(["--crnn-variant", crnn_variant])
        if model_dir is not None:
            argv.extend(["--model-dir", str(model_dir)])
        if role in env_spec_files:
            argv.extend(["--extra-env-json", f"@{env_spec_files[role]}"])
        return argv

    from evo_eval.scoring import (
        compare_two_versions,
        load_latency_results,
        load_nonsummary_arm,
        load_summary_arm,
        write_diff_artifacts,
    )

    ns_dirs: dict[str, Path] = {}
    sum_dirs: dict[str, Path] = {}
    lat_dir: Path | None = None

    if "nonsummary" in suites:
        for role, label, tdir, mdir, cmode, cvar, _env in arms:
            dest = out_dir / "raw" / "nonsummary" / role
            _run_local_worker(
                py_exe,
                worker_dir / "run_nonsummary.py",
                _worker_common_argv(role, label, tdir, mdir, cmode, cvar, dest, int(args.max_nonsummary_frames)),
                label=f"{role}/nonsummary",
            )
            ns_dirs[role] = dest

    if "summary" in suites:
        for role, label, tdir, mdir, cmode, cvar, _env in arms:
            dest = out_dir / "raw" / "summary" / role
            _run_local_worker(
                py_exe,
                worker_dir / "run_summary.py",
                _worker_common_argv(role, label, tdir, mdir, cmode, cvar, dest, int(args.max_summary_frames)),
                label=f"{role}/summary",
            )
            sum_dirs[role] = dest

    if "latency" in suites:
        lat_dir = out_dir / "raw" / "latency"
        lat_spec_files: dict[str, Path] = {}
        for role, label, tdir, mdir, cmode, cvar, env_map in arms:
            lat_spec_files[role] = _write_spec_file(
                f"latency_{role}_spec.json",
                {
                    "label": label,
                    "load_mode": "source_dir",
                    "target_root": str(tdir),
                    "crnn_mode": cmode,
                    "crnn_variant": cvar,
                    "model_dir": str(mdir) if mdir else "",
                    "extra_env": env_map,
                },
            )
        lat_argv = [
            "--base-spec-json", f"@{lat_spec_files['base']}",
            "--cand-spec-json", f"@{lat_spec_files['cand']}",
            "--stage", str(stage_dir),
            "--out", str(lat_dir),
            "--rounds", str(int(args.rounds)),
            "--max-summary-frames", str(int(args.max_summary_frames)),
        ]
        if lat_suites:
            lat_argv.extend(["--suites", ",".join(lat_suites)])
        _run_local_worker(py_exe, worker_dir / "run_latency.py", lat_argv, label="latency")

    datasets = DatasetPaths.from_archive_root(stage_dir)
    base_ns = load_nonsummary_arm(ns_dirs["base"]) if "base" in ns_dirs else None
    cand_ns = load_nonsummary_arm(ns_dirs["cand"]) if "cand" in ns_dirs else None
    base_sum = load_summary_arm(sum_dirs["base"]) if "base" in sum_dirs else None
    cand_sum = load_summary_arm(sum_dirs["cand"]) if "cand" in sum_dirs else None
    lat_data = load_latency_results(lat_dir / "latency_results.json") if lat_dir is not None else None

    analysis = compare_two_versions(
        base_label=base_label,
        cand_label=cand_label,
        base_nonsummary=base_ns,
        cand_nonsummary=cand_ns,
        nonsummary_gt_dir=datasets.nonsummary_frozen_dir if (base_ns and cand_ns) else None,
        base_summary=base_sum,
        cand_summary=cand_sum,
        summary_gt_path=datasets.summary_gt if (base_sum and cand_sum) else None,
        summary_dataset_version=args.summary_dataset_version,
        latency_data=lat_data,
        latency_base_key="base",
        latency_cand_key="cand",
    )
    written = write_diff_artifacts(analysis, out_dir)

    ablation_summary: dict[str, Any] | None = None
    if args.with_crnn_only:
        ablation_dir = out_dir / "ablation_crnn_only"
        ab_ns_dirs: dict[str, Path] = {}
        for role, label, tdir, mdir, _cmode, cvar, _env in arms:
            dest = ablation_dir / "raw" / "nonsummary" / role
            _run_local_worker(
                py_exe,
                worker_dir / "run_nonsummary.py",
                _worker_common_argv(role, label, tdir, mdir, "crnn_only", cvar, dest, int(args.max_nonsummary_frames)),
                label=f"{role}/nonsummary(crnn_only)",
            )
            ab_ns_dirs[role] = dest
        ab_analysis = compare_two_versions(
            base_label=base_label,
            cand_label=cand_label,
            base_nonsummary=load_nonsummary_arm(ab_ns_dirs["base"]),
            cand_nonsummary=load_nonsummary_arm(ab_ns_dirs["cand"]),
            nonsummary_gt_dir=datasets.nonsummary_frozen_dir,
        )
        ab_written = write_diff_artifacts(ab_analysis, ablation_dir)
        ablation_summary = {
            "out_dir": str(ablation_dir),
            "verdict": (ab_analysis.get("verdict") or {}).get("status"),
            "artifacts": {k: str(v) for k, v in ab_written.items()},
        }

    result: dict[str, Any] = {
        "mode": "local-compare",
        "out_dir": str(out_dir),
        "base": plan["base"],
        "cand": plan["cand"],
        "verdict": (analysis.get("verdict") or {}).get("status"),
        "parity_status": (analysis.get("runtime_parity") or {}).get("status"),
        "artifacts": {k: str(v) for k, v in written.items()},
    }
    if ablation_summary is not None:
        result["ablation_crnn_only"] = ablation_summary
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


def _cmd_stage_datasets(args: argparse.Namespace) -> int:
    _require_local_ops("`stage-datasets`")
    from evo_eval.local_ops.transport import WindowsExecutor

    settings = _load_settings(args.config)
    suites = _resolve_suites(args.suites)
    datasets = _require_archive_root(args.archive_root or settings.archive_root)
    datasets.validate(suites)
    exe = WindowsExecutor(
        host=args.host or settings.win_host,
        local_windows=bool(args.local_windows),
        win_python=args.win_python or settings.win_python or "python",
        win_work_root=args.win_work_root or settings.win_work_root,
    )
    win_stage = exe.stage_datasets(datasets, suites)
    print(json.dumps({"staged": True, "win_stage": win_stage, "suites": list(suites)}, ensure_ascii=False, indent=2))
    return 0


def _cmd_render_plain(args: argparse.Namespace) -> int:
    _require_local_ops("`render-plain`")
    from evo_eval.local_ops.plain_report import PLAIN_REPORT_SCHEMA, render_plain_report

    if args.print_schema:
        print(json.dumps(PLAIN_REPORT_SCHEMA, ensure_ascii=False, indent=2))
        return 0
    if not args.spec or not args.out:
        raise ValueError("`render-plain` requires --spec <PATH> and --out <DIR> (or pass --print-schema).")
    spec_path = Path(args.spec).expanduser()
    if not spec_path.is_file():
        raise FileNotFoundError(f"Plain report spec file not found: {spec_path}")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict):
        raise ValueError(f"Expected JSON object in plain report spec: {spec_path}")
    out_dir = require_external_mount(Path(args.out).expanduser())
    scratch_dir = require_external_mount(Path(args.scratch_dir).expanduser()) if args.scratch_dir else None
    result = render_plain_report(
        spec,
        out_dir=out_dir,
        scratch_dir=scratch_dir,
        check_jargon=not bool(args.no_jargon_check),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    from evo_eval.scoring import compare_two_versions, load_latency_results, load_nonsummary_arm, load_summary_arm, write_diff_artifacts

    legacy_sum_overrides = (
        args.base_summary_csv,
        args.cand_summary_csv,
        args.base_summary_json,
        args.cand_summary_json,
    )
    if any(legacy_sum_overrides) and not args.legacy:
        raise ValueError(
            "--base-summary-csv, --cand-summary-csv, --base-summary-json, and --cand-summary-json require --legacy."
        )

    use_legacy_ns_b = bool(args.legacy or args.base_sub_key)
    use_legacy_ns_c = bool(args.legacy or args.cand_sub_key)
    use_legacy_sum = bool(args.legacy)
    if use_legacy_ns_b or use_legacy_ns_c or use_legacy_sum:
        _require_local_ops("legacy archive loaders (`--legacy` / `--*-sub-key`)")
        from evo_eval.local_ops.legacy_compat import load_legacy_nonsummary_arm, load_legacy_summary_arm

    settings = _load_settings(args.config)
    out_dir = require_external_mount(Path(args.out).expanduser())
    out_dir.mkdir(parents=True, exist_ok=True)

    base_ns = (load_legacy_nonsummary_arm(Path(args.base_nonsummary), sub_key=args.base_sub_key) if use_legacy_ns_b else load_nonsummary_arm(Path(args.base_nonsummary))) if args.base_nonsummary else None
    cand_ns = (load_legacy_nonsummary_arm(Path(args.cand_nonsummary), sub_key=args.cand_sub_key) if use_legacy_ns_c else load_nonsummary_arm(Path(args.cand_nonsummary))) if args.cand_nonsummary else None
    base_sum = (
        load_legacy_summary_arm(
            Path(args.base_summary),
            summary_json_name=args.base_summary_json or "summary.json",
            fields_csv_name=args.base_summary_csv or "fields.csv",
        )
        if use_legacy_sum
        else load_summary_arm(Path(args.base_summary))
    ) if args.base_summary else None
    cand_sum = (
        load_legacy_summary_arm(
            Path(args.cand_summary),
            summary_json_name=args.cand_summary_json or "summary.json",
            fields_csv_name=args.cand_summary_csv or "fields.csv",
        )
        if use_legacy_sum
        else load_summary_arm(Path(args.cand_summary))
    ) if args.cand_summary else None
    lat_data = load_latency_results(Path(args.latency)) if args.latency else None
    cand_lat = load_latency_results(Path(args.cand_latency)) if args.cand_latency else None

    raw_archive = args.archive_root or settings.archive_root
    need_gt = bool((base_ns and cand_ns) or (base_sum and cand_sum))
    datasets = _require_archive_root(raw_archive) if need_gt else (DatasetPaths.from_archive_root(Path(raw_archive)) if raw_archive else None)

    analysis = compare_two_versions(
        base_label=args.base_label, cand_label=args.cand_label,
        base_nonsummary=base_ns, cand_nonsummary=cand_ns,
        nonsummary_gt_dir=datasets.nonsummary_frozen_dir if (datasets and base_ns and cand_ns) else None,
        base_summary=base_sum, cand_summary=cand_sum,
        summary_gt_path=datasets.summary_gt if (datasets and base_sum and cand_sum) else None,
        summary_dataset_version=args.summary_dataset_version,
        latency_data=lat_data, cand_latency_data=cand_lat,
        latency_base_key=args.latency_base_key, latency_cand_key=args.latency_cand_key,
        config_dir=Path(args.config_dir) if args.config_dir else None,
    )
    written = write_diff_artifacts(analysis, out_dir)
    visual_meta = _maybe_build_visuals(args, analysis, out_dir, datasets)
    print(json.dumps({"out_dir": str(out_dir), "artifacts": {k: str(v) for k, v in written.items()}, "visual_report": visual_meta}, ensure_ascii=False, indent=2, default=str))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    _require_local_ops("`compare` (SSH/remote Windows orchestration)")
    from evo_eval.local_ops.targets import parse_target_spec

    settings = _load_settings(args.config)
    suites = _resolve_suites(args.suites)
    _validate_compare_limits(args)
    base_spec = parse_target_spec(_target_input_from_args(args, "base"), default_label="base", local_windows=bool(args.local_windows))
    cand_spec = parse_target_spec(_target_input_from_args(args, "cand"), default_label="cand", local_windows=bool(args.local_windows))

    host = args.host or settings.win_host
    win_python = args.win_python or settings.win_python or "python"
    win_work_root = args.win_work_root or settings.win_work_root
    raw_archive = args.archive_root or settings.archive_root
    raw_artifact = args.artifact_root or settings.artifact_root
    innounp_zip = args.innounp_zip or settings.innounp_zip

    run_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}-{_slugify(base_spec.label)}-vs-{_slugify(cand_spec.label)}"
    if args.out:
        out_dir = Path(args.out).expanduser()
    elif raw_artifact:
        out_dir = Path(raw_artifact).expanduser() / "runs" / run_id
    elif args.dry_run:
        out_dir = Path("runs") / run_id
    else:
        raise ValueError("Output directory required: pass --out or set artifact_root / EVO_EVAL_ARTIFACT_ROOT.")

    plan = {
        "schema_version": RAW_SCHEMA_VERSION, "run_id": run_id, "suites": list(suites),
        "with_crnn_only": bool(args.with_crnn_only),
        "host": "local-windows" if args.local_windows else host, "out_dir": str(out_dir),
        "use_cache": not args.no_cache, "rounds": int(args.rounds),
        "max_nonsummary_frames": int(args.max_nonsummary_frames), "max_summary_frames": int(args.max_summary_frames),
        "base": _redacted_dict(base_spec), "cand": _redacted_dict(cand_spec),
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    stage_suites: tuple[SuiteName, ...] = (
        tuple(dict.fromkeys((*suites, "nonsummary"))) if args.with_crnn_only else suites
    )
    datasets = _require_archive_root(raw_archive)
    datasets.validate(stage_suites)
    require_external_mount(out_dir)
    cache_root = require_external_mount(Path(raw_artifact).expanduser()) / "cache" if raw_artifact else require_external_mount(out_dir.parent / "cache")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")

    from evo_eval.local_ops.transport import WindowsExecutor, compute_dataset_manifest, compute_worker_bundle_sha256
    from evo_eval.scoring import compare_two_versions, load_latency_results, load_nonsummary_arm, load_summary_arm, write_diff_artifacts

    exe = WindowsExecutor(host=host, local_windows=bool(args.local_windows), win_python=win_python, win_work_root=win_work_root, innounp_zip=innounp_zip or None)
    worker_sha = compute_worker_bundle_sha256()

    print(f"[1/6] Staging datasets & syncing workers to {plan['host']} ...", flush=True)
    local_mf = compute_dataset_manifest(datasets, stage_suites)
    exe.stage_datasets(datasets, stage_suites, local_manifest=local_mf)
    exe.sync_workers()

    print(f"[2/6] Preparing targets: base={base_spec.label} ({base_spec.kind}), cand={cand_spec.label} ({cand_spec.kind}) ...", flush=True)
    prep_base, prep_cand = exe.prepare_target(base_spec, cache_root), exe.prepare_target(cand_spec, cache_root)
    (out_dir / "prepared_targets.json").write_text(json.dumps({"base": _redacted_dict(prep_base), "cand": _redacted_dict(prep_cand)}, indent=2, ensure_ascii=False), encoding="utf-8")

    ds_hashes = {k: hashlib.sha256(json.dumps(v, sort_keys=True).encode("utf-8")).hexdigest()[:12] for k, v in local_mf.items()}
    ns_dirs: dict[str, Path] = {}
    sum_dirs: dict[str, Path] = {}
    raw_lat_dir: Path | None = None

    if "nonsummary" in suites:
        print("[3/6] Running non-summary evaluation ...", flush=True)
        ns_dirs = _run_cached_suite(
            suite="nonsummary", required_files=("runtime.json", "main.jsonl", "other.jsonl", "xp.jsonl"),
            targets=(("base", prep_base), ("cand", prep_cand)), ds_hash=ds_hashes.get("nonsummary", "none"),
            max_frames=int(args.max_nonsummary_frames), worker_sha=worker_sha, win_python=win_python,
            cache_root=cache_root, out_dir=out_dir, use_cache=not args.no_cache,
            run_fn=lambda p, d: exe.run_nonsummary(p, run_id, out_dir=d, max_frames=int(args.max_nonsummary_frames)),
        )
    if "summary" in suites:
        print("[4/6] Running Summary V3 evaluation ...", flush=True)
        sum_dirs = _run_cached_suite(
            suite="summary", required_files=("runtime.json", "summary.json", "fields.csv"),
            targets=(("base", prep_base), ("cand", prep_cand)), ds_hash=ds_hashes.get("summary", "none"),
            max_frames=int(args.max_summary_frames), worker_sha=worker_sha, win_python=win_python,
            cache_root=cache_root, out_dir=out_dir, use_cache=not args.no_cache,
            run_fn=lambda p, d: exe.run_summary(p, run_id, out_dir=d, max_frames=int(args.max_summary_frames)),
        )
    if "latency" in suites:
        print(f"[5/6] Running alternating latency benchmark ({args.rounds} rounds) ...", flush=True)
        lat_suites = [s.strip() for s in str(args.latency_suites).split(",") if s.strip()] or None
        raw_lat_dir = exe.run_latency(prep_base, prep_cand, run_id, out_dir=out_dir / "raw" / "latency", rounds=int(args.rounds), suites=lat_suites, max_summary_frames=int(args.max_summary_frames))

    print("[6/6] Computing diffs, CSVs, and visual HTML report ...", flush=True)
    base_ns, cand_ns = (load_nonsummary_arm(ns_dirs["base"]) if "base" in ns_dirs else None), (load_nonsummary_arm(ns_dirs["cand"]) if "cand" in ns_dirs else None)
    base_sum, cand_sum = (load_summary_arm(sum_dirs["base"]) if "base" in sum_dirs else None), (load_summary_arm(sum_dirs["cand"]) if "cand" in sum_dirs else None)
    lat_data = load_latency_results(raw_lat_dir / "latency_results.json") if raw_lat_dir else None

    analysis = compare_two_versions(
        base_label=prep_base.label, cand_label=prep_cand.label,
        base_nonsummary=base_ns, cand_nonsummary=cand_ns,
        nonsummary_gt_dir=datasets.nonsummary_frozen_dir if (base_ns and cand_ns) else None,
        base_summary=base_sum, cand_summary=cand_sum,
        summary_gt_path=datasets.summary_gt if (base_sum and cand_sum) else None,
        summary_dataset_version=args.summary_dataset_version,
        latency_data=lat_data, latency_base_key="base", latency_cand_key="cand",
    )
    written = write_diff_artifacts(analysis, out_dir)
    visual_meta = _maybe_build_visuals(args, analysis, out_dir, datasets)

    ablation_summary: dict[str, Any] | None = None
    if args.with_crnn_only:
        print("[ablation] Running crnn_only non-summary pass ...", flush=True)
        ablation_dir = out_dir / "ablation_crnn_only"
        prep_base_co = _with_crnn_mode(prep_base, "crnn_only")
        prep_cand_co = _with_crnn_mode(prep_cand, "crnn_only")
        ab_run_id = f"{run_id}-crnn-only"
        ab_ns_dirs = _run_cached_suite(
            suite="nonsummary", required_files=("runtime.json", "main.jsonl", "other.jsonl", "xp.jsonl"),
            targets=(("base", prep_base_co), ("cand", prep_cand_co)), ds_hash=ds_hashes.get("nonsummary", "none"),
            max_frames=int(args.max_nonsummary_frames), worker_sha=worker_sha, win_python=win_python,
            cache_root=cache_root, out_dir=ablation_dir, use_cache=not args.no_cache,
            run_fn=lambda p, d: exe.run_nonsummary(p, ab_run_id, out_dir=d, max_frames=int(args.max_nonsummary_frames)),
        )
        ab_analysis = compare_two_versions(
            base_label=prep_base.label, cand_label=prep_cand.label,
            base_nonsummary=load_nonsummary_arm(ab_ns_dirs["base"]),
            cand_nonsummary=load_nonsummary_arm(ab_ns_dirs["cand"]),
            nonsummary_gt_dir=datasets.nonsummary_frozen_dir,
        )
        ab_written = write_diff_artifacts(ab_analysis, ablation_dir)
        ablation_summary = {
            "out_dir": str(ablation_dir),
            "verdict": (ab_analysis.get("verdict") or {}).get("status"),
            "artifacts": {k: str(v) for k, v in ab_written.items()},
        }

    out_payload: dict[str, Any] = {
        "run_id": run_id,
        "out_dir": str(out_dir),
        "base": _redacted_dict(prep_base),
        "cand": _redacted_dict(prep_cand),
        "verdict": (analysis.get("verdict") or {}).get("status"),
        "parity_status": (analysis.get("runtime_parity") or {}).get("status"),
        "artifacts": {k: str(v) for k, v in written.items()},
        "visual_report": visual_meta,
    }
    if ablation_summary is not None:
        out_payload["ablation_crnn_only"] = ablation_summary
    print(json.dumps(out_payload, ensure_ascii=False, indent=2, default=str))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "verify-dataset":
        return _cmd_verify_dataset(args)
    if args.command == "local-compare":
        return _cmd_local_compare(args)
    if args.command == "stage-datasets":
        return _cmd_stage_datasets(args)
    if args.command == "render-plain":
        return _cmd_render_plain(args)
    if args.command == "analyze":
        return _cmd_analyze(args)
    if args.command == "compare":
        return _cmd_compare(args)
    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
