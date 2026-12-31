"""Command-line entrypoint for version-agnostic two-version Evo evaluation.

Core module (Layer 1): stdlib + `evo_eval.models` only at import time. Local SSH
transport, target parsing, legacy loaders, and visual reporting are imported lazily
so clean `python + numpy` environments run `analyze --skip-visuals` and `--dry-run`.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
from types import SimpleNamespace
from typing import Any

from evo_eval.models import (
    ALL_SUITES,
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


def _load_settings(config_path: str = "") -> Any:
    try:
        from evo_eval.local_ops.config import load_local_settings
    except ModuleNotFoundError:
        return SimpleNamespace(
            win_host="",
            win_python="python",
            win_work_root="",
            archive_root="",
            artifact_root="",
            innounp_zip="",
        )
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


def _copy_dir_atomic(src: Path, dst: Path, meta: dict[str, Any]) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}.{secrets.token_hex(2)}")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(src, tmp)
    (tmp / ".cache_ready.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.rmtree(dst, ignore_errors=True)
    tmp.rename(dst)
    return dst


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evo-eval", description="Version-agnostic two-version Evo recognition & latency comparator.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_cmp = sub.add_parser("compare", help="Run end-to-end comparison between two Evo versions.")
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

    p_stg = sub.add_parser("stage-datasets", help="Idempotently stage frozen datasets to Windows.")
    _add_remote_args(p_stg)
    p_stg.add_argument("--suites", default=",".join(ALL_SUITES))
    return parser


def _require_archive_root(raw_root: str) -> DatasetPaths:
    if not raw_root:
        raise ValueError("Archive root required: pass --archive-root or set archive_root / EVO_EVAL_ARCHIVE_ROOT.")
    return DatasetPaths.from_archive_root(Path(raw_root))


def _cmd_stage_datasets(args: argparse.Namespace) -> int:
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


def _cmd_analyze(args: argparse.Namespace) -> int:
    from evo_eval.scoring import compare_two_versions, load_latency_results, load_nonsummary_arm, load_summary_arm, write_diff_artifacts

    settings = _load_settings(args.config)
    out_dir = require_external_mount(Path(args.out).expanduser())
    out_dir.mkdir(parents=True, exist_ok=True)

    use_legacy_ns_b, use_legacy_ns_c, use_legacy_sum = bool(args.legacy or args.base_sub_key), bool(args.legacy or args.cand_sub_key), bool(args.legacy)
    if use_legacy_ns_b or use_legacy_ns_c or use_legacy_sum:
        from evo_eval.local_ops.legacy_compat import load_legacy_nonsummary_arm, load_legacy_summary_arm

    base_ns = (load_legacy_nonsummary_arm(Path(args.base_nonsummary), sub_key=args.base_sub_key) if use_legacy_ns_b else load_nonsummary_arm(Path(args.base_nonsummary))) if args.base_nonsummary else None
    cand_ns = (load_legacy_nonsummary_arm(Path(args.cand_nonsummary), sub_key=args.cand_sub_key) if use_legacy_ns_c else load_nonsummary_arm(Path(args.cand_nonsummary))) if args.cand_nonsummary else None
    base_sum = (load_legacy_summary_arm(Path(args.base_summary)) if use_legacy_sum else load_summary_arm(Path(args.base_summary))) if args.base_summary else None
    cand_sum = (load_legacy_summary_arm(Path(args.cand_summary)) if use_legacy_sum else load_summary_arm(Path(args.cand_summary))) if args.cand_summary else None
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
    from evo_eval.local_ops.targets import parse_target_spec

    settings = _load_settings(args.config)
    suites = _resolve_suites(args.suites)
    _validate_compare_limits(args)
    base_spec = parse_target_spec(_target_input_from_args(args, "base"), default_label="base")
    cand_spec = parse_target_spec(_target_input_from_args(args, "cand"), default_label="cand")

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
        "host": "local-windows" if args.local_windows else host, "out_dir": str(out_dir),
        "use_cache": not args.no_cache, "rounds": int(args.rounds),
        "max_nonsummary_frames": int(args.max_nonsummary_frames), "max_summary_frames": int(args.max_summary_frames),
        "base": _redacted_dict(base_spec), "cand": _redacted_dict(cand_spec),
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    datasets = _require_archive_root(raw_archive)
    datasets.validate(suites)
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
    exe.stage_datasets(datasets, suites)
    exe.sync_workers()

    print(f"[2/6] Preparing targets: base={base_spec.label} ({base_spec.kind}), cand={cand_spec.label} ({cand_spec.kind}) ...", flush=True)
    prep_base, prep_cand = exe.prepare_target(base_spec, cache_root), exe.prepare_target(cand_spec, cache_root)
    (out_dir / "prepared_targets.json").write_text(json.dumps({"base": _redacted_dict(prep_base), "cand": _redacted_dict(prep_cand)}, indent=2, ensure_ascii=False), encoding="utf-8")

    ds_hashes = {k: hashlib.sha256(json.dumps(v, sort_keys=True).encode("utf-8")).hexdigest()[:12] for k, v in compute_dataset_manifest(datasets, suites).items()}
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
    print(
        json.dumps(
            {"run_id": run_id, "out_dir": str(out_dir), "base": _redacted_dict(prep_base), "cand": _redacted_dict(prep_cand),
             "verdict": (analysis.get("verdict") or {}).get("status"), "parity_status": (analysis.get("runtime_parity") or {}).get("status"),
             "artifacts": {k: str(v) for k, v in written.items()}, "visual_report": visual_meta},
            ensure_ascii=False, indent=2, default=str,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "stage-datasets":
        return _cmd_stage_datasets(args)
    if args.command == "analyze":
        return _cmd_analyze(args)
    if args.command == "compare":
        return _cmd_compare(args)
    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
