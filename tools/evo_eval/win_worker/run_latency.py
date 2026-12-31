"""Alternating two-worker latency benchmark driver for Windows.

Spawns persistent warmed-up `latency_worker.py` subprocesses for `base` and `cand`,
runs round 0 warmup (asserting zero errors), then runs `rounds` alternating passes
(`[base, cand]`, `[cand, base]`, ...) and writes raw `latency_results.json` and
`latency_rounds.csv`. Latency comparison and interpretability live in `evo_eval.scoring`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import queue
import subprocess
import sys
import threading
from typing import Any
import uuid

try:
    from evo_eval.win_worker import adapter
except ModuleNotFoundError as _exc:
    if _exc.name not in ("evo_eval", "evo_eval.win_worker"):
        raise
    _WORKER_DIR = str(Path(__file__).resolve().parent)
    if _WORKER_DIR not in sys.path:
        sys.path.insert(0, _WORKER_DIR)
    import adapter

DEFAULT_SUITES: tuple[str, ...] = (
    "main_hud_fixed", "main_hud_auto", "main_e2e_auto",
    "xp_56_auto", "xp_56_fixed", "xp_56_prod_fixed",
    "summary_300_full", "summary_300_stat17",
)

STARTUP_TIMEOUT_S = 120.0
SUITE_TIMEOUT_S = 900.0
QUIT_TIMEOUT_S = 10.0

_ROUNDS_CSV_FIELDS: tuple[str, ...] = (
    "suite", "arm", "label", "round", "order_pos", "n", "admitted", "errors",
    "p50_ms", "p95_ms", "mean_ms", "rapid_calls", "v2_hits", "v2_fallbacks",
)


def alternating_order(round_idx: int) -> tuple[str, str]:
    """Return alternating `(first, second)` arm order for 1-based round index."""
    return ("base", "cand") if (round_idx % 2 == 1) else ("cand", "base")


def _terminate_process(proc: subprocess.Popen[Any], grace_s: float = 3.0) -> None:
    if proc.poll() is not None:
        return
    for action, wait_s in ((proc.terminate, grace_s), (proc.kill, 5.0)):
        try:
            action()
        except OSError:
            pass
        try:
            proc.wait(timeout=wait_s)
            return
        except subprocess.TimeoutExpired:
            pass


def _readline_with_timeout(proc: subprocess.Popen[str], timeout_s: float) -> str:
    """Read one line from `proc.stdout` with a hard timeout; kills `proc` on timeout."""
    if proc.stdout is None:
        raise RuntimeError("Worker subprocess has no stdout pipe.")
    out_q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)

    def _reader() -> None:
        try:
            out_q.put(("line", proc.stdout.readline()))
        except Exception as exc:
            out_q.put(("err", exc))

    threading.Thread(target=_reader, daemon=True).start()
    try:
        kind, payload = out_q.get(timeout=timeout_s)
    except queue.Empty as exc:
        _terminate_process(proc)
        raise TimeoutError(f"Timed out after {timeout_s:.1f}s waiting for worker pid={proc.pid}; terminated.") from exc
    if kind == "err":
        raise payload
    return str(payload)


def _worker_cmd(
    worker_script: Path, spec: dict[str, Any], *, stage: str, rt_dir: Path, suites_csv: str, max_summary_frames: int
) -> list[str]:
    target_root = spec.get("target_root") or spec.get("win_root")
    if not target_root:
        raise ValueError(f"Worker spec missing target_root/win_root: {spec}")
    cmd = [
        sys.executable, "-u", str(worker_script),
        "--label", str(spec["label"]),
        "--load-mode", str(spec["load_mode"]),
        "--target-root", str(target_root),
        "--stage", stage,
        "--rt-dir", str(rt_dir),
        "--crnn-mode", str(spec.get("crnn_mode") or "auto"),
        "--crnn-variant", str(spec.get("crnn_variant") or ""),
        "--model-dir", str(spec.get("model_dir") or spec.get("win_model_dir") or ""),
        "--suites", suites_csv,
        "--max-summary-frames", str(max_summary_frames),
    ]
    if spec.get("extra_env"):
        cmd.extend(["--extra-env-json", json.dumps(spec["extra_env"], ensure_ascii=False)])
    return cmd


def summarize_arm_rounds(label: str, rounds_data: list[dict[str, Any]], all_ms: list[float]) -> dict[str, Any]:
    r_p50s = [float(x["p50"]) for x in rounds_data if x.get("p50") is not None]
    n_rounds = len(rounds_data)
    admitted_total = sum(int(x.get("admitted", 0)) for x in rounds_data)
    rapid_total = sum(int(x["rapid_calls"]) for x in rounds_data)
    v2_hits_total = sum(int(x["v2_hits"]) for x in rounds_data)
    v2_fb_total = sum(int(x["v2_fallbacks"]) for x in rounds_data)
    return {
        "label": label,
        "n_total": len(all_ms),
        "n_per_round": int(rounds_data[0]["n"]) if rounds_data else 0,
        "rounds": n_rounds,
        "admitted_total": admitted_total,
        "admitted_per_round": round(admitted_total / n_rounds, 3) if n_rounds else 0.0,
        "errors": sum(int(x["errors"]) for x in rounds_data),
        "p50_ms": adapter.percentile(all_ms, 50),
        "p95_ms": adapter.percentile(all_ms, 95),
        "mean_ms": round(sum(all_ms) / len(all_ms), 4) if all_ms else None,
        "round_p50_min": min(r_p50s) if r_p50s else None,
        "round_p50_max": max(r_p50s) if r_p50s else None,
        "round_p50_spread": round(max(r_p50s) - min(r_p50s), 4) if r_p50s else None,
        "rapid_calls_per_round": round(rapid_total / n_rounds, 3) if n_rounds else 0.0,
        "rapid_calls_total": rapid_total,
        "v2_hits_per_round": round(v2_hits_total / n_rounds, 3) if n_rounds else 0.0,
        "v2_fallbacks_per_round": round(v2_fb_total / n_rounds, 3) if n_rounds else 0.0,
        "by_round": rounds_data,
    }


def _worker_env() -> dict[str, str]:
    """Ensure spawned Windows worker uses UTF-8 stdio even on Chinese cp936 consoles."""
    return {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}


def main(argv: list[str] | None = None) -> int:
    for _stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8")
            except Exception:
                pass

    ap = argparse.ArgumentParser(description="Run alternating two-version latency benchmark on Windows.")
    ap.add_argument("--base-spec-json", required=True)
    ap.add_argument("--cand-spec-json", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--suites", default=",".join(DEFAULT_SUITES))
    ap.add_argument("--max-summary-frames", type=int, default=0)
    args = ap.parse_args(argv)

    if args.rounds < 1:
        ap.error("--rounds must be >= 1")
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    if not suites:
        ap.error("--suites must contain at least one suite")

    specs = {"base": adapter.parse_json_or_b64(args.base_spec_json), "cand": adapter.parse_json_or_b64(args.cand_spec_json)}
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    suites_csv = ",".join(suites)
    worker_script = Path(__file__).resolve().parent / "latency_worker.py"
    workers: dict[str, subprocess.Popen[str]] = {}
    runtimes: dict[str, Any] = {}

    def _send(arm_key: str, payload: dict[str, Any], *, timeout_s: float = SUITE_TIMEOUT_S) -> dict[str, Any]:
        proc = workers[arm_key]
        if proc.stdin is None or proc.stdout is None:
            raise RuntimeError(f"Latency worker {arm_key} missing stdin/stdout pipe.")
        proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        proc.stdin.flush()
        resp = _readline_with_timeout(proc, timeout_s)
        if not resp:
            raise RuntimeError(f"Latency worker {arm_key} ({specs[arm_key]['label']}) exited (rc={proc.poll()}) on {payload}")
        return json.loads(resp)

    try:
        for arm_key in ("base", "cand"):
            cmd = _worker_cmd(
                worker_script, specs[arm_key], stage=args.stage,
                rt_dir=out_dir / f"_rt_lat_{arm_key}", suites_csv=suites_csv, max_summary_frames=args.max_summary_frames,
            )
            proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr,
                text=True, encoding="utf-8", bufsize=1, env=_worker_env(),
            )
            workers[arm_key] = proc
            line = _readline_with_timeout(proc, STARTUP_TIMEOUT_S)
            if not line:
                raise RuntimeError(f"Latency worker {arm_key} ({specs[arm_key]['label']}) died during startup.")
            ready = json.loads(line)
            if not ready.get("ready"):
                raise RuntimeError(f"Unexpected startup message from {arm_key}: {ready}")
            runtimes[arm_key] = ready.get("runtime", {})
            print(f"Worker ready: {arm_key} ({specs[arm_key]['label']})", flush=True)

        all_results: dict[str, Any] = {
            "schema_version": adapter.RAW_SCHEMA_VERSION,
            "same_run_id": uuid.uuid4().hex,
            "machine": platform.machine(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "cv_threads": 1,
            "rounds": args.rounds,
            "base_label": str(specs["base"]["label"]),
            "cand_label": str(specs["cand"]["label"]),
            "arms": runtimes,
            "suites": {},
        }
        csv_rows: list[dict[str, Any]] = []

        for suite in suites:
            print(f"\n=== LATENCY SUITE: {suite} ===", flush=True)
            for arm_key in ("base", "cand"):
                w = _send(arm_key, {"cmd": "run", "suite": suite, "round": 0})
                if not w.get("ok") or int(w.get("errors", 0)) != 0:
                    raise RuntimeError(f"Warmup failed in {arm_key}/{suite}: {w}")
                print(
                    f"  [warmup] {arm_key} ({specs[arm_key]['label']}) "
                    f"p50={w['p50']}ms p95={w['p95']}ms rapid={w['rapid_calls']} v2=({w['v2_hits']},{w['v2_fallbacks']})",
                    flush=True,
                )

            by_arm_rounds: dict[str, list[dict[str, Any]]] = {"base": [], "cand": []}
            by_arm_all_ms: dict[str, list[float]] = {"base": [], "cand": []}

            for r_idx in range(1, args.rounds + 1):
                order = alternating_order(r_idx)
                for pos_idx, arm_key in enumerate(order, start=1):
                    res = _send(arm_key, {"cmd": "run", "suite": suite, "round": r_idx})
                    if not res.get("ok") or int(res.get("errors", 0)) != 0:
                        raise RuntimeError(f"Round {r_idx} failed in {arm_key}/{suite}: {res}")
                    common = {
                        "round": r_idx, "order_pos": pos_idx, "n": res["n"],
                        "admitted": res.get("admitted", 0), "errors": res["errors"],
                        "rapid_calls": res["rapid_calls"], "v2_hits": res["v2_hits"], "v2_fallbacks": res["v2_fallbacks"],
                    }
                    by_arm_rounds[arm_key].append({**common, "p50": res["p50"], "p95": res["p95"], "mean": res["mean"]})
                    by_arm_all_ms[arm_key].extend(res["ms"])
                    csv_rows.append({
                        "suite": suite, "arm": arm_key, "label": str(specs[arm_key]["label"]),
                        **common, "p50_ms": res["p50"], "p95_ms": res["p95"], "mean_ms": res["mean"],
                    })
                print(
                    f"  [round {r_idx}/{args.rounds}] order={list(order)} | "
                    f"base={by_arm_rounds['base'][-1]['p50']}ms | cand={by_arm_rounds['cand'][-1]['p50']}ms",
                    flush=True,
                )

            base_sum = summarize_arm_rounds(str(specs["base"]["label"]), by_arm_rounds["base"], by_arm_all_ms["base"])
            cand_sum = summarize_arm_rounds(str(specs["cand"]["label"]), by_arm_rounds["cand"], by_arm_all_ms["cand"])
            all_results["suites"][suite] = {"base": base_sum, "cand": cand_sum}
            print(
                f"  RAW {suite}: base_p50={base_sum['p50_ms']}ms (spread={base_sum['round_p50_spread']}ms) | "
                f"cand_p50={cand_sum['p50_ms']}ms (spread={cand_sum['round_p50_spread']}ms)",
                flush=True,
            )
    finally:
        for arm_key, proc in workers.items():
            try:
                if proc.poll() is None:
                    _send(arm_key, {"cmd": "quit"}, timeout_s=QUIT_TIMEOUT_S)
            except Exception:
                pass
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            _terminate_process(proc, grace_s=3.0)
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass

    adapter.atomic_write_json(out_dir / "latency_results.json", all_results)
    adapter.atomic_write_csv(out_dir / "latency_rounds.csv", _ROUNDS_CSV_FIELDS, csv_rows)
    print("\nLATENCY BENCHMARK COMPLETE.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
