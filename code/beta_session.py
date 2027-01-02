"""采集会话内测策略 诊断日志 暗审与遥测协调器"""

from __future__ import annotations

import math
import os
import threading
import time
from pathlib import Path
from typing import Any

import beta_gate_config
import beta_ota
import beta_pass
import beta_telemetry
import beta_telemetry_contract as contract
import beta_trial
import crnn_diagnostics
import evo_log
import storage
from evo_log import EVO_LOGW

_CRNN_MODES = frozenset({"primary", "primary_audit"})
_FLUSH_INTERVAL_S = 60.0
_MEM_SAMPLE_INTERVAL_S = 10.0
_ACTIVE_SESSION_LOCK = threading.Lock()
_ACTIVE_SESSION: Any = None
_MANUAL_TRAY_SYNC_LOCK = threading.Lock()
_MANUAL_TRAY_SYNC_TS = -1e9


def _round_mb(value: Any) -> float | None:
    """将内存值规整为保留一位小数的非负浮点数"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    num = float(value)
    if not math.isfinite(num) or num < 0.0:
        return None
    return round(num, 1)


def _median(values: list[float]) -> float | None:
    """计算浮点列表的中位数"""
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return round(ordered[mid], 1)
    return round((ordered[mid - 1] + ordered[mid]) / 2.0, 1)


def _aspect_memory_age_h(db_path: Path | None) -> float | None:
    """计算画面比例记忆文件的存在小时数"""
    try:
        base = Path(db_path).parent if db_path is not None else storage.DB_PATH.parent
        mem_file = base / "aspect_memory.json"
        if not mem_file.is_file():
            return None
        age_s = max(0.0, time.time() - mem_file.stat().st_mtime)
        return round(age_s / 3600.0, 2)
    except OSError:
        return None


def _resolve_bundled_dart160_path() -> Path | None:
    """纯标准库查找随包或目录内队友燕尾标权重路径 不引入重型视觉库"""
    from paths import CONFIG_DIR, DATA_DIR, EXE_DIR

    env_path = os.environ.get("EVO_TEAMMATE_DART160_PATH", "").strip()
    if env_path:
        p = Path(env_path).expanduser()
        if p.is_file():
            return p
    cand_dirs: list[Path] = []
    for env_key in ("EVO_TEAMMATE_DART160_DIR", "EVO_TEAMMATE_HEATMAP_DIR", "EVO_CRNN_MODEL_DIR"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            cand_dirs.append(Path(raw).expanduser())
    cand_dirs.extend((
        CONFIG_DIR / "crnn_hud",
        DATA_DIR / "models",
        EXE_DIR / "models",
        EXE_DIR / "models" / "evo_crnn",
        Path(__file__).resolve().parent.parent / "models",
    ))
    names = (
        "teammate_dart160_6ch_40_fp16.onnx",
        "teammate_dart160_6ch_40_fp16w32.onnx",
        "teammate_dart160_6ch_40.onnx",
    )
    for folder in cand_dirs:
        if not folder.is_dir():
            continue
        for fname in names:
            cand = folder / fname
            if cand.is_file():
                return cand
    return None


def _resolve_bundled_crnn_path() -> Path | None:
    """纯标准库查找随包或目录内文字识别权重路径 不引入重型视觉库"""
    import sys

    loaded = sys.modules.get("crnn_runtime")
    if loaded is not None:
        return loaded.resolve_model_path()
    from paths import DATA_DIR, EXE_DIR

    cand_dirs: list[Path] = []
    env_dir = os.environ.get("EVO_CRNN_MODEL_DIR", "").strip()
    if env_dir:
        cand_dirs.append(Path(env_dir).expanduser())
    cand_dirs.extend((DATA_DIR / "models" / "evo_crnn", EXE_DIR / "models" / "evo_crnn"))
    names = (
        "conv_ctc_v2_slim_15ch_bg_dist_zpad.onnx",
        "conv_ctc_bg_dist_zpad.onnx",
        "conv_ctc_pca_fast_zpad.onnx",
    )
    for folder in cand_dirs:
        if not folder.is_dir():
            continue
        for fname in names:
            cand = folder / fname
            if cand.is_file():
                return cand
        onnx_list = sorted(folder.glob("*.onnx"))
        if onnx_list:
            return onnx_list[0]
    return None


def _resolve_model_ids() -> tuple[str, str, str, str]:
    """查询当前生效的文字与队友检测模型标识和哈希"""
    crnn_fb: Path | None = None
    dart_fb: Path | None = None
    try:
        crnn_fb = _resolve_bundled_crnn_path()
    except Exception:
        crnn_fb = None
    try:
        dart_fb = _resolve_bundled_dart160_path()
    except Exception:
        dart_fb = None
    crnn_id, crnn_sha8 = beta_ota.active_weight_info("crnn", fallback_path=crnn_fb)
    dart_id, dart_sha8 = beta_ota.active_weight_info("dart160", fallback_path=dart_fb)
    return crnn_id, crnn_sha8, dart_id, dart_sha8


def _safe_mem_mb(mem_now_fn=None) -> float | None:
    """按需延迟读取当前进程内存兆字节"""
    try:
        if callable(mem_now_fn):
            return _round_mb(mem_now_fn())
        import process_info

        return _round_mb(process_info.memory_mb()[0])
    except Exception:
        return None


def _apply_effective_policy(eff: beta_trial.EffectivePolicy) -> None:
    """将生效策略下发到识别运行时与后处理桥接层"""
    import crnn_main_bridge
    import crnn_postmatch_bridge
    import crnn_runtime

    crnn_runtime.set_policy_crnn_mode(eff.mode)
    crnn_runtime.set_preferred_crnn_backend(eff.backend)
    crnn_postmatch_bridge.set_summary_min_conf(eff.summary_min_conf)
    setter = getattr(crnn_main_bridge, "set_ab_crops_enabled", None)
    if callable(setter):
        setter(eff.ab_crops_enabled)


def _runtime_mode_and_backend(eff: beta_trial.EffectivePolicy | None) -> tuple[str, str, str, int]:
    """读取当前运行模式 来源 后端与配置修订号"""
    import crnn_runtime

    mode = crnn_runtime.main_crnn_mode()
    if eff is not None:
        return mode, eff.mode_source, eff.backend, eff.config_rev
    source = "env" if os.environ.get(beta_trial.ENV_MAIN_CRNN, "").strip() else "default"
    return mode, source, "cv2", 0


def _manifest_source_label(manifest: beta_pass.VerifiedManifest | None, decision: beta_pass.GateDecision | None = None) -> str:
    """读取当前生效通行证的来源标签 不触发任何网络或磁盘开销"""
    if decision is not None and getattr(decision, "offline_grace", False):
        return "grace"
    if manifest is not None:
        norm = contract.normalize_manifest_source(getattr(manifest, "source", None))
        if norm != "unknown":
            return norm
    env_src = os.environ.get(getattr(beta_pass, "ENV_BETA_MANIFEST_SOURCE", "EVO_BETA_MANIFEST_SOURCE"), "")
    return contract.normalize_manifest_source(env_src)


def _read_apex_window_mode() -> str:
    """启动期读取已有视频配置文件解析窗口模式"""
    try:
        import tester_info

        return contract.normalize_window_mode(tester_info.apex_video())
    except Exception:
        return "unknown"


def _build_checkin_payload(
    *,
    tester_id: str,
    pass_issued_at: str,
    state: str,
    trial_done: int,
    eff: beta_trial.EffectivePolicy | None,
    manifest_source: str | None = None,
    last_mem_mb: float | None = None,
    last_match_ok: bool | None = None,
    sys_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """构造符合契约的签到载荷"""
    crnn_id, crnn_sha8, dart_id, dart_sha8 = _resolve_model_ids()
    mode, mode_source, backend, config_rev = _runtime_mode_and_backend(eff)
    active_arm = eff.arm if eff is not None else beta_trial._arm_for_mode(mode)
    payload: dict[str, Any] = {
        "version": beta_gate_config.BETA_TARGET_VERSION,
        "pass_issued_at": pass_issued_at,
        "tester_id": tester_id,
        "config_rev": int(config_rev),
        "state": state,
        "trial_done": max(0, int(trial_done)),
        "active_arm": active_arm,
        "backend": backend,
        "crnn_model": contract.normalize_model_id(crnn_id),
        "dart160_model": contract.normalize_model_id(dart_id),
        "schema_ver": 1,
        "mode": mode,
        "mode_source": mode_source,
        "crnn_sha8": contract.normalize_sha8(crnn_sha8),
        "dart160_sha8": contract.normalize_sha8(dart_sha8),
    }
    if manifest_source is not None:
        payload["manifest_source"] = contract.normalize_manifest_source(manifest_source)
    if last_mem_mb is not None:
        payload["last_mem_mb"] = _round_mb(last_mem_mb)
    if last_match_ok is not None:
        payload["last_match_ok"] = bool(last_match_ok)
    if sys_info is not None:
        norm_sys = contract.normalize_sys(sys_info)
        if norm_sys is not None:
            payload["sys"] = norm_sys
    return payload


class BetaCollectSession:
    """采集子进程内测会话 统一协调策略 诊断日志 暗审 签到与遥测"""

    def __init__(self, *, db_path: Path | None = None, clock=time.monotonic) -> None:
        self.db_path = Path(db_path) if db_path is not None else None
        self._clock = clock
        self._lock = threading.Lock()
        self._ota_lock = threading.Lock()
        self._flush_lock = threading.Lock()
        self.match_seq = 0
        self.tester_id = ""
        self.manifest = None
        self.trial_mgr: beta_trial.BetaTrialManager | None = None
        self.effective_policy: beta_trial.EffectivePolicy | None = None
        self.audit_runner = beta_telemetry.PrimaryAuditRunner(clock=clock)
        self._scheduler: beta_ota.CheckinScheduler | None = None
        self._in_match_active = False
        self._match_start_ts: float | None = None
        self._ocr_start_total = 0
        self._ocr_start_by_caller: dict[str, int] = {}
        self._crnn_load_start = 0
        self._error_cnt_start = evo_log.get_error_count()
        self._mem_ckpts: dict[str, float | None] = {
            "start": None,
            "in_match_p50": None,
            "post_match": None,
            "after_unload": None,
        }
        self._mem_samples: list[float] = []
        self._last_flush_ts = 0.0
        self._last_env: dict[str, Any] = {}
        self._sys_info: dict[str, Any] | None = None
        self._replay_metrics_by_seq: dict[int, dict[str, Any]] = {}
        self._telemetry_threads: list[threading.Thread] = []
        self._last_mem_mb: float | None = None
        self._last_match_ok: bool | None = None
        self._mem_now_fn = None
        if beta_pass.is_gate_enabled():
            self.tester_id = beta_pass.active_tester_id()
            self.manifest = beta_pass.load_subprocess_manifest()
            self._sys_info = beta_telemetry.collect_sys_info_once()
            if self.tester_id:
                self.trial_mgr = beta_trial.BetaTrialManager(self.tester_id)
                self._apply_policy()
                self._scheduler = beta_ota.CheckinScheduler(
                    self._build_checkin,
                    lambda: contract.DEFAULT_CHECKIN_URL,
                    on_manifest=self._on_manifest_updated,
                    is_in_match=lambda: self._in_match_active,
                    current_rev_provider=lambda: self.manifest.config_rev if self.manifest else 0,
                    interval_s=self.effective_policy.checkin_interval_s if self.effective_policy else beta_ota.CHECKIN_INTERVAL_S,
                )
                with _ACTIVE_SESSION_LOCK:
                    global _ACTIVE_SESSION
                    _ACTIVE_SESSION = self
                if self.manifest is not None:
                    self._sync_weights_async(self.manifest)

    def _gate_active(self) -> bool:
        return beta_pass.is_gate_enabled() and bool(self.tester_id)

    def active_mode(self) -> str:
        """返回当前实际生效的主链路识别模式"""
        import crnn_runtime

        return crnn_runtime.main_crnn_mode()

    def _apply_policy(self) -> beta_trial.EffectivePolicy | None:
        if self.trial_mgr is None:
            return None
        pol = self.manifest.policy if self.manifest is not None else {}
        eff = self.trial_mgr.resolve_policy(pol)
        self.effective_policy = eff
        _apply_effective_policy(eff)
        if self._scheduler is not None:
            self._scheduler.set_interval(eff.checkin_interval_s)
        return eff

    def _build_checkin(self, state: str) -> dict[str, Any] | None:
        if not self._gate_active() or self.manifest is None or self.trial_mgr is None:
            return None
        return _build_checkin_payload(
            tester_id=self.tester_id,
            pass_issued_at=self.manifest.issued_at,
            state=state,
            trial_done=int(self.trial_mgr.state.get("trial_done", 0)),
            eff=self.effective_policy,
            manifest_source=_manifest_source_label(self.manifest, beta_pass.get_active_decision()),
            last_mem_mb=self._last_mem_mb,
            last_match_ok=self._last_match_ok,
            sys_info=self._sys_info,
        )

    def _sync_effective_weights(self, manifest: beta_pass.VerifiedManifest) -> dict[str, Path]:
        if not self._gate_active() or self._in_match_active:
            return {}
        merged = beta_ota.merge_effective_weights(manifest.policy, self.tester_id)
        if not merged:
            return {}
        with self._ota_lock:
            return beta_ota.sync_signed_weights(
                merged,
                in_match_active=self._in_match_active,
                is_in_match=lambda: self._in_match_active,
            )

    def _sync_weights_async(self, manifest: beta_pass.VerifiedManifest) -> None:
        if not self._gate_active() or self._in_match_active:
            return
        threading.Thread(
            target=self._sync_effective_weights,
            args=(manifest,),
            name="evo-beta-ota-sync",
            daemon=True,
        ).start()

    def _on_manifest_updated(self, manifest: beta_pass.VerifiedManifest) -> None:
        with self._lock:
            self.manifest = manifest
            if self._in_match_active:
                return
            self._apply_policy()
        self._sync_effective_weights(manifest)

    def request_manual_sync(self, *, debounce_s: float = beta_ota.MANUAL_SYNC_DEBOUNCE_S, clock=time.monotonic) -> bool:
        """手动触发单次大厅签到与灰度权重同步 受防抖与非局内门控"""
        if not self._gate_active() or self._in_match_active or self._scheduler is None:
            return False
        return self._scheduler.trigger_manual_sync(debounce_s=debounce_s, clock=clock)

    def emit_init(
        self,
        *,
        res_wh=None,
        aspect=None,
        bars=None,
        aspect_memory_age_h=None,
        colorblind=None,
        minimap_rotate: bool = False,
        capture_backend=None,
        window_mode=None,
        dpi_scale=None,
        hdr: bool = False,
        custom_roi: bool = False,
        mem_start_mb=None,
    ) -> dict[str, Any]:
        """输出首帧启动环境指纹日志 仅门控启用时携带匿名标识"""
        import crnn_runtime

        priors = crnn_runtime.read_game_priors()
        cb_raw = priors.get("colorblind_mode") if colorblind is None else colorblind
        rot_val = bool(priors.get("minimap_rotate", False)) or bool(minimap_rotate)
        if isinstance(res_wh, (tuple, list)) and len(res_wh) == 2:
            res_str = contract.normalize_res(res_wh[0], res_wh[1])
        else:
            res_str = contract.normalize_res(res_wh)
        age_h = _aspect_memory_age_h(self.db_path) if aspect_memory_age_h is None else aspect_memory_age_h
        overlays = crnn_diagnostics.detect_active_overlays()
        win_mode = _read_apex_window_mode() if window_mode is None else contract.normalize_window_mode(window_mode)
        env_info = {
            "res": res_str,
            "aspect": contract.normalize_aspect(aspect),
            "bars": contract.normalize_bars(bars),
            "aspect_memory_age_h": age_h,
            "colorblind": contract.normalize_colorblind(cb_raw),
            "minimap_rotate": rot_val,
            "capture_backend": contract.normalize_capture_backend(capture_backend),
            "window_mode": win_mode,
            "dpi_scale": dpi_scale,
            "hdr": bool(hdr),
            "overlays": overlays,
            "custom_roi": bool(custom_roi),
        }
        self._last_env = dict(env_info)
        if mem_start_mb is not None:
            self._mem_ckpts["start"] = _round_mb(mem_start_mb)
        crnn_id, crnn_sha8, dart_id, dart_sha8 = _resolve_model_ids()
        mode, mode_source, backend, config_rev = _runtime_mode_and_backend(self.effective_policy)
        init_data: dict[str, Any] = {
            "version": beta_gate_config.BETA_TARGET_VERSION,
        }
        if self._gate_active():
            init_data["tester_id"] = self.tester_id
        init_data.update({
            "config_rev": config_rev,
            "mode": mode,
            "mode_source": mode_source,
            "backend": backend,
            "crnn_model": crnn_id,
            "crnn_sha8": crnn_sha8,
            "dart160_model": dart_id,
            "dart160_sha8": dart_sha8,
            **env_info,
        })
        crnn_diagnostics.emit_crnn_init(init_data)
        return init_data

    def on_match_start(self, engine=None, mem_mb=None) -> None:
        """进入对局时立即取消暗审 重置计数并卸载旧文字引擎"""
        import crnn_main_bridge
        import crnn_runtime

        self.audit_runner.cancel()
        self._in_match_active = True
        self._match_start_ts = self._clock()
        crnn_diagnostics.current_diagnostics().reset_match(self.match_seq)
        crnn_main_bridge.reset_ab_dedup()
        if self.active_mode() in _CRNN_MODES and engine is not None:
            unload = getattr(engine, "unload", None)
            if callable(unload):
                unload()
        self._ocr_start_total = int(getattr(engine, "calls", 0) or 0)
        self._ocr_start_by_caller = dict(getattr(engine, "calls_by_caller", None) or {})
        self._crnn_load_start = int(crnn_runtime.get_crnn_load_count())
        self._error_cnt_start = evo_log.get_error_count()
        self._mem_samples = []
        cutoff = self.match_seq - 1
        with self._lock:
            for stale_seq in [k for k in self._replay_metrics_by_seq if k < cutoff]:
                del self._replay_metrics_by_seq[stale_seq]
        start_mb = _round_mb(mem_mb)
        self._mem_ckpts = {
            "start": start_mb,
            "in_match_p50": None,
            "post_match": None,
            "after_unload": None,
        }
        if start_mb is not None:
            self._last_mem_mb = start_mb

    def on_in_match_sample(self, mem_mb: float) -> None:
        """记录单次局内内存采样"""
        val = _round_mb(mem_mb)
        if val is not None:
            self._mem_samples.append(val)

    def _on_audit_done(self, result: dict[str, Any] | None) -> None:
        if isinstance(result, dict):
            diag = crnn_diagnostics.current_diagnostics()
            diag.note_audit(int(result.get("audit_agree", 0)), int(result.get("audit_total", 0)))
            diffs = result.get("ab_diffs")
            if isinstance(diffs, dict):
                for kind, cnt in diffs.items():
                    for _ in range(max(0, int(cnt))):
                        diag.note_ab_diff(kind)
        after_mb = _safe_mem_mb(self._mem_now_fn)
        if after_mb is not None:
            self._mem_ckpts["after_unload"] = after_mb

    def on_summary_saved(self, frame, results, cfg, *, lang=None, bars=None, res=None) -> None:
        """主暗审模式下暂存唯一一帧总结页供大厅空闲复核"""
        if self.active_mode() != "primary_audit" or frame is None:
            return
        self.audit_runner.stage(
            frame,
            cfg=cfg,
            crnn_results=results,
            match_seq=self.match_seq,
            lang=lang,
            bars=bars,
            res=res,
            on_complete=self._on_audit_done,
        )

    def on_replay_sealed(self, payload: dict, *, match_seq: int | None = None) -> None:
        """提取并输出赛后复盘封存总账日志"""
        metrics = dict((payload or {}).get("replay_metrics") or {})
        seq = self.match_seq if match_seq is None else int(match_seq)
        with self._lock:
            self._replay_metrics_by_seq[seq] = metrics
        crnn_diagnostics.emit_replay_match({"match_seq": seq, **metrics})

    def on_match_committed(
        self,
        usage_record: dict,
        *,
        game_mode=None,
        is_firing_range: bool = False,
        db_saved: bool = True,
        mem_post_mb=None,
        in_match_active: bool = False,
        engine=None,
    ) -> dict[str, Any]:
        """结算单局诊断与内存总账 门控启用时发送匿名遥测并推进试验"""
        import crnn_runtime

        rec = usage_record if isinstance(usage_record, dict) else {}
        cur_total = int(getattr(engine, "calls", 0) or 0) if engine is not None else self._ocr_start_total
        cur_callers = dict(getattr(engine, "calls_by_caller", None) or {}) if engine is not None else {}
        ocr_calls_total = max(0, cur_total - self._ocr_start_total)
        ocr_calls_by_caller = {
            k: max(0, int(v) - int(self._ocr_start_by_caller.get(k, 0)))
            for k, v in cur_callers.items()
            if int(v) > int(self._ocr_start_by_caller.get(k, 0))
        }
        crnn_load_cnt = max(0, int(crnn_runtime.get_crnn_load_count()) - self._crnn_load_start)
        error_cnt = min(10000, max(0, evo_log.get_error_count() - self._error_cnt_start))
        self._mem_ckpts["in_match_p50"] = _median(self._mem_samples)
        post_mb = _round_mb(mem_post_mb) if mem_post_mb is not None else _round_mb(rec.get("memory"))
        self._mem_ckpts["post_match"] = post_mb

        eff = self.effective_policy
        mode, mode_source, backend, config_rev = _runtime_mode_and_backend(eff)
        crnn_snap = crnn_diagnostics.current_diagnostics().snapshot_crnn(
            ocr_calls_total=ocr_calls_total,
            ocr_calls_by_caller=ocr_calls_by_caller,
        )
        fb_fn = getattr(crnn_runtime, "get_shared_backend_fallback", None)
        backend_fallback = fb_fn(requested_backend=backend) if callable(fb_fn) else None
        if backend_fallback is not None:
            crnn_snap["backend_fallback"] = bool(backend_fallback)
        seq = self.match_seq
        crnn_diagnostics.emit_crnn_match({"match_seq": seq, "mode": mode, "backend": backend, **crnn_snap})

        ocr_unloaded = (getattr(engine, "_engine", object()) is None) if engine is not None else None
        raw_cpu_core = rec.get("cpu_core")
        cpu_core_avg = _round_mb(raw_cpu_core) if raw_cpu_core is not None else None
        mem_dict = {
            "total_avg_mb": float(rec.get("memory") or 0.0),
            "total_peak_mb": float(rec.get("memory_peak") or 0.0),
            "cpu_core_avg": cpu_core_avg,
            "parts_avg_mb": rec.get("parts_avg_mb"),
            "parts_peak_mb": rec.get("parts_peak_mb"),
            "collect_ckpt_mb": dict(self._mem_ckpts),
            "crnn_load_cnt": crnn_load_cnt,
            "ocr_unloaded": ocr_unloaded,
        }
        crnn_diagnostics.emit_mem_match({"match_seq": seq, **mem_dict})
        self._last_mem_mb = _round_mb(mem_dict["total_avg_mb"])
        self._last_match_ok = bool(db_saved)
        if not in_match_active:
            self._in_match_active = False

        raw_min = rec.get("minutes")
        if isinstance(raw_min, (int, float)) and not isinstance(raw_min, bool) and math.isfinite(float(raw_min)) and float(raw_min) > 0:
            dur_s = round(float(raw_min) * 60.0, 2)
        elif self._match_start_ts is not None:
            dur_s = round(max(0.0, self._clock() - self._match_start_ts), 2)
        else:
            dur_s = 0.0

        with self._lock:
            replay_metrics = dict(self._replay_metrics_by_seq.pop(seq, None) or {})

        sent_payload: dict[str, Any] | None = None
        if self._gate_active() and self.manifest is not None and self.trial_mgr is not None:
            crnn_id, crnn_sha8, dart_id, dart_sha8 = _resolve_model_ids()
            replay_dict = {
                "map_id": replay_metrics.get("map_id"),
                "mate_detector": replay_metrics.get("mate_detector") or (eff.mate_detector if eff else "unknown"),
                "hue_fallback": bool(replay_metrics.get("hue_fallback", False)),
                "hue_reason": replay_metrics.get("hue_reason"),
                "seal_s": replay_metrics.get("seal_s"),
                "blind_map": replay_metrics.get("blind_map"),
                "vo_lock_rate": replay_metrics.get("vo_lock_rate"),
                "dart160_cov": replay_metrics.get("dart160_cov"),
                "jump_gt80_cnt": replay_metrics.get("jump_gt80_cnt"),
            }
            payload, errors = beta_telemetry.build_and_validate_telemetry(
                tester_id=self.tester_id,
                pass_issued_at=self.manifest.issued_at,
                config_rev=config_rev,
                phase=eff.phase if eff else "unknown",
                arm=eff.arm if eff else "unknown",
                trial_idx=eff.trial_idx if eff else None,
                mode=mode,
                backend=backend,
                match_dur_s=dur_s,
                game_mode=game_mode,
                match_seq=seq,
                mode_source=mode_source,
                manifest_source=_manifest_source_label(self.manifest, beta_pass.get_active_decision()),
                match_saved_ok=bool(db_saved),
                error_cnt=error_cnt,
                crnn_model=crnn_id,
                dart160_model=dart_id,
                crnn_sha8=crnn_sha8,
                dart160_sha8=dart_sha8,
                env=self._last_env,
                mem=mem_dict,
                crnn=crnn_snap,
                replay=replay_dict,
                sys=self._sys_info,
            )
            if payload is None and errors:
                EVO_LOGW("beta_session", f"单局遥测校验未通过 {errors[:2]}")
            if payload is not None:
                sent_payload = payload
            trial_mgr = self.trial_mgr
            if in_match_active:
                # 局内结算全部后台落盘 避免阻塞采集主循环
                def _bg_in_match() -> None:
                    try:
                        if payload is not None:
                            beta_telemetry.send_telemetry(payload, in_match_active=True)
                        trial_mgr.record_match_result(
                            duration_s=dur_s,
                            arm=eff.arm if eff else "unknown",
                            is_firing_range=is_firing_range,
                            db_saved=db_saved,
                        )
                        with self._lock:
                            if not self._in_match_active:
                                self._apply_policy()
                    except Exception as exc:  # noqa: BLE001
                        EVO_LOGW("beta_session", f"局内遥测或试验结算后台异常 {exc}")

                tel_thread = threading.Thread(
                    target=_bg_in_match,
                    name="evo-beta-telemetry",
                    daemon=True,
                )
                with self._lock:
                    self._telemetry_threads = [t for t in self._telemetry_threads if t.is_alive()]
                    self._telemetry_threads.append(tel_thread)
                tel_thread.start()
            else:
                if payload is not None:
                    tel_thread = threading.Thread(
                        target=beta_telemetry.send_telemetry,
                        args=(payload,),
                        kwargs={"in_match_active": False},
                        name="evo-beta-telemetry",
                        daemon=True,
                    )
                    with self._lock:
                        self._telemetry_threads = [t for t in self._telemetry_threads if t.is_alive()]
                        self._telemetry_threads.append(tel_thread)
                    tel_thread.start()
                trial_mgr.record_match_result(
                    duration_s=dur_s,
                    arm=eff.arm if eff else "unknown",
                    is_firing_range=is_firing_range,
                    db_saved=db_saved,
                )
                with self._lock:
                    self._apply_policy()
                if self._scheduler is not None:
                    self._scheduler.trigger_async("post_match")

        self.match_seq += 1
        return {"crnn": crnn_snap, "mem": mem_dict, "telemetry": sent_payload}

    def _flush_queue_async(self) -> None:
        if not self._flush_lock.acquire(blocking=False):
            return

        def _worker() -> None:
            try:
                beta_telemetry.flush_telemetry_queue(
                    in_match_active=self._in_match_active,
                    is_in_match=lambda: self._in_match_active,
                )
            finally:
                self._flush_lock.release()

        threading.Thread(target=_worker, name="evo-beta-flush", daemon=True).start()

    def on_idle_tick(self, *, in_match_active: bool, engine=None, mem_now_fn=None) -> None:
        """周期空闲节拍 驱动暗审 队列补发与大厅签到"""
        self._in_match_active = bool(in_match_active)
        if in_match_active:
            self.audit_runner.cancel()
            return
        self._mem_now_fn = mem_now_fn
        self.audit_runner.maybe_run(in_match_active=False, engine=engine)
        if not self._gate_active():
            return
        now = self._clock()
        if now - self._last_flush_ts >= _FLUSH_INTERVAL_S:
            self._last_flush_ts = now
            self._flush_queue_async()
        if self._scheduler is not None:
            self._scheduler.start()

    def stop(self) -> None:
        """退出采集时取消暗审 停止后台签到调度并等待遥测线程收尾"""
        self.audit_runner.cancel()
        if self._scheduler is not None:
            self._scheduler.stop()
        with self._lock:
            threads = [t for t in self._telemetry_threads if t.is_alive()]
            self._telemetry_threads = []
        deadline = time.monotonic() + 2.0
        for t in threads:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                break
            t.join(timeout=rem)
        with _ACTIVE_SESSION_LOCK:
            global _ACTIVE_SESSION
            if _ACTIVE_SESSION is self:
                _ACTIVE_SESSION = None


def trigger_manual_beta_sync(*, in_match_active: bool = False, debounce_s: float = beta_ota.MANUAL_SYNC_DEBOUNCE_S, clock=time.monotonic) -> bool:
    """门禁启用且非局内时防抖触发一次即时清单与灰度权重同步"""
    if not beta_pass.is_gate_enabled() or in_match_active:
        return False
    with _ACTIVE_SESSION_LOCK:
        sess = _ACTIVE_SESSION
    if sess is not None:
        return sess.request_manual_sync(debounce_s=debounce_s, clock=clock)
    min_gap = max(beta_ota.MANUAL_SYNC_DEBOUNCE_S, float(debounce_s))
    now = float(clock())
    with _MANUAL_TRAY_SYNC_LOCK:
        global _MANUAL_TRAY_SYNC_TS
        if now - _MANUAL_TRAY_SYNC_TS < min_gap:
            return False
        _MANUAL_TRAY_SYNC_TS = now
    start_tray_beta_checkin(state="lobby_idle")
    return True


def start_tray_beta_checkin(*, state: str = "startup") -> threading.Thread | None:
    """托盘启动通过门禁后在后台执行非阻塞启动签到"""
    if not beta_pass.is_gate_enabled():
        return None

    def _worker() -> None:
        try:
            decision = beta_pass.get_active_decision()
            tester_id = beta_pass.active_tester_id()
            manifest = decision.manifest if decision is not None else None
            if manifest is None or not tester_id:
                return
            trial_mgr = beta_trial.BetaTrialManager(tester_id)
            eff = trial_mgr.resolve_policy(manifest.policy)
            payload = _build_checkin_payload(
                tester_id=tester_id,
                pass_issued_at=manifest.issued_at,
                state=state,
                trial_done=int(trial_mgr.state.get("trial_done", 0)),
                eff=eff,
                manifest_source=_manifest_source_label(manifest, decision),
                sys_info=beta_telemetry.collect_sys_info_once(),
            )
            ok, updated = beta_ota.post_checkin(
                payload,
                checkin_url=contract.DEFAULT_CHECKIN_URL,
                in_match_active=False,
                current_rev=manifest.config_rev,
            )
            active_manifest = updated if ok and updated is not None else manifest
            merged_weights = beta_ota.merge_effective_weights(active_manifest.policy, tester_id)
            if merged_weights:
                beta_ota.sync_signed_weights(merged_weights, in_match_active=False)
            eff_latest = trial_mgr.resolve_policy(active_manifest.policy)
            if beta_trial.is_below_min_build(beta_gate_config.BETA_TARGET_VERSION, eff_latest.min_build):
                EVO_LOGW("beta_session", f"当前版本低于内测建议最低构建 {eff_latest.min_build} 请及时更新")
        except Exception as exc:  # noqa: BLE001
            EVO_LOGW("beta_session", f"托盘启动签到跳过 {exc}")

    t = threading.Thread(target=_worker, name="evo-beta-tray-checkin", daemon=True)
    t.start()
    return t
