"""对局复盘异步分析 批量队列 多局报告与地图底图路由模块 由 panel_recordings.bp 注册"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime
import gc
import json
import os
from pathlib import Path
import secrets
import sys
import threading
import time
from typing import Any

from flask import Response, abort, current_app, has_request_context, jsonify, render_template, request, send_file, url_for

import replay_io
import storage
from evo_log import EVO_LOGW
from panel_common import LEGEND_ICONS, db_path
from paths import CONFIG_DIR, DATA_DIR, EXE_DIR

_LEGEND_LOOKUP_CACHE: dict[str, tuple[str, str]] | None = None


def _legend_lookup_map() -> dict[str, tuple[str, str]]:
    """按纯标准库缓存传奇中英文键名到编号与中文名映射"""
    global _LEGEND_LOOKUP_CACHE
    if _LEGEND_LOOKUP_CACHE is not None:
        return _LEGEND_LOOKUP_CACHE
    out: dict[str, tuple[str, str]] = {}
    cfg_p = CONFIG_DIR / "legends.json"
    try:
        raw = json.loads(cfg_p.read_text(encoding="utf-8")).get("legends") or {}
    except (OSError, ValueError):
        raw = {}
    for key, info in raw.items():
        if not isinstance(info, dict):
            continue
        k = str(key).strip().lower()
        zh = str(info.get("zh") or k).strip()
        en = str(info.get("en") or "").strip().lower()
        out[k] = (k, zh)
        out[k.replace("_", " ")] = (k, zh)
        out[k.replace("_", "")] = (k, zh)
        if zh:
            out[zh.lower()] = (k, zh)
        if en:
            out[en] = (k, zh)
            out[en.replace(" ", "_")] = (k, zh)
    _LEGEND_LOOKUP_CACHE = out
    return out


def _legend_key_and_icon(raw_legend: str | None) -> tuple[str | None, str, str | None]:
    """将任意中英文传奇标识规范化为编号 中文名与图标地址"""
    text = str(raw_legend or "").strip()
    if not text:
        return None, "", None
    lmap = _legend_lookup_map()
    hit = lmap.get(text.lower())
    if hit is not None:
        leg_key, leg_zh = hit
    else:
        leg_key, leg_zh = None, text
    rel = LEGEND_ICONS.get(leg_zh)
    if not rel and leg_key:
        for zh_k, rel_v in LEGEND_ICONS.items():
            if Path(rel_v).stem.lower() == leg_key:
                rel = rel_v
                leg_zh = zh_k
                break
    icon_url: str | None = None
    if rel:
        icon_url = url_for("static", filename=rel) if has_request_context() else f"/static/{rel}"
    return leg_key, leg_zh, icon_url


def _match_roster_for_match_id(match_id: int | None) -> dict[str, Any] | None:
    """只读读取战绩表中的本人与队友名单及头像地址"""
    try:
        mid = int(match_id) if match_id else 0
    except (TypeError, ValueError):
        return None
    if mid <= 0:
        return None
    try:
        with closing(storage.connect(db_path())) as conn:
            row = conn.execute(
                "SELECT match_id, player_name, legend, map, mode, placement, kills, damage FROM matches WHERE match_id = ?",
                (mid,),
            ).fetchone()
            if row is None:
                return None
            self_key, self_zh, self_icon = _legend_key_and_icon(row["legend"])
            mate_rows = storage.teammates_of(conn, mid)
            mates: list[dict[str, Any]] = []
            for idx, tm in enumerate(mate_rows, 1):
                tm_key, tm_zh, tm_icon = _legend_key_and_icon(tm["legend"])
                mates.append(
                    {
                        "slot": idx,
                        "name": str(tm["name"] or ""),
                        "legend": tm_key,
                        "legend_zh": tm_zh,
                        "icon": tm_icon,
                    }
                )
            return {
                "id": int(row["match_id"]),
                "player_name": str(row["player_name"] or ""),
                "mode": str(row["mode"] or ""),
                "placement": row["placement"],
                "legend": self_key,
                "legend_zh": self_zh,
                "icon": self_icon,
                "teammates": mates,
            }
    except Exception:
        return None


def _match_roster_for_video(video: Path) -> dict[str, Any] | None:
    """按录像关联战绩读取本人与队友名单"""
    try:
        items = _pr().attach_matches([_pr().load(video, thumb_mtime=_pr()._jpg_mtime(video))])
        match = items[0].get("match") if items else None
        if not isinstance(match, dict) or not match.get("id"):
            return None
        return _match_roster_for_match_id(match.get("id"))
    except Exception:
        return None


def _enrich_replay_match_roster(
    data: dict[str, Any] | None,
    *,
    match_id: int | None = None,
    video: Path | None = None,
) -> dict[str, Any] | None:
    """为已封存复盘响应实时补全本人与队友名单 无需重跑离线分析"""
    if not isinstance(data, dict):
        return data
    m_obj = dict(data.get("match") or {}) if isinstance(data.get("match"), dict) else {}
    target_mid = match_id or m_obj.get("id") or m_obj.get("match_id")
    roster = _match_roster_for_match_id(target_mid) if target_mid else None
    if roster is None and video is not None:
        roster = _match_roster_for_video(video)
    if roster is None:
        return data
    if not m_obj.get("id"):
        m_obj["id"] = roster["id"]
    if not m_obj.get("player_name") and roster.get("player_name"):
        m_obj["player_name"] = roster["player_name"]
    if not m_obj.get("mode") and roster.get("mode"):
        m_obj["mode"] = roster["mode"]
    if roster.get("legend"):
        m_obj["legend"] = roster["legend"]
    if roster.get("legend_zh"):
        m_obj["legend_zh"] = roster["legend_zh"]
    if roster.get("icon"):
        m_obj["icon"] = roster["icon"]
    if roster.get("teammates"):
        m_obj["teammates"] = roster["teammates"]
    elif "teammates" not in m_obj:
        m_obj["teammates"] = []
    out = dict(data)
    out["match"] = m_obj
    pg = out.get("pregame_phases")
    if isinstance(pg, dict) and pg.get("available"):
        pg_out = dict(pg)
        pg_changed = False
        roster_mode = str(roster.get("mode") or "").lower()
        is_ranked = ("rank" in roster_mode) or ("排位" in roster_mode)
        if is_ranked and isinstance(pg.get("phases"), list):
            new_phases = []
            phase_changed = False
            for ph in pg["phases"]:
                if isinstance(ph, dict) and (ph.get("key") == "squad_banner" or ph.get("phase") == "squad_banner"):
                    try:
                        dur = float(ph.get("t_end", 0.0)) - float(ph.get("t_start", 0.0))
                    except (TypeError, ValueError):
                        dur = 999.0
                    if dur <= 12.0 and ph.get("label") != "小队展示":
                        ph_copy = dict(ph)
                        ph_copy["label"] = "小队展示"
                        new_phases.append(ph_copy)
                        phase_changed = True
                        continue
                new_phases.append(dict(ph) if isinstance(ph, dict) else ph)
            if phase_changed:
                pg_out["phases"] = new_phases
                pg_changed = True
        spread = out.get("squad_spread") if isinstance(out.get("squad_spread"), dict) else None
        spread_hues = spread.get("slot_hues_deg") if spread is not None else None
        slot_hues = pg.get("slot_hues_deg")
        slot_wins = pg.get("slot_windows")
        if (
            not pg.get("pick_order")
            and isinstance(slot_hues, (list, tuple)) and len(slot_hues) == 3
            and isinstance(slot_wins, (list, tuple)) and len(slot_wins) == 3
            and isinstance(spread_hues, (list, tuple)) and len(spread_hues) >= 2
        ):
            # 懒加载开局阶段模块保持冷启动纯净
            import replay_pregame
            bound = replay_pregame.bind_pick_order_from_hues(slot_hues, spread_hues, slot_wins, roster)
            if bound:
                pg_out["pick_order"] = bound
                pg_changed = True
        if pg_changed:
            out["pregame_phases"] = pg_out
    return out


def _pr():
    import panel_recordings
    return panel_recordings


def _ra():
    import replay_analysis
    return replay_analysis


def _cr():
    import crnn_runtime
    return crnn_runtime


def _rg():
    import replay_governor
    return replay_governor


def _rr():
    import replay_report
    return replay_report


def _is_normalized_replay(data: dict[str, Any]) -> bool:
    summary = data.get("summary")
    return (
        int(data.get("analysis_revision") or 0) >= replay_io.ANALYSIS_REVISION
        and "ring_decisions" in data
        and "pressure" in data
        and "combat_tags" in data
        and isinstance(summary, dict)
        and "avg_fight_damage" in summary
    )


def _ensure_normalized_replay(data: dict[str, Any] | None) -> dict[str, Any] | None:
    if data is None:
        return None
    if _is_normalized_replay(data):
        return data
    return _ra().normalize_replay_payload(data)


def _load_sealed_replay_readonly(path: Path) -> dict[str, Any] | None:
    """优先纯标准库直读已封存复盘 仅对旧版未归一化文件懒加载分析模块"""
    return _ensure_normalized_replay(replay_io.load_replay_file(path, normalizer=None))


def _load_latest_replay_readonly() -> dict[str, Any] | None:
    return _ensure_normalized_replay(replay_io.load_latest_replay(normalizer=None))


def _load_replay_by_match_id_readonly(match_id: int, *, base_dir: Path | None = None) -> dict[str, Any] | None:
    return _ensure_normalized_replay(replay_io.load_replay_by_match_id(match_id, base_dir=base_dir, normalizer=None))


def _list_dev_fixtures_readonly() -> list[dict[str, Any]]:
    existing_ra = sys.modules.get("replay_analysis")
    if existing_ra is not None:
        return existing_ra.list_dev_fixtures()
    root = replay_io.dev_fixtures_dir()
    if root is None:
        return []
    out: list[dict[str, Any]] = []
    for fp in sorted(root.iterdir()):
        if not fp.is_file() or not replay_io.is_replay_filename(fp.name):
            continue
        data = _load_sealed_replay_readonly(fp)
        if data is None:
            continue
        s = data.get("summary") or {}
        out.append(
            {
                "name": fp.name,
                "stem": replay_io.strip_replay_suffix(fp.name),
                "map_label": data.get("map_label") or "未知地图",
                "duration": data.get("duration") or 0,
                "segments_count": s.get("segments_count") or 0,
                "fights_count": s.get("fights_count") or 0,
                "final_damage": s.get("final_damage"),
                "final_kills": s.get("final_kills"),
            }
        )
    return out


def _load_dev_fixture_readonly(name: str) -> dict[str, Any] | None:
    existing_ra = sys.modules.get("replay_analysis")
    if existing_ra is not None:
        return existing_ra.load_dev_fixture(name)
    root = replay_io.dev_fixtures_dir()
    if root is None or not isinstance(name, str):
        return None
    clean = name.strip()
    if not clean or not replay_io.is_replay_filename(clean) or "/" in clean or "\\" in clean or ".." in clean:
        return None
    target = (root / clean).resolve()
    if target.parent != root.resolve():
        return None
    return _load_sealed_replay_readonly(target)


def _ota_crnn_weight_exists() -> bool:
    try:
        import beta_gate_config

        if not getattr(beta_gate_config, "BETA_GATE_ENABLED", False):
            return False
        import beta_ota

        active = beta_ota.active_weight_path("crnn")
        return active is not None and Path(active).is_file()
    except Exception:
        return False


def _has_crnn_model() -> bool:
    """纯标准库检查可用 CRNN 权重 若推理模块已加载则沿用其解析函数"""
    existing = sys.modules.get("crnn_runtime")
    if existing is not None:
        return existing.resolve_model_path() is not None
    env_dir = os.environ.get("EVO_CRNN_MODEL_DIR", "").strip()
    chosen_variant = os.environ.get("EVO_CRNN_VARIANT", "auto").strip() or "auto"
    ota_active = False
    if not env_dir and chosen_variant == "auto":
        ota_active = _ota_crnn_weight_exists()
        if ota_active:
            return True
    dirs: list[Path] = []
    if env_dir:
        dirs.append(Path(env_dir).expanduser())
    if ota_active:
        dirs.append(DATA_DIR / "models" / "evo_crnn_ota")
    dirs.append(DATA_DIR / "models" / "evo_crnn")
    dirs.append(EXE_DIR / "models" / "evo_crnn")
    seen: set[str] = set()
    for folder in dirs:
        key = os.path.normcase(str(folder))
        if key in seen:
            continue
        seen.add(key)
        if not folder.is_dir():
            continue
        if chosen_variant not in ("auto", "bg_dist_zpad", "pca_fast"):
            if (folder / chosen_variant).is_file():
                return True
            continue
        try:
            if any(p.is_file() for p in folder.glob("*.onnx")):
                return True
        except OSError:
            continue
    return False


def _release_analysis_caches() -> None:
    """分析队列空闲或同步分析结束时释放已加载的视觉与推理缓存"""
    rv = sys.modules.get("replay_vision")
    if rv is not None:
        fn = getattr(rv, "clear_atlas_pyramid_cache", None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass
    cr = sys.modules.get("crnn_runtime")
    if cr is not None:
        fn = getattr(cr, "reset_shared_crnn_inferencer", None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass
    rt = sys.modules.get("replay_teammates")
    if rt is not None:
        for name in ("reset_teammate_dart160_cache", "reset_teammate_heatmap_cache"):
            fn = getattr(rt, name, None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass
    gc.collect()


def _match_context_for_video(video):
    """从已关联战绩中读取武器持握记录与官方地图名，避免有战绩的局依赖盲图猜测。"""
    try:
        items = _pr().attach_matches([_pr().load(video, thumb_mtime=_pr()._jpg_mtime(video))])
        match = items[0].get("match") if items else None
        if not isinstance(match, dict):
            return [], None
        map_name = match.get("map") or None
        match_id = match.get("id")
        if not match_id:
            return [], map_name
        with closing(storage.connect(db_path())) as conn:
            rows = conn.execute(
                "SELECT weapon, start_s, end_s FROM weapon_holds WHERE match_id = ? ORDER BY start_s",
                (match_id,),
            ).fetchall()
            return [{"weapon": r[0], "start_s": r[1], "end_s": r[2]} for r in rows], map_name
    except Exception:
        return [], None


def _weapon_holds_for_video(video):
    holds, _ = _match_context_for_video(video)
    return holds


class _ReplayAnalyzeManager:
    """后台离线复盘与批量队列管理器 接入动态资源调度器并消除完成态全量缓存驻留"""

    _REPLAY_RESULT_TTL_S = 60.0

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._job: dict[str, Any] | None = None
        self._queue: list[dict[str, Any]] = []
        self._worker_alive: bool = False
        self._sync_busy: bool = False
        self._batch_id: str | None = None
        self._batch_state: str = "idle"
        self._batch_total: int = 0
        self._batch_results: list[dict[str, Any]] = []
        self._cancel_remaining: bool = False
        self._governor: Any = None
        self._mode_override: str = "auto"

    def _expire_stale_replay_locked(self) -> None:
        job = self._job
        if job is None or job.get("state") != "done" or job.get("replay") is None:
            return
        done_mono = job.get("done_mono")
        if isinstance(done_mono, (int, float)) and (time.monotonic() - done_mono) >= self._REPLAY_RESULT_TTL_S:
            job["replay"] = None

    def try_acquire_sync(self) -> tuple[bool, dict[str, Any] | None]:
        with self._lock:
            if self._sync_busy:
                return False, {"ok": False, "state": "busy_other", "error": "另一局同步离线分析正在进行，请稍候完成后再试。"}
            cur = self._job
            if (cur is not None and cur["state"] == "running") or self._worker_alive:
                busy_title = cur["title"] if cur is not None else "后台队列"
                return False, {
                    "ok": False,
                    "state": "busy_other",
                    "error": f"正在分析另一局录像（{busy_title}），请稍候完成后再开始。",
                }
            self._sync_busy = True
            return True, None

    def release_sync(self) -> None:
        with self._lock:
            self._sync_busy = False

    def set_mode_override(self, mode_override: str) -> dict[str, Any]:
        """更新手动解析档位并在任务运行期即时同步给调度器"""
        ov = _rg().normalize_mode_override(mode_override)
        with self._lock:
            self._mode_override = ov
            gov = self._governor
        if gov is not None:
            gov.set_mode_override(ov)
        return self._power_state()

    def _power_state(self) -> dict[str, Any]:
        with self._lock:
            gov = self._governor
            ov = self._mode_override
        rg = _rg()
        prof = gov.current_profile() if gov is not None else rg.build_profile(rg.is_apex_running(), mode_override=ov)
        return {
            "apex_running": bool(prof.apex_running),
            "power_mode": prof.power_mode,
            "power_label": prof.label,
            "power_override": ov,
        }

    def snapshot(self, rid: str | None = None) -> dict[str, Any]:
        pstate = self._power_state()
        with self._lock:
            self._expire_stale_replay_locked()
            job = self._job
            if job is None:
                return {"state": "idle", **pstate}
            if rid and job["v"] != rid:
                return {
                    "state": "busy_other",
                    "busy_v": job["v"],
                    "busy_title": job["title"],
                    "pct": job["pct"],
                    "label": job["label"],
                    **pstate,
                } if job["state"] == "running" else {"state": "idle", **pstate}
            out: dict[str, Any] = {
                "state": job["state"],
                "v": job["v"],
                "title": job["title"],
                "stage": job["stage"],
                "label": job["label"],
                "pct": job["pct"],
                "elapsed_s": round(max(0.0, time.monotonic() - job["started_mono"]), 1),
                "error": job["error"],
                **pstate,
            }
            if job.get("speed_x") is not None:
                out["speed_x"] = job["speed_x"]
            if job["state"] == "done" and job.get("replay") is not None:
                out["replay"] = job["replay"]
                # 单局结果交付后立即释放驻留大字典 后续页面重开由磁盘压缩文件按需读取
                if rid and job["v"] == rid:
                    job["replay"] = None
            return out

    def batch_snapshot(self) -> dict[str, Any]:
        pstate = self._power_state()
        with self._lock:
            self._expire_stale_replay_locked()
            snap = self._batch_snapshot_locked()
            snap.update(pstate)
            return snap

    def _run_one_job(self, item: dict[str, Any], job: dict[str, Any]) -> None:
        def _on_progress(stage: str, label: str, pct: int) -> None:
            with self._lock:
                if self._job is job and job["state"] == "running":
                    job["stage"] = stage
                    job["label"] = label
                    job["pct"] = max(job["pct"], min(99, int(pct)))

        try:
            data = _ra().analyze_video_to_replay(
                item["path"],
                weapon_holds=item["weapon_holds"],
                with_map_track=True,
                with_audio_events=True,
                map_slug=item["map_slug"],
                base_dir=item["base_dir"],
                progress_cb=_on_progress,
                governor=self._governor,
                match_roster=item.get("match_roster"),
            )
        except Exception as err:
            EVO_LOGW("panel_recordings", "对局复盘：后台离线分析失败 %s (%s)", item["path"].name, err)
            elapsed = round(max(0.0, time.monotonic() - job["started_mono"]), 1)
            with self._lock:
                if self._job is job:
                    job["state"] = "error"
                    job["error"] = str(err)
                    job["label"] = "分析失败"
                    job["done_mono"] = time.monotonic()
                if item.get("in_batch"):
                    self._batch_results.append({
                        "v": item["v"],
                        "title": item["title"],
                        "status": "error",
                        "elapsed_s": elapsed,
                        "error": str(err),
                    })
            return

        elapsed = round(max(0.0, time.monotonic() - job["started_mono"]), 1)
        summary = data.get("summary") if isinstance(data.get("summary"), dict) else {}
        pressure = data.get("pressure") if isinstance(data.get("pressure"), dict) else {}
        decode_meta = data.get("decode_meta") if isinstance(data.get("decode_meta"), dict) else {}
        speed_x = decode_meta.get("speed_x")
        with self._lock:
            if self._job is job:
                job["state"] = "done"
                job["stage"] = "done"
                job["label"] = "分析完成"
                job["pct"] = 100
                job["speed_x"] = speed_x
                job["done_mono"] = time.monotonic()
                # 批量模式已落盘且有摘要索引 无需在内存中滞留整局逐帧样本
                job["replay"] = None if item.get("in_batch") else data
            if item.get("in_batch"):
                self._batch_results.append({
                    "v": item["v"],
                    "title": item["title"],
                    "status": "done",
                    "elapsed_s": elapsed,
                    "speed_x": speed_x,
                    "map": data.get("map_label") or "",
                    "damage": summary.get("final_damage"),
                    "fights": summary.get("fights_count") or 0,
                    "full_3p": pressure.get("squad_vitals_scope") == "full_3p_shields",
                })

    def _make_running_job_locked(self, item: dict[str, Any]) -> dict[str, Any]:
        return {
            "state": "running",
            "v": item["v"],
            "title": item["title"],
            "stage": "hud",
            "label": "正在准备分析…",
            "pct": 5,
            "started_mono": time.monotonic(),
            "done_mono": None,
            "error": None,
            "speed_x": None,
            "replay": None,
        }

    def _worker_loop(self, first_item: dict[str, Any], first_job: dict[str, Any]) -> None:
        rg = _rg()
        with self._lock:
            ov = self._mode_override
        gov = rg.AnalyzeResourceGovernor(mode_override=ov)
        gov.start()
        with self._lock:
            ov_latest = self._mode_override
            self._governor = gov
        if ov_latest != ov:
            gov.set_mode_override(ov_latest)
        item: dict[str, Any] | None = first_item
        job: dict[str, Any] | None = first_job
        try:
            while item is not None and job is not None:
                rg.apply_worker_thread_eco(gov.current_profile().power_mode == rg.MODE_ECO)
                self._run_one_job(item, job)
                with self._lock:
                    if not self._queue:
                        if self._batch_state == "running":
                            self._batch_state = "cancelled" if self._cancel_remaining else "done"
                        break
                    item = self._queue.pop(0)
                    job = self._make_running_job_locked(item)
                    self._job = job
        finally:
            rg.apply_worker_thread_eco(False)
            gov.stop()
            _release_analysis_caches()
            with self._lock:
                if self._governor is gov:
                    self._governor = None
                self._worker_alive = False
                if self._queue:
                    self._start_worker_locked()

    def _start_worker_locked(self) -> None:
        if self._worker_alive or not self._queue:
            return
        first_item = self._queue.pop(0)
        first_job = self._make_running_job_locked(first_item)
        self._job = first_job
        self._worker_alive = True
        threading.Thread(
            target=self._worker_loop,
            args=(first_item, first_job),
            name="evo-replay-analyze",
            daemon=True,
        ).start()

    def start(
        self,
        rid: str,
        path: Path,
        *,
        title: str,
        weapon_holds: list[dict[str, Any]],
        base_dir: Path,
        map_slug: str | None = None,
        match_roster: dict[str, Any] | None = None,
    ) -> tuple[bool, int, dict[str, Any]]:
        with self._lock:
            self._expire_stale_replay_locked()
            if self._sync_busy:
                return False, 409, {
                    "ok": False,
                    "state": "busy_other",
                    "error": "另一局同步离线分析正在进行，请稍候完成后再试。",
                }
            cur = self._job
            if cur is not None and cur["state"] == "running":
                if cur["v"] == rid:
                    return True, 200, {
                        "ok": True,
                        "state": "running",
                        "v": rid,
                        "stage": cur["stage"],
                        "label": cur["label"],
                        "pct": cur["pct"],
                    }
                return False, 409, {
                    "ok": False,
                    "state": "busy_other",
                    "error": f"正在分析另一局录像（{cur['title']}），请稍候完成后再开始。",
                    "busy_v": cur["v"],
                }
            if self._worker_alive:
                return False, 409, {
                    "ok": False,
                    "state": "busy_other",
                    "error": "后台批量队列正在执行，请等待或先停止队列。",
                }
            self._queue.append({
                "v": rid,
                "path": path,
                "title": title,
                "weapon_holds": weapon_holds,
                "base_dir": base_dir,
                "map_slug": map_slug,
                "match_roster": match_roster,
                "in_batch": False,
            })
            self._start_worker_locked()
        return True, 202, {
            "ok": True,
            "state": "running",
            "v": rid,
            "stage": "hud",
            "label": "正在准备分析…",
            "pct": 5,
        }

    def enqueue_batch(self, items: list[dict[str, Any]]) -> tuple[bool, int, dict[str, Any]]:
        with self._lock:
            self._expire_stale_replay_locked()
            if self._sync_busy:
                return False, 409, {
                    "ok": False,
                    "state": "busy_other",
                    "error": "另一局同步离线分析正在进行，请稍候完成后再试。",
                }
            active_ids: set[str] = {q["v"] for q in self._queue}
            if self._job is not None and self._job["state"] == "running":
                active_ids.add(self._job["v"])
            fresh = [dict(it, in_batch=True) for it in items if it["v"] not in active_ids]
            if not fresh:
                snap = self._batch_snapshot_locked()
                return True, 200, {"ok": True, "added": 0, **snap}
            if self._batch_state != "running":
                self._batch_id = secrets.token_hex(6)
                self._batch_state = "running"
                self._batch_total = len(fresh)
                self._batch_results = []
                self._cancel_remaining = False
            else:
                self._batch_total += len(fresh)
                self._cancel_remaining = False
            self._queue.extend(fresh)
            self._start_worker_locked()
            snap = self._batch_snapshot_locked()
            return True, 202, {"ok": True, "added": len(fresh), **snap}

    def _batch_snapshot_locked(self) -> dict[str, Any]:
        job = self._job
        cur = None
        if job is not None and job["state"] == "running":
            cur = {
                "v": job["v"],
                "title": job["title"],
                "stage": job["stage"],
                "label": job["label"],
                "pct": job["pct"],
                "elapsed_s": round(max(0.0, time.monotonic() - job["started_mono"]), 1),
            }
        done_cnt = sum(1 for r in self._batch_results if r.get("status") == "done")
        fail_cnt = sum(1 for r in self._batch_results if r.get("status") == "error")
        pending = [{"v": item["v"], "title": item["title"]} for item in self._queue]
        return {
            "state": self._batch_state,
            "batch_id": self._batch_id,
            "total": self._batch_total,
            "done_count": done_cnt,
            "failed_count": fail_cnt,
            "finished_count": len(self._batch_results),
            "pending_count": len(pending),
            "cancel_requested": self._cancel_remaining,
            "current": cur,
            "pending": pending,
            "results": list(self._batch_results),
        }

    def cancel_batch(self) -> dict[str, Any]:
        with self._lock:
            dropped = len(self._queue)
            self._queue.clear()
            self._cancel_remaining = True
            self._batch_total = max(0, self._batch_total - dropped)
            if not self._worker_alive and self._batch_state == "running":
                self._batch_state = "cancelled"
            snap = self._batch_snapshot_locked()
            return {"ok": True, "dropped": dropped, **snap}


_replay_analyze_mgr = _ReplayAnalyzeManager()


def _build_sidecar_info(data: dict[str, Any] | None) -> dict[str, Any]:
    if data is None:
        return {
            "analyzed": False,
            "has_trajectory": False,
            "analysis_revision": 0,
            "vitals_scope": "no_vitals",
            "needs_upgrade": False,
            "upgrade_reason": "",
        }
    summary = data.get("summary") if isinstance(data.get("summary"), dict) else {}
    pressure = data.get("pressure") if isinstance(data.get("pressure"), dict) else {}
    has_traj = bool(summary.get("has_trajectory"))
    rev = int(data.get("analysis_revision") or 1)
    scope = str(pressure.get("squad_vitals_scope") or "no_vitals")
    reasons: list[str] = []
    if not has_traj:
        reasons.append("缺地图轨迹")
    if scope != "full_3p_shields":
        reasons.append("待升 3 人护甲")
    if rev < replay_io.ANALYSIS_REVISION:
        reasons.append("新版模型与 R1 标定")
    return {
        "analyzed": True,
        "has_trajectory": has_traj,
        "analysis_revision": rev,
        "vitals_scope": scope,
        "needs_upgrade": bool(reasons),
        "upgrade_reason": " / ".join(reasons[:2]),
    }


def _probe_replay_sidecar_info(video: Path) -> dict[str, Any]:
    """优先读轻量摘要索引检查录像复盘状态 免去全量解压开销"""
    sidecar = replay_io.replay_path_for_video(video)
    if not sidecar.is_file():
        return _build_sidecar_info(None)
    data = replay_io.load_replay_summary(sidecar, base_dir=_pr().DATA_DIR)
    if data is None:
        data = replay_io.load_replay_file(sidecar)
    return _build_sidecar_info(data)


def _probe_replay_sidecar_brief(video: Path) -> tuple[bool, bool]:
    info = _probe_replay_sidecar_info(video)
    return bool(info["analyzed"]), bool(info["has_trajectory"])


def _replay_recording_sources(limit: int = 80, *, include_path: bool = False) -> list[dict[str, Any]]:
    """列出当前账号可见的完整对局录像 供复盘页自由选择 批量分析与多局报告聚合"""
    cards = _pr().groups(_pr().attach_matches(_pr().entries()))
    scoped, _, _ = _pr()._account_scope_cards(cards, only_unowned=False)
    selected: list[tuple[dict[str, Any], Path, Path | None]] = []
    sidecars: list[Path] = []
    for card in scoped:
        if card.get("only_clips") or card.get("clip"):
            continue
        path = card.get("path")
        if not isinstance(path, Path) or not path.is_file():
            continue
        sidecar = replay_io.replay_path_for_video(path)
        if sidecar.is_file():
            sidecars.append(sidecar)
            selected.append((card, path, sidecar))
        else:
            selected.append((card, path, None))
        if len(selected) >= limit:
            break

    # 单次批量读取轻量摘要索引 避免每条录像重复读盘解析 JSON
    summaries = replay_io.load_replay_summaries(sidecars, base_dir=_pr().DATA_DIR) if sidecars else {}

    out: list[dict[str, Any]] = []
    for card, path, sidecar in selected:
        if sidecar is None:
            info = _build_sidecar_info(None)
        else:
            try:
                key = str(sidecar.resolve())
            except OSError:
                key = ""
            data = summaries.get(key) if key else None
            if data is None:
                data = replay_io.load_replay_file(sidecar)
            info = _build_sidecar_info(data)
        m = card.get("match") if isinstance(card.get("match"), dict) else None
        mode_lbl = _pr().mode_of(card) or ""
        map_lbl = (m.get("map") if m else None) or ""
        row: dict[str, Any] = {
            "id": card["id"],
            "title": card["title"],
            "legend": card.get("legend") or "",
            "mode": mode_lbl,
            "map": map_lbl,
            "when": card["when"],
            "clock": card["clock"],
            "duration": float(card.get("duration") or 0),
            "size_text": card["size_text"],
            "placement": m.get("placement") if m else None,
            "kills": m.get("kills") if m else None,
            "damage": m.get("damage") if m else None,
            "match_id": m.get("id") if m else None,
            "analyzed": info["analyzed"],
            "has_trajectory": info["has_trajectory"],
            "needs_upgrade": info["needs_upgrade"],
            "upgrade_reason": info["upgrade_reason"],
            "vitals_scope": info["vitals_scope"],
            "analysis_revision": info["analysis_revision"],
            "watch_url": url_for("recordings.watch", v=card["id"]),
        }
        if include_path:
            row["path"] = path
            row["sort_ts"] = card.get("started").isoformat(timespec="seconds") if isinstance(card.get("started"), datetime) else ""
        out.append(row)
    return out


def replay_data():
    """读取指定录像对应的已封存赛后复盘 .replay.json 严禁读取未封存临时文件。"""
    if not secrets.compare_digest(request.args.get("t", "").encode(), current_app.config["TOKEN"].encode()):
        abort(403)
    path = _pr().resolve(request.args.get("v"))
    if path is None or not _pr()._video_visible_fast(path):
        abort(404)
    sidecar = replay_io.replay_path_for_video(path)
    data = _load_sealed_replay_readonly(sidecar)
    if data is None:
        resp = jsonify({
            "ok": False,
            "ready": False,
            "has_model": _has_crnn_model(),
        })
    else:
        data = _enrich_replay_match_roster(data, video=path)
        resp = jsonify({"ok": True, "ready": True, "replay": data, "v": request.args.get("v")})
    resp.headers["Cache-Control"] = "no-store"
    return resp


def replay_sources():
    """返回复盘页可选数据源 本机录像列表 后台任务状态与当前解析档位"""
    if not secrets.compare_digest(request.args.get("t", "").encode(), current_app.config["TOKEN"].encode()):
        abort(403)
    active = _replay_analyze_mgr.snapshot()
    resp = jsonify({
        "ok": True,
        "has_latest": replay_io.load_latest_replay() is not None,
        "has_model": _has_crnn_model(),
        "recordings": _replay_recording_sources(),
        "active_job": active,
        "apex_running": bool(active.get("apex_running")),
        "power_mode": active.get("power_mode"),
        "power_label": active.get("power_label"),
        "power_override": active.get("power_override", "auto"),
    })
    resp.headers["Cache-Control"] = "no-store"
    return resp


def replay_power_mode():
    """手动切换离线复盘解析档位 auto eco turbo 并即时生效"""
    if not secrets.compare_digest(request.form.get("token", "").encode(), current_app.config["TOKEN"].encode()):
        abort(403)
    mode = request.form.get("mode", "auto")
    pstate = _replay_analyze_mgr.set_mode_override(mode)
    resp = jsonify({"ok": True, **pstate})
    resp.headers["Cache-Control"] = "no-store"
    return resp


def replay_analyze():
    """对历史整局录像按需运行赛后离线战斗分析 生成并原子写入 .replay.json。"""
    if not secrets.compare_digest(request.form.get("token", "").encode(), current_app.config["TOKEN"].encode()):
        abort(403)
    path = _pr().resolve(request.form.get("v"))
    if path is None or not _pr()._video_visible_fast(path):
        abort(404)
    acquired, busy_body = _replay_analyze_mgr.try_acquire_sync()
    if not acquired:
        resp = jsonify(busy_body)
        resp.headers["Cache-Control"] = "no-store"
        return resp, 409
    rg = _rg()
    try:
        holds, map_hint = _match_context_for_video(path)
        roster = _match_roster_for_video(path)
        with _replay_analyze_mgr._lock:
            ov = _replay_analyze_mgr._mode_override
        with rg.AnalyzeResourceGovernor(mode_override=ov) as gov:
            rg.apply_worker_thread_eco(gov.current_profile().power_mode == rg.MODE_ECO)
            data = _ra().analyze_video_to_replay(
                path,
                weapon_holds=holds,
                map_slug=map_hint,
                match_roster=roster,
                governor=gov,
            )
        data = _enrich_replay_match_roster(data, video=path)
        resp = jsonify({"ok": True, "ready": True, "replay": data})
    except Exception as err:
        EVO_LOGW("panel_recordings", "赛后复盘：离线分析失败 %s (%s)", path.name, err)
        resp = jsonify({"ok": False, "error": str(err)})
    finally:
        rg.apply_worker_thread_eco(False)
        _release_analysis_caches()
        _replay_analyze_mgr.release_sync()
    resp.headers["Cache-Control"] = "no-store"
    return resp


def replay_analyze_start():
    """后台异步启动单局完整离线复盘（伤害 + 地图轨迹 + 安全区 + 血甲 + 音效）。"""
    if not secrets.compare_digest(request.form.get("token", "").encode(), current_app.config["TOKEN"].encode()):
        abort(403)
    rid = (request.form.get("v") or "").strip()
    path = _pr().resolve(rid)
    if path is None or not _pr()._video_visible_fast(path):
        abort(404)
    if not _has_crnn_model():
        resp = jsonify({"ok": False, "error": "未检测到可用识别模型，暂时无法离线分析。"})
        resp.headers["Cache-Control"] = "no-store"
        return resp, 400
    holds, map_hint = _match_context_for_video(path)
    roster = _match_roster_for_video(path)
    item = _pr().load(path, thumb_mtime=_pr()._jpg_mtime(path))
    title = f"{item['title']} · {item['when']}"
    req_power_mode = (request.form.get("power_mode") or "").strip()
    if req_power_mode:
        _replay_analyze_mgr.set_mode_override(req_power_mode)
    _, status_code, body = _replay_analyze_mgr.start(
        rid, path, title=title, weapon_holds=holds, base_dir=_pr().DATA_DIR, map_slug=map_hint, match_roster=roster
    )
    resp = jsonify(body)
    resp.headers["Cache-Control"] = "no-store"
    return resp, status_code


def replay_analyze_status():
    """轮询后台离线复盘进度；完成时一并返回最新复盘数据。"""
    if not secrets.compare_digest(request.args.get("t", "").encode(), current_app.config["TOKEN"].encode()):
        abort(403)
    rid = (request.args.get("v") or "").strip() or None
    snap = _replay_analyze_mgr.snapshot(rid)
    resp = jsonify({"ok": True, **snap})
    resp.headers["Cache-Control"] = "no-store"
    return resp


def replay_batch_start():
    """按模式或勾选列表批量入队离线复盘任务 单线程串行执行"""
    if not secrets.compare_digest(request.form.get("token", "").encode(), current_app.config["TOKEN"].encode()):
        abort(403)
    if not _has_crnn_model():
        resp = jsonify({"ok": False, "error": "未检测到可用识别模型，暂时无法离线分析。"})
        resp.headers["Cache-Control"] = "no-store"
        return resp, 400
    mode = (request.form.get("mode") or "selected").strip().lower()
    picked_ids = [v.strip() for v in request.form.getlist("v") if v and v.strip()]
    sources = _replay_recording_sources(limit=120, include_path=True)

    chosen: list[dict[str, Any]] = []
    if mode == "unanalyzed":
        chosen = [s for s in sources if not s["analyzed"]]
    elif mode == "upgrade":
        chosen = [s for s in sources if (not s["analyzed"]) or s["needs_upgrade"]]
    elif mode == "all":
        chosen = list(sources)
    else:
        by_id = {s["id"]: s for s in sources}
        for rid in picked_ids:
            if rid in by_id:
                chosen.append(by_id[rid])

    if not chosen:
        resp = jsonify({"ok": False, "error": "没有符合条件的录像需要分析。"})
        resp.headers["Cache-Control"] = "no-store"
        return resp, 400

    visible_chosen: list[dict[str, Any]] = []
    match_ids: list[int] = []
    seen_mids: set[int] = set()
    for s in chosen:
        path = s.get("path")
        if not isinstance(path, Path) or not _pr()._video_visible_fast(path):
            continue
        visible_chosen.append(s)
        raw_mid = s.get("match_id")
        try:
            mid = int(raw_mid) if raw_mid else 0
        except (TypeError, ValueError):
            mid = 0
        if mid > 0 and mid not in seen_mids:
            seen_mids.add(mid)
            match_ids.append(mid)

    if not visible_chosen:
        resp = jsonify({"ok": False, "error": "所选录像不可用或已被移除。"})
        resp.headers["Cache-Control"] = "no-store"
        return resp, 404

    # 批量复盘仅打开一次数据库并按 match_id 一次性预取武器与队友名单
    holds_by_mid: dict[int, list[dict[str, Any]]] = {}
    roster_by_mid: dict[int, dict[str, Any]] = {}
    if match_ids:
        placeholders = ",".join("?" for _ in match_ids)
        try:
            with closing(storage.connect(db_path())) as conn:
                for r in conn.execute(
                    f"SELECT match_id, weapon, start_s, end_s FROM weapon_holds WHERE match_id IN ({placeholders}) ORDER BY match_id, start_s",
                    match_ids,
                ).fetchall():
                    holds_by_mid.setdefault(int(r[0]), []).append({"weapon": r[1], "start_s": r[2], "end_s": r[3]})
                mates_by_mid: dict[int, list[dict[str, Any]]] = {}
                for tm in conn.execute(
                    f"SELECT match_id, slot, name, legend FROM teammates WHERE match_id IN ({placeholders}) ORDER BY match_id, slot",
                    match_ids,
                ).fetchall():
                    mid_i = int(tm["match_id"])
                    bucket = mates_by_mid.setdefault(mid_i, [])
                    tm_key, tm_zh, tm_icon = _legend_key_and_icon(tm["legend"])
                    bucket.append(
                        {
                            "slot": len(bucket) + 1,
                            "name": str(tm["name"] or ""),
                            "legend": tm_key,
                            "legend_zh": tm_zh,
                            "icon": tm_icon,
                        }
                    )
                for row in conn.execute(
                    f"SELECT match_id, player_name, legend, map, mode, placement, kills, damage FROM matches WHERE match_id IN ({placeholders})",
                    match_ids,
                ).fetchall():
                    mid_i = int(row["match_id"])
                    self_key, self_zh, self_icon = _legend_key_and_icon(row["legend"])
                    roster_by_mid[mid_i] = {
                        "id": mid_i,
                        "player_name": str(row["player_name"] or ""),
                        "mode": str(row["mode"] or ""),
                        "placement": row["placement"],
                        "legend": self_key,
                        "legend_zh": self_zh,
                        "icon": self_icon,
                        "teammates": mates_by_mid.get(mid_i, []),
                    }
        except Exception:
            pass

    items: list[dict[str, Any]] = []
    for s in visible_chosen:
        path = s["path"]
        raw_mid = s.get("match_id")
        try:
            mid = int(raw_mid) if raw_mid else 0
        except (TypeError, ValueError):
            mid = 0
        if mid > 0:
            holds = holds_by_mid.get(mid, [])
            map_hint = s.get("map") or None
            roster = roster_by_mid.get(mid)
        else:
            holds, map_hint = _match_context_for_video(path)
            roster = _match_roster_for_video(path)
        items.append({
            "v": s["id"],
            "path": path,
            "title": f"{s['title']} · {s['when']}",
            "weapon_holds": holds,
            "base_dir": _pr().DATA_DIR,
            "map_slug": map_hint,
            "match_roster": roster,
        })
    req_power_mode = (request.form.get("power_mode") or "").strip()
    if req_power_mode:
        _replay_analyze_mgr.set_mode_override(req_power_mode)
    _, status_code, body = _replay_analyze_mgr.enqueue_batch(items)
    resp = jsonify(body)
    resp.headers["Cache-Control"] = "no-store"
    return resp, status_code


def replay_batch_status():
    """轮询串行批量离线分析队列的实时总进度与明细结果"""
    if not secrets.compare_digest(request.args.get("t", "").encode(), current_app.config["TOKEN"].encode()):
        abort(403)
    resp = jsonify({"ok": True, **_replay_analyze_mgr.batch_snapshot()})
    resp.headers["Cache-Control"] = "no-store"
    return resp


def replay_batch_cancel():
    """停止批量队列中尚未开始的任务 保留正在分析的当前局与已完成结果"""
    if not secrets.compare_digest(request.form.get("token", "").encode(), current_app.config["TOKEN"].encode()):
        abort(403)
    resp = jsonify(_replay_analyze_mgr.cancel_batch())
    resp.headers["Cache-Control"] = "no-store"
    return resp


def _build_current_replay_report() -> dict[str, Any]:
    raw_limit = (request.args.get("limit") or "20").strip()
    try:
        limit_val = max(0, min(200, int(raw_limit)))
    except ValueError:
        limit_val = 20
    map_f = (request.args.get("map") or "").strip()
    legend_f = (request.args.get("legend") or "").strip()
    source_f = (request.args.get("source") or "").strip()
    recs = _replay_recording_sources(limit=200, include_path=True)
    rr = _rr()
    entries_all = rr.collect_sealed_replays(recs, base_dir=_pr().DATA_DIR, include_by_match=True)
    return rr.build_multi_match_report(
        entries_all,
        limit=limit_val,
        map_filter=map_f,
        legend_filter=legend_f,
        source_filter=source_f,
    )


def replay_report_page():
    """多局复盘总览报告页 聚合已封存复盘并支持导出"""
    report = _build_current_replay_report()
    return render_template("recordings_replay_report.html", report=report)


def replay_report_data():
    """返回多局复盘聚合报告 JSON 数据"""
    if not secrets.compare_digest(request.args.get("t", "").encode(), current_app.config["TOKEN"].encode()):
        abort(403)
    resp = jsonify({"ok": True, "report": _build_current_replay_report()})
    resp.headers["Cache-Control"] = "no-store"
    return resp


def replay_report_export():
    """导出多局复盘总览报告为 Markdown 或独立 HTML 文件"""
    if not secrets.compare_digest(request.args.get("t", "").encode(), current_app.config["TOKEN"].encode()):
        abort(403)
    fmt = (request.args.get("format") or "html").strip().lower()
    report = _build_current_replay_report()
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    rr = _rr()
    if fmt == "md":
        body = rr.render_report_markdown(report)
        filename = f"evo-replay-report-{stamp}.md"
        mime = "text/markdown; charset=utf-8"
    else:
        body = rr.render_report_html(report)
        filename = f"evo-replay-report-{stamp}.html"
        mime = "text/html; charset=utf-8"
    resp = Response(body, mimetype=mime)
    resp.headers["Content-Disposition"] = f'attachment; filename="{filename}"'
    resp.headers["Cache-Control"] = "no-store"
    return resp


def replay_latest():
    """仅返回明确已封存的上一局赛后复盘 绝不暴露进行中的对局。"""
    if not secrets.compare_digest(request.args.get("t", "").encode(), current_app.config["TOKEN"].encode()):
        abort(403)
    data = _load_latest_replay_readonly()
    data = _enrich_replay_match_roster(data)
    resp = jsonify({"ok": data is not None, "replay": data})
    resp.headers["Cache-Control"] = "no-store"
    return resp


def replay_by_match():
    """按战绩 match_id 读取对应的已封存赛后全景复盘（零 evo.db 改动，无录像对局也能直达）。"""
    if not secrets.compare_digest(request.args.get("t", "").encode(), current_app.config["TOKEN"].encode()):
        abort(403)
    mid = request.args.get("match_id", type=int)
    if not mid or mid <= 0:
        abort(400)
    data = _load_replay_by_match_id_readonly(mid, base_dir=_pr().DATA_DIR)
    if data is None:
        abort(404)
    data = _enrich_replay_match_roster(data, match_id=mid)
    resp = jsonify({"ok": True, "replay": data, "match_id": mid})
    resp.headers["Cache-Control"] = "no-store"
    return resp


def replay_fixture():
    """开发联调接口：从 EVO_REPLAY_FIXTURES_DIR 读取单个已封存 .replay.json 样板。"""
    if not secrets.compare_digest(request.args.get("t", "").encode(), current_app.config["TOKEN"].encode()):
        abort(403)
    name = (request.args.get("name") or "").strip()
    data = _load_dev_fixture_readonly(name)
    if data is None:
        abort(404)
    resp = jsonify({"ok": True, "replay": data, "fixture": name})
    resp.headers["Cache-Control"] = "no-store"
    return resp


def replay_map_image():
    """可选本地底图接口：仅从 DATA_DIR/maps/<slug>.{webp,png,jpg} 读取，缺失返回 404 由前端网格降级。"""
    if not secrets.compare_digest(request.args.get("t", "").encode(), current_app.config["TOKEN"].encode()):
        abort(403)
    slug = (request.args.get("slug") or "").strip()
    img = replay_io.find_map_backdrop(slug, _pr().DATA_DIR)
    if img is None:
        abort(404)
    mime = {".webp": "image/webp", ".png": "image/png", ".jpg": "image/jpeg"}.get(img.suffix.lower(), "image/png")
    return send_file(img, mimetype=mime, max_age=3600, conditional=True)


def _legend_catalog():
    """返回面板传奇头像映射（支持中文名与英文 slug 双向查找）供赛后地图悬停卡片使用。"""
    catalog = {}
    for zh_name, rel_path in LEGEND_ICONS.items():
        url = url_for("static", filename=rel_path)
        entry = {"name": zh_name, "url": url}
        catalog[zh_name] = entry
        slug = Path(rel_path).stem.lower()
        catalog[slug] = entry
        catalog[slug.replace("_", " ")] = entry
        catalog[slug.replace("_", "")] = entry
    return catalog


def replay_view():
    """独立对局复盘页：支持上一局、按 match_id 关联的对局、自由选择本机整局录像，以及可选开发测试样例。"""
    fixtures = _list_dev_fixtures_readonly()
    has_latest = replay_io.load_latest_replay() is not None
    local_recordings = _replay_recording_sources()
    has_model = _has_crnn_model()
    picked = (request.args.get("fixture") or "").strip()
    if picked and not any(f["name"] == picked for f in fixtures):
        picked = ""
    picked_match_id = request.args.get("match_id", type=int)
    if picked_match_id and replay_io.load_replay_by_match_id(picked_match_id, base_dir=_pr().DATA_DIR) is None:
        picked_match_id = None
    picked_video = (request.args.get("v") or "").strip()
    if picked_video and not any(r["id"] == picked_video for r in local_recordings):
        picked_video = ""
    return render_template(
        "recordings_replay.html",
        fixtures=fixtures,
        has_latest=has_latest,
        has_model=has_model,
        local_recordings=local_recordings,
        picked_fixture=picked,
        picked_match_id=picked_match_id or "",
        picked_video=picked_video,
        legend_catalog=_legend_catalog(),
        power_override=_replay_analyze_mgr._mode_override,
    )



def register(bp) -> None:
    """将全部赛后复盘路由注册到 recordings Blueprint 保持原有 URL 与 endpoint 不变"""
    bp.add_url_rule("/recordings/replay", endpoint='replay_data', view_func=replay_data)
    bp.add_url_rule("/recordings/replay/sources", endpoint='replay_sources', view_func=replay_sources)
    bp.add_url_rule("/recordings/replay/power-mode", endpoint='replay_power_mode', view_func=replay_power_mode, methods=["POST"])
    bp.add_url_rule("/recordings/replay/analyze", endpoint='replay_analyze', view_func=replay_analyze, methods=["POST"])
    bp.add_url_rule("/recordings/replay/analyze/start", endpoint='replay_analyze_start', view_func=replay_analyze_start, methods=["POST"])
    bp.add_url_rule("/recordings/replay/analyze/status", endpoint='replay_analyze_status', view_func=replay_analyze_status, methods=["GET"])
    bp.add_url_rule("/recordings/replay/batch/start", endpoint='replay_batch_start', view_func=replay_batch_start, methods=["POST"])
    bp.add_url_rule("/recordings/replay/batch/status", endpoint='replay_batch_status', view_func=replay_batch_status, methods=["GET"])
    bp.add_url_rule("/recordings/replay/batch/cancel", endpoint='replay_batch_cancel', view_func=replay_batch_cancel, methods=["POST"])
    bp.add_url_rule("/recordings/replay/report", endpoint='replay_report_page', view_func=replay_report_page)
    bp.add_url_rule("/recordings/replay/report/data", endpoint='replay_report_data', view_func=replay_report_data, methods=["GET"])
    bp.add_url_rule("/recordings/replay/report/export", endpoint='replay_report_export', view_func=replay_report_export, methods=["GET"])
    bp.add_url_rule("/recordings/replay/latest", endpoint='replay_latest', view_func=replay_latest)
    bp.add_url_rule("/recordings/replay/by-match", endpoint='replay_by_match', view_func=replay_by_match)
    bp.add_url_rule("/recordings/replay/fixture", endpoint='replay_fixture', view_func=replay_fixture)
    bp.add_url_rule("/recordings/replay/map-image", endpoint='replay_map_image', view_func=replay_map_image)
    bp.add_url_rule("/recordings/replay/view", endpoint='replay_view', view_func=replay_view)
