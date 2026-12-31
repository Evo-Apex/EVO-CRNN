"""Evo 0.9.0b3 独立视频复盘实测工具 支持任意本机视频单局复盘 视频同步对照与报告导出"""

from __future__ import annotations

import argparse
from datetime import datetime
import html as html_lib
import json
import mimetypes
import os
from pathlib import Path
import secrets
import shutil
import socket
import stat
import sys
import threading
import time
import webbrowser
from typing import Any

# 限制单线程数值库口径 与正式版保持一致
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

TOOL_DIR = Path(__file__).resolve().parent
RUNTIME_DIR = TOOL_DIR / "runtime"
REPORTS_DIR = TOOL_DIR / "reports"
ISOLATED_DATA = TOOL_DIR / ".isolated_data"
MODELS_DIR = RUNTIME_DIR / "models"
BUNDLED_MAPS_DIR = RUNTIME_DIR / "maps"

ISOLATED_DATA.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# 强制使用隔离数据目录与内置单权重 绝不触碰本机真实数据库
os.environ["EVO_DATA_DIR"] = str(ISOLATED_DATA)
if MODELS_DIR.is_dir():
    os.environ["EVO_CRNN_MODEL_DIR"] = str(MODELS_DIR)
if (RUNTIME_DIR / "ffmpeg.exe").is_file():
    os.environ["PATH"] = str(RUNTIME_DIR) + os.pathsep + os.environ.get("PATH", "")

# 将随包地图底图同步到隔离数据目录 供地图配准与前端底图复用
_iso_maps = ISOLATED_DATA / "maps"
if BUNDLED_MAPS_DIR.is_dir():
    _iso_maps.mkdir(parents=True, exist_ok=True)
    for _mp in BUNDLED_MAPS_DIR.iterdir():
        if _mp.is_file():
            _dst = _iso_maps / _mp.name
            if not _dst.exists():
                try:
                    shutil.copy2(_mp, _dst)
                except OSError:
                    pass

sys.path.insert(0, str(RUNTIME_DIR / "code"))

import cv2
from flask import Flask, Response, abort, jsonify, request, send_file
from werkzeug.http import http_date

import crnn_runtime
import replay_analysis
import replay_io
import replay_report

cv2.setNumThreads(1)

for _mime, _ext in (
    ("text/css", ".css"),
    ("text/javascript", ".js"),
    ("image/webp", ".webp"),
    ("image/png", ".png"),
    ("image/jpeg", ".jpg"),
):
    mimetypes.add_type(_mime, _ext)

INDEX_FILE = ISOLATED_DATA / "tester_index.json"
REPLAY_STORE = ISOLATED_DATA / "tester_replays"
REPLAY_STORE.mkdir(parents=True, exist_ok=True)

MAP_CHOICES: tuple[tuple[str, str], ...] = (
    ("", "自动盲认地图 推荐"),
    ("e_district", "电力区域"),
    ("broken_moon", "残月"),
    ("worlds_edge", "世界尽头"),
    ("storm_point", "风暴点"),
    ("olympus", "奥林匹斯"),
    ("kings_canyon", "诸王峡谷"),
)

ASPECT_CHOICES: tuple[tuple[str, str, float | None], ...] = (
    ("auto", "自动侦测比例 推荐", None),
    ("16:9", "16:9 原生", 16.0 / 9.0),
    ("4:3", "4:3 拉伸", 4.0 / 3.0),
    ("16:10", "16:10 拉伸", 16.0 / 10.0),
    ("21:9", "21:9 带鱼屏", 21.0 / 9.0),
)
_ASPECT_MAP = {k: val for k, _, val in ASPECT_CHOICES}


def _load_index() -> list[dict[str, Any]]:
    if not INDEX_FILE.is_file():
        return []
    try:
        raw = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
        return raw if isinstance(raw, list) else []
    except (OSError, ValueError):
        return []


def _save_index(items: list[dict[str, Any]]) -> None:
    tmp = INDEX_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(INDEX_FILE)


MAX_EXPORTED_REPORTS = 50


def _prune_old_reports(keep: int = MAX_EXPORTED_REPORTS) -> None:
    """按修改时间清理过期导出报告 仅保留最近若干份避免目录膨胀"""
    if not REPORTS_DIR.is_dir():
        return
    for suffix in ("_report.html", "_report.md", ".replay.json.gz", ".replay.json"):
        files = sorted(
            (p for p in REPORTS_DIR.iterdir() if p.is_file() and p.name.endswith(suffix)),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for stale in files[keep:]:
            try:
                stale.unlink()
            except OSError:
                pass


def _export_single_reports(entry: dict[str, Any], payload: dict[str, Any]) -> tuple[str, str]:
    """将单局分析结果同步导出独立 HTML 与 Markdown 到 reports 目录"""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in Path(entry["video_path"]).stem)[:48]
    summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
    pressure = payload.get("pressure") if isinstance(payload.get("pressure"), dict) else {}
    rep_entry = {
        "key": f"video:{entry['id']}",
        "source_kind": "video",
        "video_id": entry["id"],
        "match_id": None,
        "title": entry["name"],
        "when": entry["analyzed_at"],
        "sort_ts": entry["analyzed_at"],
        "map_slug": str(payload.get("map_slug") or "").split("__", 1)[0] or None,
        "map_label": str(payload.get("map_label") or "未知地图"),
        "legend": str((payload.get("match") or {}).get("legend_zh") or (payload.get("match") or {}).get("legend") or entry["name"]),
        "duration": float(payload.get("duration") or 0.0),
        "source": "offline_video",
        "analysis_revision": int(payload.get("analysis_revision") or replay_analysis.ANALYSIS_REVISION),
        "vitals_scope": str(pressure.get("squad_vitals_scope") or "no_vitals"),
        "has_trajectory": bool(summary.get("has_trajectory")),
        "replay": payload,
    }
    report = replay_report.build_multi_match_report([rep_entry], limit=1)
    html_name = f"{stem}_{stamp}_report.html"
    md_name = f"{stem}_{stamp}_report.md"
    gz_name = f"{stem}_{stamp}.replay.json.gz"
    (REPORTS_DIR / html_name).write_text(replay_report.render_report_html(report), encoding="utf-8")
    (REPORTS_DIR / md_name).write_text(replay_report.render_report_markdown(report), encoding="utf-8")
    replay_io.atomic_write_replay(REPORTS_DIR / gz_name, payload, compress=True, base_dir=ISOLATED_DATA)
    _prune_old_reports()
    return html_name, md_name


class _TesterQueue:
    """独立实测工具串行视频分析队列 锁内改状态 锁外解码推理"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._queue: list[dict[str, Any]] = []
        self._worker_alive = False
        self._current: dict[str, Any] | None = None
        self._results: list[dict[str, Any]] = []
        self._total = 0
        self._state = "idle"
        self._cancel = False

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            cur = dict(self._current) if self._current else None
            if cur and "started_mono" in cur:
                cur["elapsed_s"] = round(max(0.0, time.monotonic() - cur.pop("started_mono")), 1)
            return {
                "state": self._state,
                "total": self._total,
                "finished": len(self._results),
                "done_count": sum(1 for r in self._results if r.get("status") == "done"),
                "failed_count": sum(1 for r in self._results if r.get("status") == "error"),
                "current": cur,
                "pending": [{"id": q["id"], "name": q["name"]} for q in self._queue],
                "results": list(self._results),
            }

    def enqueue(self, videos: list[Path], *, map_slug: str | None = None, aspect_key: str = "auto") -> dict[str, Any]:
        tasks = []
        for vp in videos:
            vid = secrets.token_hex(6)
            tasks.append({
                "id": vid,
                "path": vp,
                "name": vp.name,
                "map_slug": map_slug or None,
                "game_ratio": _ASPECT_MAP.get(aspect_key),
            })
        with self._lock:
            if self._state != "running":
                self._state = "running"
                self._total = len(tasks)
                self._results = []
                self._cancel = False
            else:
                self._total += len(tasks)
                self._cancel = False
            self._queue.extend(tasks)
            if not self._worker_alive:
                self._worker_alive = True
                threading.Thread(target=self._loop, name="evo-tester-worker", daemon=True).start()
        return self.snapshot()

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            dropped = len(self._queue)
            self._queue.clear()
            self._cancel = True
            self._total = max(0, self._total - dropped)
            if not self._worker_alive and self._state == "running":
                self._state = "cancelled"
        return self.snapshot()

    def _loop(self) -> None:
        while True:
            with self._lock:
                if not self._queue:
                    self._worker_alive = False
                    self._current = None
                    if self._state == "running":
                        self._state = "cancelled" if self._cancel else "done"
                    return
                task = self._queue.pop(0)
                cur = {
                    "id": task["id"],
                    "name": task["name"],
                    "stage": "hud",
                    "label": "正在准备分析…",
                    "pct": 5,
                    "started_mono": time.monotonic(),
                }
                self._current = cur

            def _prog(stage: str, label: str, pct: int) -> None:
                with self._lock:
                    if self._current is cur:
                        cur["stage"] = stage
                        cur["label"] = label
                        cur["pct"] = max(cur["pct"], min(99, int(pct)))

            t0 = time.monotonic()
            try:
                payload = replay_analysis.analyze_video_to_replay(
                    task["path"],
                    game_ratio=task["game_ratio"],
                    write_sidecar=False,
                    with_map_track=True,
                    with_audio_events=True,
                    map_slug=task["map_slug"],
                    base_dir=ISOLATED_DATA,
                    progress_cb=_prog,
                )
                replay_file = REPLAY_STORE / f"{task['id']}.replay.json.gz"
                replay_io.atomic_write_replay(replay_file, payload, compress=True, base_dir=ISOLATED_DATA)
                summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
                pressure = payload.get("pressure") if isinstance(payload.get("pressure"), dict) else {}
                entry = {
                    "id": task["id"],
                    "name": task["name"],
                    "video_path": str(task["path"]),
                    "replay_file": replay_file.name,
                    "analyzed_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "map_slug": payload.get("map_slug"),
                    "map_label": payload.get("map_label") or "未知地图",
                    "duration": float(payload.get("duration") or 0.0),
                    "damage": summary.get("final_damage"),
                    "kills": summary.get("final_kills"),
                    "fights_count": int(summary.get("fights_count") or 0),
                    "vitals_scope": pressure.get("squad_vitals_scope") or "no_vitals",
                    "has_trajectory": bool(summary.get("has_trajectory")),
                }
                html_name, md_name = _export_single_reports(entry, payload)
                entry["report_html"] = html_name
                entry["report_md"] = md_name

                items = [it for it in _load_index() if it.get("id") != entry["id"]]
                items.insert(0, entry)
                _save_index(items[:80])
                elapsed = round(time.monotonic() - t0, 1)
                with self._lock:
                    self._results.append({
                        "id": entry["id"],
                        "name": entry["name"],
                        "status": "done",
                        "elapsed_s": elapsed,
                        "map": entry["map_label"],
                        "damage": entry["damage"],
                        "full_3p": entry["vitals_scope"] == "full_3p_shields",
                    })
            except Exception as err:
                elapsed = round(time.monotonic() - t0, 1)
                with self._lock:
                    self._results.append({
                        "id": task["id"],
                        "name": task["name"],
                        "status": "error",
                        "elapsed_s": elapsed,
                        "error": str(err),
                    })


_queue = _TesterQueue()


def _stream_mp4(path: Path) -> Response:
    """支持 Range 拖拽进度的本地视频流输出"""
    try:
        st = path.stat()
    except OSError:
        abort(404)
    if not stat.S_ISREG(st.st_mode):
        abort(404)
    size = st.st_size
    mtime = int(st.st_mtime)
    etag = f'"{st.st_mtime_ns:x}-{size:x}"'
    headers = {
        "Accept-Ranges": "bytes",
        "ETag": etag,
        "Last-Modified": http_date(mtime),
        "Cache-Control": "private, max-age=60",
    }
    status = 200
    start = 0
    length = size
    rng = request.headers.get("Range")
    if rng and rng.startswith("bytes=") and "," not in rng:
        spec = rng[6:].strip()
        if "-" in spec:
            a, b = spec.split("-", 1)
            if a.isdigit():
                start = int(a)
                end = int(b) if b.isdigit() else (size - 1)
                if 0 <= start <= end < size:
                    status = 206
                    length = end - start + 1
                    headers["Content-Range"] = f"bytes {start}-{end}/{size}"
    headers["Content-Length"] = str(length)
    fp = path.open("rb")
    if start > 0:
        fp.seek(start)

    def _gen():
        rem = length
        try:
            while rem > 0:
                chunk = fp.read(min(256 * 1024, rem))
                if not chunk:
                    break
                rem -= len(chunk)
                yield chunk
        finally:
            fp.close()

    resp = Response(_gen(), status=status, mimetype="video/mp4", headers=headers, direct_passthrough=True)
    resp.call_on_close(fp.close)
    return resp


def _find_entry(vid: str) -> dict[str, Any] | None:
    for it in _load_index():
        if it.get("id") == vid:
            return it
    return None


def _collect_tester_report_entries(only_vid: str = "") -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for it in _load_index():
        if only_vid and it.get("id") != only_vid:
            continue
        rf = REPLAY_STORE / str(it.get("replay_file") or "")
        if not rf.is_file():
            continue
        data = replay_analysis.load_replay_file(rf)
        if not isinstance(data, dict):
            continue
        summary = data.get("summary") if isinstance(data.get("summary"), dict) else {}
        pressure = data.get("pressure") if isinstance(data.get("pressure"), dict) else {}
        out.append({
            "key": f"video:{it['id']}",
            "source_kind": "video",
            "video_id": it["id"],
            "match_id": None,
            "title": it.get("name") or it["id"],
            "when": it.get("analyzed_at") or "—",
            "sort_ts": it.get("analyzed_at") or "",
            "map_slug": str(data.get("map_slug") or "").split("__", 1)[0] or None,
            "map_label": str(data.get("map_label") or "未知地图"),
            "legend": str((data.get("match") or {}).get("legend_zh") or (data.get("match") or {}).get("legend") or Path(it.get("name") or "").stem),
            "duration": float(data.get("duration") or 0.0),
            "source": "offline_video",
            "analysis_revision": int(data.get("analysis_revision") or 1),
            "vitals_scope": str(pressure.get("squad_vitals_scope") or "no_vitals"),
            "has_trajectory": bool(summary.get("has_trajectory")),
            "replay": data,
        })
    return out


def create_app() -> Flask:
    static_dir = RUNTIME_DIR / "panel" / "static"
    app = Flask(__name__, static_folder=str(static_dir), static_url_path="/static")
    app.secret_key = secrets.token_hex(16)
    token = secrets.token_urlsafe(16)
    app.config["TOKEN"] = token

    def _check_tok(val: str) -> None:
        if not secrets.compare_digest((val or "").encode(), token.encode()):
            abort(403)

    @app.get("/")
    def home():
        items = _load_index()
        has_model = crnn_runtime.resolve_model_path() is not None
        maps_count = len(replay_analysis.list_available_map_backdrops(ISOLATED_DATA))
        esc = html_lib.escape
        map_opts = "".join(f'<option value="{esc(k)}">{esc(lbl)}</option>' for k, lbl in MAP_CHOICES)
        asp_opts = "".join(f'<option value="{esc(k)}">{esc(lbl)}</option>' for k, lbl, _ in ASPECT_CHOICES)
        rows_html = ""
        for it in items:
            vid = esc(str(it["id"]))
            scope_badge = '<span class="tag ok">3 人护甲</span>' if it.get("vitals_scope") == "full_3p_shields" else '<span class="tag">基础口径</span>'
            traj_badge = '<span class="tag ok">含地图轨迹</span>' if it.get("has_trajectory") else '<span class="tag">无轨迹</span>'
            dmg = it.get("damage")
            dmg_s = str(dmg) if dmg is not None else "—"
            rows_html += (
                f'<tr><th>{esc(str(it.get("name") or ""))}</th>'
                f'<td>{esc(str(it.get("map_label") or "未知地图"))}</td>'
                f'<td class="num">{replay_report._fmt_clock(it.get("duration"))}</td>'
                f'<td class="num">{dmg_s}</td>'
                f'<td class="num">{it.get("fights_count", 0)} 波</td>'
                f'<td>{scope_badge} {traj_badge}</td>'
                f'<td class="acts">'
                f'<a class="btn primary" href="/replay/{vid}">交互复盘</a>'
                f'<a class="btn" href="/watch/{vid}">视频同步</a>'
                f'<a class="btn" href="/report?vid={vid}">单局报告</a>'
                f'</td></tr>'
            )
        empty_note = "" if items else '<p class="note">还没有分析记录。点击上方「选择视频文件」或直接把任意 Apex 录屏 MP4 路径粘贴进来即可开始测试。</p>'
        return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Evo 0.9.0b3 复盘实测工具</title>
<style>
:root{{--bg:#0d1016;--card:#141923;--inset:#0f131b;--line:rgba(148,163,184,.2);--fg:#e6ebf3;--muted:#8d99ae;--pri:#3b82f6;--ok:#34d399;--err:#f87171;}}
*{{box-sizing:border-box;}}
body{{margin:0;padding:24px;background:var(--bg);color:var(--fg);font:14px/1.6 system-ui,-apple-system,"Microsoft YaHei",sans-serif;}}
.wrap{{max-width:1180px;margin:0 auto;display:flex;flex-direction:column;gap:16px;}}
header{{display:flex;justify-content:space-between;align-items:flex-end;gap:12px;flex-wrap:wrap;padding-bottom:12px;border-bottom:1px solid var(--line);}}
h1{{margin:0;font-size:21px;}} h2{{margin:0 0 10px;font-size:15px;}}
.note{{color:var(--muted);font-size:12.5px;margin:4px 0 0;}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;display:flex;flex-direction:column;gap:12px;}}
.row{{display:flex;flex-wrap:wrap;gap:10px;align-items:center;}}
textarea{{width:100%;min-height:76px;padding:10px;border-radius:8px;border:1px solid var(--line);background:var(--inset);color:var(--fg);font:13px/1.5 ui-monospace,Consolas,monospace;}}
select{{padding:7px 10px;border-radius:6px;border:1px solid var(--line);background:var(--inset);color:var(--fg);font:inherit;}}
.btn{{display:inline-flex;align-items:center;gap:6px;padding:7px 12px;border-radius:7px;border:1px solid var(--line);background:var(--inset);color:var(--fg);text-decoration:none;cursor:pointer;font:inherit;font-size:13px;}}
.btn.primary{{background:var(--pri);border-color:var(--pri);color:#fff;font-weight:600;}}
.btn:disabled{{opacity:.5;cursor:not-allowed;}}
.prog{{display:flex;flex-wrap:wrap;align-items:center;gap:10px;padding:10px 12px;border-radius:8px;border:1px solid rgba(59,130,246,.4);background:rgba(59,130,246,.1);}}
.prog[hidden]{{display:none;}}
progress{{width:220px;height:10px;accent-color:var(--pri);}}
table{{width:100%;border-collapse:collapse;font-size:13px;}}
th,td{{text-align:left;padding:9px 10px;border-bottom:1px solid var(--line);white-space:nowrap;}}
thead th{{color:var(--muted);font-size:12px;}}
.num{{font-variant-numeric:tabular-nums;}}
.acts{{display:flex;gap:6px;}}
.tag{{display:inline-block;padding:2px 7px;border-radius:999px;font-size:11px;border:1px solid var(--line);color:var(--muted);}}
.tag.ok{{border-color:rgba(52,211,153,.45);color:var(--ok);}}
.err{{color:var(--err);font-size:13px;margin:0;}}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Evo 0.9.0b3 复盘实测工具</h1>
      <p class="note">完全隔离目录运行，绝不触碰本机正式 Evo 数据库 · 模型：{'已就绪' if has_model else '缺失'} · 地图底图：{maps_count} 张</p>
    </div>
    <div class="row">
      <a class="btn" href="/report">多局汇总报告</a>
      <button type="button" class="btn" id="btn-open-reports">打开 reports 目录</button>
    </div>
  </header>

  <section class="card">
    <h2>1. 选择或粘贴 Apex 录屏视频（支持单选或多选批量分析）</h2>
    <div class="row">
      <button type="button" class="btn primary" id="btn-pick">选择视频文件…</button>
      <label class="row"><span class="note">地图</span><select id="sel-map">{map_opts}</select></label>
      <label class="row"><span class="note">比例</span><select id="sel-aspect">{asp_opts}</select></label>
      <button type="button" class="btn primary" id="btn-start">开始分析</button>
      <button type="button" class="btn" id="btn-cancel" hidden>停止剩余队列</button>
    </div>
    <textarea id="txt-paths" placeholder="每行一个 MP4 视频完整路径，也可以点上方「选择视频文件…」直接挑选"></textarea>
    <p class="err" id="txt-err" hidden></p>
    <div class="prog" id="prog-box" hidden>
      <strong id="prog-title">准备中</strong>
      <progress id="prog-bar" max="100" value="0"></progress>
      <span class="note num" id="prog-text"></span>
    </div>
  </section>

  <section class="card">
    <div class="row" style="justify-content:space-between;">
      <h2 style="margin:0;">2. 已完成的实测复盘与报告（共 {len(items)} 局）</h2>
      <a class="btn" href="/report">查看全部汇总报告</a>
    </div>
    {empty_note}
    {'<div style="overflow:auto;"><table><thead><tr><th>视频文件</th><th>识别地图</th><th>时长</th><th>伤害</th><th>交火</th><th>能力状态</th><th>操作</th></tr></thead><tbody>' + rows_html + '</tbody></table></div>' if items else ''}
  </section>
</div>
<script>
(function(){{
  var tok = {json.dumps(token)};
  var txtPaths = document.getElementById("txt-paths");
  var selMap = document.getElementById("sel-map");
  var selAspect = document.getElementById("sel-aspect");
  var btnPick = document.getElementById("btn-pick");
  var btnStart = document.getElementById("btn-start");
  var btnCancel = document.getElementById("btn-cancel");
  var btnReports = document.getElementById("btn-open-reports");
  var txtErr = document.getElementById("txt-err");
  var progBox = document.getElementById("prog-box");
  var progTitle = document.getElementById("prog-title");
  var progBar = document.getElementById("prog-bar");
  var progText = document.getElementById("prog-text");
  var lastDone = -1;
  var timer = 0;

  btnPick.addEventListener("click", function(){{
    btnPick.disabled = true;
    fetch("/api/pick-files?t=" + encodeURIComponent(tok), {{method:"POST"}})
      .then(function(r){{ return r.json(); }})
      .then(function(res){{
        btnPick.disabled = false;
        if (res && res.paths && res.paths.length) {{
          var cur = txtPaths.value.trim();
          txtPaths.value = (cur ? cur + "\\n" : "") + res.paths.join("\\n");
        }}
      }})
      .catch(function(){{ btnPick.disabled = false; }});
  }});

  btnReports.addEventListener("click", function(){{
    fetch("/api/open-reports?t=" + encodeURIComponent(tok), {{method:"POST"}});
  }});

  btnCancel.addEventListener("click", function(){{
    fetch("/api/cancel?t=" + encodeURIComponent(tok), {{method:"POST"}})
      .then(function(r){{ return r.json(); }}).then(renderStatus);
  }});

  btnStart.addEventListener("click", function(){{
    var lines = txtPaths.value.split(/\\r?\\n/).map(function(s){{ return s.trim().replace(/^"|"$/g, ""); }}).filter(Boolean);
    if (!lines.length) {{ txtErr.textContent = "请先选择或粘贴至少一个 MP4 视频路径。"; txtErr.hidden = false; return; }}
    txtErr.hidden = true;
    btnStart.disabled = true;
    fetch("/api/analyze?t=" + encodeURIComponent(tok), {{
      method: "POST",
      headers: {{"Content-Type": "application/json"}},
      body: JSON.stringify({{paths: lines, map_slug: selMap.value, aspect: selAspect.value}})
    }}).then(function(r){{ return r.json(); }}).then(function(res){{
      btnStart.disabled = false;
      if (!res || !res.ok) {{ txtErr.textContent = (res && res.error) || "启动失败"; txtErr.hidden = false; return; }}
      renderStatus(res);
    }}).catch(function(){{ btnStart.disabled = false; txtErr.textContent = "请求失败"; txtErr.hidden = false; }});
  }});

  function renderStatus(s){{
    if (!s) return;
    var running = s.state === "running";
    progBox.hidden = (s.state === "idle" && !(s.results && s.results.length));
    btnCancel.hidden = !running;
    if (!progBox.hidden) {{
      var total = Number(s.total) || 1;
      var fin = Number(s.finished) || 0;
      var curPct = s.current ? (Number(s.current.pct) || 0) : 0;
      progBar.value = running ? Math.min(100, Math.round(((fin + curPct / 100) / total) * 100)) : 100;
      progTitle.textContent = running ? ("分析中 " + Math.min(total, fin + 1) + "/" + total) : (s.state === "cancelled" ? "已停止" : "分析完成");
      progText.textContent = running && s.current
        ? (s.current.name + " · " + s.current.label + " " + curPct + "%（已用 " + (s.current.elapsed_s || 0) + "s）")
        : ("成功 " + (s.done_count || 0) + " 局" + (s.failed_count ? " · 失败 " + s.failed_count + " 局" : "") + " · 报告已自动存入 reports 目录");
    }}
    if (lastDone >= 0 && (s.done_count || 0) > lastDone && !running) {{
      location.reload();
      return;
    }}
    lastDone = s.done_count || 0;
    if (running) {{
      clearTimeout(timer);
      timer = setTimeout(poll, 1400);
    }}
  }}

  function poll(){{
    fetch("/api/status?t=" + encodeURIComponent(tok)).then(function(r){{ return r.json(); }}).then(renderStatus).catch(function(){{}});
  }}
  poll();
}})();
</script>
</body>
</html>"""

    @app.post("/api/pick-files")
    def api_pick_files():
        _check_tok(request.args.get("t", ""))
        picked: list[str] = []
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            files = filedialog.askopenfilenames(
                title="选择要实测的 Apex 录像视频",
                filetypes=[("MP4 视频", "*.mp4;*.mkv;*.mov"), ("所有文件", "*.*")],
            )
            root.destroy()
            picked = [str(Path(f)) for f in files if f]
        except Exception:
            picked = []
        return jsonify({"ok": True, "paths": picked})

    @app.post("/api/open-reports")
    def api_open_reports():
        _check_tok(request.args.get("t", ""))
        try:
            os.startfile(str(REPORTS_DIR))
        except Exception:
            pass
        return jsonify({"ok": True})

    @app.post("/api/analyze")
    def api_analyze():
        _check_tok(request.args.get("t", ""))
        body = request.get_json(silent=True) or {}
        raw_paths = body.get("paths") or []
        videos: list[Path] = []
        for rp in raw_paths:
            p = Path(str(rp).strip().strip('"'))
            if p.is_file():
                videos.append(p)
        if not videos:
            return jsonify({"ok": False, "error": "未找到有效的本地视频文件。"}), 400
        snap = _queue.enqueue(
            videos,
            map_slug=str(body.get("map_slug") or "").strip() or None,
            aspect_key=str(body.get("aspect") or "auto").strip(),
        )
        return jsonify({"ok": True, **snap}), 202

    @app.get("/api/status")
    def api_status():
        _check_tok(request.args.get("t", ""))
        return jsonify({"ok": True, **_queue.snapshot()})

    @app.post("/api/cancel")
    def api_cancel():
        _check_tok(request.args.get("t", ""))
        return jsonify({"ok": True, **_queue.cancel()})

    @app.get("/api/replay/<vid>")
    def api_replay_json(vid: str):
        entry = _find_entry(vid)
        if not entry:
            abort(404)
        rf = REPLAY_STORE / str(entry.get("replay_file") or "")
        data = replay_analysis.load_replay_file(rf)
        if data is None:
            abort(404)
        return jsonify({"ok": True, "replay": data, "entry": entry})

    @app.get("/api/map-image")
    def api_map_image():
        slug = (request.args.get("slug") or "").strip()
        img = replay_analysis.find_map_backdrop(slug, ISOLATED_DATA)
        if img is None:
            abort(404)
        mime = {".webp": "image/webp", ".png": "image/png", ".jpg": "image/jpeg"}.get(img.suffix.lower(), "image/png")
        return send_file(img, mimetype=mime, max_age=3600)

    @app.get("/api/video/<vid>")
    def api_video_stream(vid: str):
        entry = _find_entry(vid)
        if not entry:
            abort(404)
        vp = Path(str(entry.get("video_path") or ""))
        if not vp.is_file():
            abort(404)
        return _stream_mp4(vp)

    @app.get("/replay/<vid>")
    def replay_page(vid: str):
        entry = _find_entry(vid)
        if not entry:
            abort(404)
        esc = html_lib.escape
        v_safe = esc(vid)
        return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(str(entry.get('name') or '对局复盘'))} · Evo 复盘实测</title>
<link rel="stylesheet" href="/static/style.css">
<style>body{{padding:18px;max-width:1680px;margin:0 auto;}}</style>
</head>
<body>
<div class="rpage" id="trpage">
  <header class="rpage-top">
    <div class="rpage-top-left">
      <a class="btn-text rec-back" href="/">← 返回实测台</a>
      <div class="rpage-title">
        <h2>{esc(str(entry.get('name') or '对局复盘'))}</h2>
        <p class="note" id="tr-meta">正在加载复盘数据…</p>
      </div>
    </div>
    <div class="rpage-top-right">
      <a class="btn rec-watch-soft-btn" href="/watch/{v_safe}">边看视频边复盘</a>
      <a class="btn rec-watch-soft-btn" href="/report?vid={v_safe}">单局诊断报告</a>
      <a class="btn btn-primary" href="/report/export?format=html&vid={v_safe}">导出 HTML 报告</a>
    </div>
  </header>
  <div class="rpage-workspace" id="tr-ws">
    <div class="rpage-left">
      <section class="card rpage-map-card">
        <div id="tr-map"></div>
        <div class="rpage-player">
          <button type="button" class="btn btn-primary rpage-play-btn" id="tr-play">播放</button>
          <span class="rpage-clock num" id="tr-clock">0:00 / 0:00</span>
          <input type="range" class="rpage-scrub" id="tr-scrub" min="0" max="100" step="any" value="0">
        </div>
      </section>
    </div>
    <div class="rpage-right">
      <section class="card rpage-card-sec">
        <h3>本局总览与 3 人攻防压力</h3>
        <div class="rec-combat-stats" id="tr-stats"></div>
        <div class="rcpress-host" id="tr-pressure" hidden></div>
        <div id="tr-chart"></div>
      </section>
      <section class="card rpage-card-sec" id="tr-rings-sec" hidden>
        <h3>进圈节奏（点选高亮该圈路线）</h3>
        <div class="rpage-rings" id="tr-rings"></div>
      </section>
      <section class="card rpage-card-sec">
        <h3>交火波次</h3>
        <ol class="rec-combat-fights rpage-fights-scroll" id="tr-fights"></ol>
      </section>
    </div>
  </div>
</div>
<script src="/static/replay_spatial_model.js"></script>
<script src="/static/replay_map_renderer.js"></script>
<script src="/static/replay_tactical_map.js"></script>
<script src="/static/replay_combat_chart.js"></script>
<script>
(function(){{
  var mapW = window.EvoReplayMap.mount(document.getElementById("tr-map"), {{
    mapImageUrlTemplate: "/api/map-image?slug=__SLUG__",
    onSeek: function(t){{ seek(t); }}
  }});
  var chartW = window.EvoReplayCombatChart.mount(document.getElementById("tr-chart"), {{
    onSeek: function(t){{ seek(t); }}
  }});
  var playBtn = document.getElementById("tr-play");
  var clockEl = document.getElementById("tr-clock");
  var scrubEl = document.getElementById("tr-scrub");
  var fmtClock = window.EvoReplayMap.fmtClock;
  var curT = 0, dur = 0, playing = false, lastMs = 0, raf = 0;

  function sync(imm){{
    scrubEl.value = String(curT);
    clockEl.textContent = fmtClock(curT) + " / " + fmtClock(dur);
    mapW.setTime(curT, Boolean(imm));
    chartW.setTime(curT);
  }}
  function seek(t){{ curT = Math.max(0, Math.min(dur, Number(t) || 0)); sync(false); }}
  function tick(now){{
    raf = 0;
    if (!playing) return;
    curT += Math.min(0.1, (now - lastMs) / 1000) * 8;
    lastMs = now;
    if (curT >= dur) {{ curT = dur; playing = false; playBtn.textContent = "播放"; sync(true); return; }}
    sync(true);
    raf = requestAnimationFrame(tick);
  }}
  playBtn.addEventListener("click", function(){{
    playing = !playing;
    playBtn.textContent = playing ? "暂停" : "播放";
    if (playing) {{ if (curT >= dur - 0.1) curT = 0; lastMs = performance.now(); raf = requestAnimationFrame(tick); }}
  }});
  scrubEl.addEventListener("input", function(){{ playing = false; playBtn.textContent = "播放"; seek(scrubEl.value); }});

  fetch("/api/replay/{v_safe}").then(function(r){{ return r.json(); }}).then(function(res){{
    if (!res || !res.replay) return;
    var d = res.replay, s = d.summary || {{}}, p = d.pressure || {{}};
    dur = Number(d.duration) || 1;
    scrubEl.max = String(dur);
    document.getElementById("tr-meta").textContent = (d.map_label || "未知地图") + " · 时长 " + fmtClock(dur) + " · 承压口径：" + (p.squad_vitals_scope === "full_3p_shields" ? "3 人完整护甲" : (p.squad_vitals_scope || "基础"));
    var statsEl = document.getElementById("tr-stats");
    var kpis = [
      ["总伤害", s.final_damage != null ? String(s.final_damage) : "—"],
      ["交火波次", String(s.fights_count || 0) + " 波"],
      ["单波最高", s.max_fight_damage ? String(s.max_fight_damage) : "—"],
      ["整体换血比", s.overall_trade_ratio != null ? s.overall_trade_ratio + "×" : "—"],
      ["敌方破甲 / 自身碎甲", (s.enemy_shield_cracks || 0) + " / " + (s.self_shield_breaks != null ? s.self_shield_breaks : "—")]
    ];
    statsEl.dataset.count = String(kpis.length);
    kpis.forEach(function(item){{
      var box = document.createElement("div"); box.className = "rec-combat-stat";
      box.innerHTML = '<span class="rec-combat-k">' + item[0] + '</span><strong class="rec-combat-v num">' + item[1] + '</strong>';
      statsEl.appendChild(box);
    }});
    window.EvoReplayCombatChart.renderPressureSummary(document.getElementById("tr-pressure"), d);
    var rDecs = (d.ring_decisions || []).filter(function(x){{ return x && x.observed; }});
    if (rDecs.length) {{
      document.getElementById("tr-rings-sec").hidden = false;
      var rHost = document.getElementById("tr-rings");
      rDecs.forEach(function(rd){{
        var b = document.createElement("button"); b.type = "button";
        b.className = "rpage-ring-btn " + (rd.tier === "macro" ? "is-macro" : "is-micro");
        b.innerHTML = '<span class="rpage-ring-head"><strong>R' + rd.round + ' ' + (rd.tier_label || '') + '</strong><span class="rpage-ring-badge">' + (rd.enter_timing || '') + '</span></span>'
          + '<span class="note num">圈内 ' + Math.round((rd.inside_ratio || 0) * 100) + '% · 交火 ' + ((rd.fights_inside || 0) + (rd.fights_outside || 0)) + ' 波</span>';
        b.addEventListener("click", function(){{ mapW.focusRound(rd.round); seek(rd.enter_t != null ? rd.enter_t : rd.t_start); }});
        rHost.appendChild(b);
      }});
    }}
    var fHost = document.getElementById("tr-fights");
    (d.fights || []).forEach(function(fw){{
      var li = document.createElement("li");
      var btn = document.createElement("button"); btn.type = "button"; btn.className = "rec-combat-fight";
      btn.textContent = "交火 #" + fw.fight_id + " · " + fmtClock(fw.t_start) + "–" + fmtClock(fw.t_last) + " · 伤害 +" + (fw.total_damage || 0)
        + (fw.defense_pressure ? (" · " + fw.defense_pressure.level) : "");
      btn.addEventListener("click", function(){{ seek(Math.max(0, fw.t_start - 2)); mapW.focusFight(fw.fight_id); }});
      li.appendChild(btn); fHost.appendChild(li);
    }});
    mapW.setReplay(d);
    chartW.setReplay(d);
    sync(false);
  }});
}})();
</script>
</body>
</html>"""

    @app.get("/watch/<vid>")
    def watch_page(vid: str):
        entry = _find_entry(vid)
        if not entry:
            abort(404)
        esc = html_lib.escape
        v_safe = esc(vid)
        return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(str(entry.get('name') or '视频同步复盘'))} · Evo 复盘实测</title>
<link rel="stylesheet" href="/static/style.css">
<style>
body{{padding:16px;max-width:1680px;margin:0 auto;}}
.tw-grid{{display:grid;grid-template-columns:minmax(0,1fr) 440px;gap:14px;align-items:start;}}
@media(max-width:1100px){{.tw-grid{{grid-template-columns:1fr;}}}}
video{{width:100%;border-radius:10px;background:#000;display:block;}}
</style>
</head>
<body>
<div style="display:flex;flex-direction:column;gap:12px;">
  <header class="rpage-top">
    <div class="rpage-top-left">
      <a class="btn-text rec-back" href="/">← 返回实测台</a>
      <div class="rpage-title"><h2>视频同步复盘 · {esc(str(entry.get('name') or ''))}</h2></div>
    </div>
    <div class="rpage-top-right">
      <a class="btn rec-watch-soft-btn" href="/replay/{v_safe}">独立复盘页</a>
      <a class="btn rec-watch-soft-btn" href="/report?vid={v_safe}">查看报告</a>
    </div>
  </header>
  <div class="tw-grid">
    <div style="display:flex;flex-direction:column;gap:12px;">
      <video id="tw-video" controls preload="metadata" src="/api/video/{v_safe}"></video>
      <section class="card rpage-card-sec">
        <div class="rcpress-host" id="tw-pressure" hidden></div>
        <div id="tw-chart"></div>
      </section>
    </div>
    <section class="card rpage-map-card"><div id="tw-map"></div></section>
  </div>
</div>
<script src="/static/replay_spatial_model.js"></script>
<script src="/static/replay_map_renderer.js"></script>
<script src="/static/replay_tactical_map.js"></script>
<script src="/static/replay_combat_chart.js"></script>
<script>
(function(){{
  var vid = document.getElementById("tw-video");
  function seek(t){{ vid.currentTime = Math.max(0, Number(t) || 0); }}
  var mapW = window.EvoReplayMap.mount(document.getElementById("tw-map"), {{
    mapImageUrlTemplate: "/api/map-image?slug=__SLUG__",
    onSeek: seek
  }});
  var chartW = window.EvoReplayCombatChart.mount(document.getElementById("tw-chart"), {{ onSeek: seek }});
  fetch("/api/replay/{v_safe}").then(function(r){{ return r.json(); }}).then(function(res){{
    if (!res || !res.replay) return;
    mapW.setReplay(res.replay);
    chartW.setReplay(res.replay);
    window.EvoReplayCombatChart.renderPressureSummary(document.getElementById("tw-pressure"), res.replay);
  }});
  function sync(){{
    mapW.setTime(vid.currentTime || 0, !vid.paused);
    chartW.setTime(vid.currentTime || 0);
    if (!vid.paused) requestAnimationFrame(sync);
  }}
  vid.addEventListener("play", function(){{ requestAnimationFrame(sync); }});
  vid.addEventListener("timeupdate", function(){{ if (vid.paused) sync(); }});
  vid.addEventListener("seeked", sync);
}})();
</script>
</body>
</html>"""

    @app.get("/report")
    def report_view():
        vid = (request.args.get("vid") or "").strip()
        entries = _collect_tester_report_entries(only_vid=vid)
        report = replay_report.build_multi_match_report(entries, limit=0)
        raw_html = replay_report.render_report_html(report)
        nav_bar = (
            '<div style="max-width:1180px;margin:0 auto 14px;display:flex;gap:10px;flex-wrap:wrap;align-items:center;">'
            '<a href="/" style="color:#93c5fd;text-decoration:none;">← 返回实测台</a>'
            f'<a href="/report/export?format=md{("&vid=" + html_lib.escape(vid)) if vid else ""}" '
            'style="margin-left:auto;padding:6px 12px;border-radius:6px;border:1px solid rgba(148,163,184,.3);color:#e6ebf3;text-decoration:none;">导出 Markdown</a>'
            f'<a href="/report/export?format=html{("&vid=" + html_lib.escape(vid)) if vid else ""}" '
            'style="padding:6px 12px;border-radius:6px;background:#3b82f6;color:#fff;text-decoration:none;font-weight:600;">导出独立 HTML</a>'
            '</div>'
        )
        return raw_html.replace("<body>", f"<body>{nav_bar}", 1)

    @app.get("/report/export")
    def report_export():
        vid = (request.args.get("vid") or "").strip()
        fmt = (request.args.get("format") or "html").strip().lower()
        entries = _collect_tester_report_entries(only_vid=vid)
        report = replay_report.build_multi_match_report(entries, limit=0)
        stamp = datetime.now().strftime("%Y%m%d-%H%M")
        if fmt == "md":
            body = replay_report.render_report_markdown(report)
            name = f"evo-tester-report-{stamp}.md"
            mime = "text/markdown; charset=utf-8"
        else:
            body = replay_report.render_report_html(report)
            name = f"evo-tester-report-{stamp}.html"
            mime = "text/html; charset=utf-8"
        (REPORTS_DIR / name).write_text(body, encoding="utf-8")
        resp = Response(body, mimetype=mime)
        resp.headers["Content-Disposition"] = f'attachment; filename="{name}"'
        return resp

    return app


def _pick_free_port(start: int = 5050, end: int = 5099) -> int:
    for port in range(start, end + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return 5050


def _run_cli_video(video_path: Path, *, map_slug: str | None = None, aspect_key: str = "auto") -> int:
    t0 = time.monotonic()
    payload = replay_analysis.analyze_video_to_replay(
        video_path,
        game_ratio=_ASPECT_MAP.get(aspect_key),
        write_sidecar=False,
        with_map_track=True,
        with_audio_events=True,
        map_slug=map_slug,
        base_dir=ISOLATED_DATA,
    )
    vid = secrets.token_hex(6)
    replay_file = REPLAY_STORE / f"{vid}.replay.json"
    replay_analysis.atomic_write_json(replay_file, payload)
    summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
    pressure = payload.get("pressure") if isinstance(payload.get("pressure"), dict) else {}
    entry = {
        "id": vid,
        "name": video_path.name,
        "video_path": str(video_path),
        "replay_file": replay_file.name,
        "analyzed_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "map_slug": payload.get("map_slug"),
        "map_label": payload.get("map_label") or "未知地图",
        "duration": float(payload.get("duration") or 0.0),
        "damage": summary.get("final_damage"),
        "kills": summary.get("final_kills"),
        "fights_count": int(summary.get("fights_count") or 0),
        "vitals_scope": pressure.get("squad_vitals_scope") or "no_vitals",
        "has_trajectory": bool(summary.get("has_trajectory")),
    }
    html_name, md_name = _export_single_reports(entry, payload)
    entry["report_html"] = html_name
    entry["report_md"] = md_name
    items = [it for it in _load_index() if it.get("id") != vid]
    items.insert(0, entry)
    _save_index(items[:80])
    out = {
        "ok": True,
        "video": video_path.name,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "map_slug": payload.get("map_slug"),
        "map_label": payload.get("map_label"),
        "duration": payload.get("duration"),
        "damage": summary.get("final_damage"),
        "fights_count": summary.get("fights_count"),
        "vitals_scope": pressure.get("squad_vitals_scope"),
        "rings_observed": [int(r["round"]) for r in (payload.get("ring_decisions") or []) if isinstance(r, dict) and r.get("observed")],
        "report_html": html_name,
        "report_md": md_name,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evo 0.9.0b3 独立视频复盘实测工具")
    parser.add_argument("videos", nargs="*", help="可选拖入的 MP4 视频路径")
    parser.add_argument("--video", dest="cli_video", default=None, help="命令行同步分析单个视频并输出报告摘要")
    parser.add_argument("--map", dest="map_slug", default=None, help="可选地图标识")
    parser.add_argument("--aspect", default="auto", choices=[k for k, _, _ in ASPECT_CHOICES], help="画面比例")
    parser.add_argument("--port", type=int, default=0, help="指定端口")
    parser.add_argument("--no-browser", action="store_true", help="启动服务时不自动打开浏览器")
    args = parser.parse_args(argv)

    if args.cli_video:
        vp = Path(args.cli_video).expanduser().resolve()
        if not vp.is_file():
            print(f"找不到视频文件: {vp}", file=sys.stderr)
            return 2
        return _run_cli_video(vp, map_slug=args.map_slug, aspect_key=args.aspect)

    dropped = [Path(v).expanduser().resolve() for v in args.videos if Path(v).expanduser().is_file()]
    if dropped:
        _queue.enqueue(dropped, map_slug=args.map_slug, aspect_key=args.aspect)

    port = args.port if args.port > 0 else _pick_free_port()
    url = f"http://127.0.0.1:{port}/"
    print(f"Evo 0.9.0b3 复盘实测台已启动：{url}")
    print(f"隔离目录：{ISOLATED_DATA}   报告目录：{REPORTS_DIR}")
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    app = create_app()
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True, use_reloader=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
