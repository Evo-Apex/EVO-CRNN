"""赛后复盘持久化读写模块 支持透明 Gzip 列式样本压缩与轻量多局摘要索引"""

from __future__ import annotations

from datetime import datetime
import gzip
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Sequence
import uuid

from paths import DATA_DIR

SCHEMA_VERSION = 1
ANALYSIS_REVISION = 6
REPLAY_SUFFIX = ".replay.json"
REPLAY_GZ_SUFFIX = ".replay.json.gz"
REPLAYS_DIR_NAME = "replays"
BY_MATCH_DIR_NAME = "by_match"
LATEST_INDEX_NAME = "latest.json"
SUMMARY_INDEX_NAME = "summary_index.json"
MAX_REPLAY_FILES = 200
MAIN_MAP_SLUGS: tuple[str, ...] = (
    "worlds_edge",
    "olympus",
    "storm_point",
    "broken_moon",
    "e_district",
    "kings_canyon",
)

_INDEX_LOCK = threading.Lock()
_SUMMARY_INDEX_CACHE: dict[str, tuple[int, int, dict[str, Any]]] = {}
_SAMPLE_FLOAT_KEYS = frozenset({"t", "minimap_conf", "heading_deg", "vo_dx_px", "vo_dy_px", "vo_cum_x_px", "vo_cum_y_px"})


def is_replay_filename(name: str) -> bool:
    return isinstance(name, str) and (name.endswith(REPLAY_GZ_SUFFIX) or name.endswith(REPLAY_SUFFIX))


def strip_replay_suffix(name: str) -> str:
    if name.endswith(REPLAY_GZ_SUFFIX):
        return name[: -len(REPLAY_GZ_SUFFIX)]
    if name.endswith(REPLAY_SUFFIX):
        return name[: -len(REPLAY_SUFFIX)]
    return name


def _round_compact_val(key: str, val: Any) -> Any:
    if val is None:
        return None
    if key == "minimap_xy" and isinstance(val, (list, tuple)) and len(val) == 2:
        try:
            return [round(float(val[0]), 4), round(float(val[1]), 4)]
        except (TypeError, ValueError):
            return val
    if key == "t" and isinstance(val, (int, float)):
        return round(float(val), 2)
    if key in _SAMPLE_FLOAT_KEYS and isinstance(val, (int, float)):
        return round(float(val), 3)
    return val


def pack_samples_columnar(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """将重复键名字典列表编码为列式紧凑结构 消除重复字段名开销"""
    if not samples:
        return {"cols": [], "rows": []}
    cols: list[str] = []
    col_set: set[str] = set()
    for row in samples:
        if not isinstance(row, dict):
            continue
        for k, v in row.items():
            if v is not None and k not in col_set:
                col_set.add(k)
                cols.append(k)
    if not cols:
        return {"cols": [], "rows": []}
    rows: list[list[Any]] = []
    for row in samples:
        if not isinstance(row, dict):
            continue
        packed = [_round_compact_val(c, row.get(c)) for c in cols]
        # 裁掉尾部连续 None 进一步压缩体积
        while packed and packed[-1] is None:
            packed.pop()
        rows.append(packed)
    return {"cols": cols, "rows": rows}


def unpack_samples_columnar(samples_col: dict[str, Any]) -> list[dict[str, Any]]:
    """将列式样本还原为标准字典列表 保持与既有读写方完全一致"""
    if not isinstance(samples_col, dict):
        return []
    cols = samples_col.get("cols")
    rows = samples_col.get("rows")
    if not isinstance(cols, list) or not isinstance(rows, list):
        return []
    out: list[dict[str, Any]] = []
    n_cols = len(cols)
    for r in rows:
        if not isinstance(r, list):
            continue
        item: dict[str, Any] = {}
        for i in range(min(n_cols, len(r))):
            val = r[i]
            if val is not None:
                item[str(cols[i])] = val
        out.append(item)
    return out


def extract_light_summary(payload: dict[str, Any]) -> dict[str, Any]:
    """提取不含逐帧 samples 的轻量摘要 供多局报告与列表秒级加载"""
    return {
        "schema_version": payload.get("schema_version", SCHEMA_VERSION),
        "sealed": True,
        "source": payload.get("source"),
        "ended_at": payload.get("ended_at"),
        "duration": payload.get("duration"),
        "analysis_revision": payload.get("analysis_revision"),
        "map_slug": payload.get("map_slug"),
        "map_label": payload.get("map_label"),
        "map_span_meters": payload.get("map_span_meters"),
        "match": payload.get("match") or {},
        "summary": payload.get("summary") or {},
        "segments": payload.get("segments") or [],
        "fights": payload.get("fights") or [],
        "events": payload.get("events") or [],
        "audio_events": payload.get("audio_events") or [],
        "ring_decisions": payload.get("ring_decisions") or [],
        "pressure": payload.get("pressure"),
        "vitals_summary": payload.get("vitals_summary"),
        "squad_spread": {
            k: v for k, v in (payload.get("squad_spread") or {}).items() if k != "points"
        } if isinstance(payload.get("squad_spread"), dict) else None,
        "death_diagnosis": payload.get("death_diagnosis") or [],
        "decode_meta": payload.get("decode_meta"),
    }


def dev_fixtures_dir() -> Path | None:
    raw = (os.environ.get("EVO_REPLAY_FIXTURES_DIR") or "").strip().strip('"')
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_dir() else None


def find_map_backdrop(map_slug: str, base_dir: Path | None = None) -> Path | None:
    if not isinstance(map_slug, str) or not map_slug or not all(c.isalnum() or c == "_" for c in map_slug):
        return None
    maps_dir = (Path(base_dir) if base_dir is not None else DATA_DIR) / "maps"
    if not maps_dir.is_dir():
        return None
    root = maps_dir.resolve()
    for ext in (".webp", ".png", ".jpg"):
        cand = (maps_dir / f"{map_slug}{ext}").resolve()
        if cand.parent == root and cand.is_file():
            return cand
    return None


def list_available_map_backdrops(base_dir: Path | None = None) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for slug in MAIN_MAP_SLUGS:
        p = find_map_backdrop(slug, base_dir=base_dir)
        if p is not None:
            out[slug] = p
    return out


def list_map_variants(base_slug: str, base_dir: Path | None = None) -> dict[str, Path]:
    clean_base = base_slug.split("__", 1)[0] if "__" in base_slug else base_slug
    maps_dir = (Path(base_dir) if base_dir is not None else DATA_DIR) / "maps"
    out: dict[str, Path] = {}
    p_base = find_map_backdrop(clean_base, base_dir=base_dir)
    if p_base is not None:
        out[clean_base] = p_base
    if not maps_dir.is_dir():
        return out
    prefix = f"{clean_base}__"
    for p in sorted(maps_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in (".webp", ".png", ".jpg"):
            continue
        stem = p.stem
        if stem.startswith(prefix) and all(c.isalnum() or c == "_" for c in stem):
            out.setdefault(stem, p)
    return out


def replays_root(base_dir: Path | None = None) -> Path:
    return (Path(base_dir) if base_dir is not None else DATA_DIR) / REPLAYS_DIR_NAME


def by_match_dir(base_dir: Path | None = None) -> Path:
    return replays_root(base_dir) / BY_MATCH_DIR_NAME


def summary_index_path(base_dir: Path | None = None) -> Path:
    return replays_root(base_dir) / SUMMARY_INDEX_NAME


def replay_path_for_video(video_path: str | Path, *, prefer_gz: bool = True) -> Path:
    """定位录像对应复盘侧车 读时优先已存在的 gz 或 json 写时可按偏好选择"""
    p = Path(video_path)
    gz_p = p.with_name(p.stem + REPLAY_GZ_SUFFIX)
    raw_p = p.with_name(p.stem + REPLAY_SUFFIX)
    if gz_p.is_file():
        return gz_p
    if raw_p.is_file():
        return raw_p
    return gz_p if prefer_gz else raw_p


def _replace_with_retry(src: Path, dst: Path) -> None:
    """Windows 下遇到短暂占用时重试原子替换"""
    for attempt in range(4):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt >= 3:
                raise
            time.sleep(0.02)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    """原子写入普通紧凑 JSON 文件 防止读到半成品"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    part = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.part")
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    try:
        part.write_text(data, encoding="utf-8")
        _replace_with_retry(part, p)
    except Exception:
        try:
            part.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return p


def atomic_write_replay(
    path: Path,
    payload: dict[str, Any],
    *,
    compress: bool | None = None,
    base_dir: Path | None = None,
) -> Path:
    """原子写入复盘文件 支持透明 Gzip 与列式样本压缩 并同步更新轻量摘要索引"""
    p = Path(path)
    use_gz = p.name.endswith(REPLAY_GZ_SUFFIX) if compress is None else bool(compress)
    if use_gz and p.name.endswith(REPLAY_SUFFIX):
        p = p.with_name(strip_replay_suffix(p.name) + REPLAY_GZ_SUFFIX)

    disk_obj = dict(payload)
    if isinstance(disk_obj.get("samples"), list) and disk_obj["samples"]:
        disk_obj["samples_col"] = pack_samples_columnar(disk_obj["samples"])
        disk_obj.pop("samples", None)

    p.parent.mkdir(parents=True, exist_ok=True)
    part = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.part")
    raw_bytes = json.dumps(disk_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    try:
        if use_gz:
            part.write_bytes(gzip.compress(raw_bytes, compresslevel=6))
        else:
            part.write_bytes(raw_bytes)
        _replace_with_retry(part, p)
    except Exception:
        try:
            part.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    # 升级写成压缩侧车后清理同名旧未压缩副本 避免双份占位
    if use_gz:
        old_raw = p.with_name(strip_replay_suffix(p.name) + REPLAY_SUFFIX)
        if old_raw != p and old_raw.is_file():
            try:
                old_raw.unlink()
            except OSError:
                pass

    update_summary_index(p, payload, base_dir=base_dir)
    return p


def _read_raw_replay_dict(path: Path) -> dict[str, Any] | None:
    if path.name.endswith(".part") or not path.is_file():
        return None
    try:
        raw = path.read_bytes()
        if path.name.endswith(".gz") or raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        data = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError, EOFError):
        return None
    if not isinstance(data, dict) or data.get("sealed") is not True:
        return None
    if data.get("schema_version") != SCHEMA_VERSION:
        return None
    return data


def load_replay_file(
    path: str | Path,
    *,
    normalizer: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    expand_samples: bool = True,
) -> dict[str, Any] | None:
    """读取已封存复盘文件 自动兼容 gz 与普通 json 及列式样本展开"""
    p = Path(path)
    if not p.is_file():
        # 允许调用方传入 .replay.json 时自动回退同名 .replay.json.gz
        if p.name.endswith(REPLAY_SUFFIX):
            alt = p.with_name(strip_replay_suffix(p.name) + REPLAY_GZ_SUFFIX)
            if alt.is_file():
                p = alt
        elif p.name.endswith(REPLAY_GZ_SUFFIX):
            alt = p.with_name(strip_replay_suffix(p.name) + REPLAY_SUFFIX)
            if alt.is_file():
                p = alt
    data = _read_raw_replay_dict(p)
    if data is None:
        return None
    if expand_samples and "samples" not in data and isinstance(data.get("samples_col"), dict):
        data["samples"] = unpack_samples_columnar(data["samples_col"])
    if normalizer is not None:
        return normalizer(data)
    return data


def _resolve_existing_replay_path(path: str | Path) -> Path | None:
    p = Path(path)
    if not p.is_file():
        if p.name.endswith(REPLAY_SUFFIX):
            alt = p.with_name(strip_replay_suffix(p.name) + REPLAY_GZ_SUFFIX)
            if alt.is_file():
                p = alt
        elif p.name.endswith(REPLAY_GZ_SUFFIX):
            alt = p.with_name(strip_replay_suffix(p.name) + REPLAY_SUFFIX)
            if alt.is_file():
                p = alt
    if not p.is_file() or p.name.endswith(".part"):
        return None
    return p


def _summary_index_cache_key(idx_path: Path) -> str:
    return os.path.normcase(os.path.abspath(str(idx_path)))


def _load_summary_index_unlocked(idx_path: Path) -> dict[str, Any]:
    cache_key = _summary_index_cache_key(idx_path)
    try:
        st = idx_path.stat()
    except OSError:
        _SUMMARY_INDEX_CACHE.pop(cache_key, None)
        return {"version": 1, "entries": {}}
    sig = (int(st.st_mtime_ns), int(st.st_size))
    cached = _SUMMARY_INDEX_CACHE.get(cache_key)
    if cached is not None and cached[0] == sig[0] and cached[1] == sig[1]:
        return cached[2]
    try:
        d = json.loads(idx_path.read_text(encoding="utf-8"))
        if isinstance(d, dict) and isinstance(d.get("entries"), dict):
            _SUMMARY_INDEX_CACHE[cache_key] = (sig[0], sig[1], d)
            return d
    except (OSError, ValueError):
        pass
    _SUMMARY_INDEX_CACHE.pop(cache_key, None)
    return {"version": 1, "entries": {}}


def _save_summary_index_unlocked(idx_path: Path, idx: dict[str, Any]) -> None:
    entries = idx["entries"]
    if len(entries) > 600:
        # 仅保留最近更新的 500 条缓存 防止索引膨胀
        keep_keys = sorted(entries.keys(), key=lambda k: int(entries[k].get("mtime_ns") or 0), reverse=True)[:500]
        idx["entries"] = {k: entries[k] for k in keep_keys}
    cache_key = _summary_index_cache_key(idx_path)
    try:
        atomic_write_json(idx_path, idx)
        st = idx_path.stat()
        _SUMMARY_INDEX_CACHE[cache_key] = (int(st.st_mtime_ns), int(st.st_size), idx)
    except OSError:
        _SUMMARY_INDEX_CACHE.pop(cache_key, None)


def update_summary_index(
    replay_path: Path,
    payload: dict[str, Any],
    *,
    base_dir: Path | None = None,
) -> None:
    """将单局轻量摘要写入汇总索引 供多局报告与列表免解压读取"""
    try:
        st = replay_path.stat()
    except OSError:
        return
    key = str(replay_path.resolve())
    entry = {
        "mtime_ns": int(st.st_mtime_ns),
        "size": int(st.st_size),
        "data": extract_light_summary(payload),
    }
    idx_path = summary_index_path(base_dir)
    with _INDEX_LOCK:
        idx = _load_summary_index_unlocked(idx_path)
        idx["entries"][key] = entry
        _save_summary_index_unlocked(idx_path, idx)


def load_replay_summaries(
    paths: Sequence[Path | str],
    *,
    base_dir: Path | None = None,
    normalizer: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """批量读取多个复盘文件的轻量摘要 索引仅加载一次并至多回写一次"""
    if not paths:
        return {}
    candidates: dict[str, tuple[Path, int, int]] = {}
    for raw_p in paths:
        actual = _resolve_existing_replay_path(raw_p)
        if actual is None:
            continue
        try:
            st = actual.stat()
            key = str(actual.resolve())
        except OSError:
            continue
        candidates.setdefault(key, (actual, int(st.st_mtime_ns), int(st.st_size)))
    if not candidates:
        return {}

    idx_path = summary_index_path(base_dir)
    out: dict[str, dict[str, Any]] = {}
    misses: list[tuple[str, Path, int, int]] = []
    with _INDEX_LOCK:
        idx = _load_summary_index_unlocked(idx_path)
        entries = idx["entries"]
        for key, (actual, mtime_ns, size) in candidates.items():
            hit = entries.get(key)
            if (
                isinstance(hit, dict)
                and int(hit.get("mtime_ns") or -1) == mtime_ns
                and int(hit.get("size") or -1) == size
                and isinstance(hit.get("data"), dict)
            ):
                out[key] = dict(hit["data"])
            else:
                misses.append((key, actual, mtime_ns, size))

    if not misses:
        return out

    new_entries: dict[str, dict[str, Any]] = {}
    for key, actual, mtime_ns, size in misses:
        full = load_replay_file(actual, normalizer=normalizer, expand_samples=False)
        if full is None:
            continue
        summary = extract_light_summary(full)
        out[key] = summary
        new_entries[key] = {
            "mtime_ns": mtime_ns,
            "size": size,
            "data": summary,
        }

    if new_entries:
        with _INDEX_LOCK:
            idx = _load_summary_index_unlocked(idx_path)
            idx["entries"].update(new_entries)
            _save_summary_index_unlocked(idx_path, idx)
    return out


def load_replay_summary(
    path: str | Path,
    *,
    base_dir: Path | None = None,
    normalizer: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """按 mtime 与文件大小校验优先从摘要索引秒级读取 未命中时懒回填"""
    res = load_replay_summaries([path], base_dir=base_dir, normalizer=normalizer)
    if not res:
        return None
    return next(iter(res.values()))


def link_replay_to_match(
    match_id: int,
    replay_path: Path | str,
    *,
    base_dir: Path | None = None,
    summary: dict[str, Any] | None = None,
    match_meta: dict[str, Any] | None = None,
) -> Path | None:
    """写入战绩 ID 到已封存复盘文件的轻量索引指针"""
    try:
        mid = int(match_id)
    except (TypeError, ValueError):
        return None
    if mid <= 0:
        return None
    rp = Path(replay_path)
    if not is_replay_filename(rp.name):
        return None
    root = replays_root(base_dir).resolve()
    try:
        rel_name = rp.resolve().relative_to(root).as_posix()
    except ValueError:
        rel_name = rp.name
    if "/" in rel_name or "\\" in rel_name or ".." in rel_name:
        return None
    idx_path = by_match_dir(base_dir) / f"{mid}.json"
    return atomic_write_json(
        idx_path,
        {
            "schema_version": SCHEMA_VERSION,
            "sealed": True,
            "match_id": mid,
            "file": rel_name,
            "linked_at": datetime.now().isoformat(timespec="seconds"),
            "match": match_meta or {},
            "summary": summary or {},
        },
    )


def load_replay_by_match_id(
    match_id: int,
    *,
    base_dir: Path | None = None,
    normalizer: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    try:
        mid = int(match_id)
    except (TypeError, ValueError):
        return None
    if mid <= 0:
        return None
    root = replays_root(base_dir)
    idx_path = by_match_dir(base_dir) / f"{mid}.json"
    if not idx_path.is_file():
        return None
    try:
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    rel = idx.get("file") if isinstance(idx, dict) else None
    if not isinstance(rel, str) or not rel or "/" in rel or "\\" in rel or ".." in rel:
        return None
    target = (root / rel).resolve()
    if target.parent != root.resolve():
        return None
    return load_replay_file(target, normalizer=normalizer)


def match_replay_links(match_ids: Sequence[int] | Any, *, base_dir: Path | None = None) -> dict[int, bool]:
    idx_dir = by_match_dir(base_dir)
    if not idx_dir.is_dir():
        return {}
    wanted: set[int] = set()
    for item in match_ids or ():
        try:
            v = int(item["match_id"] if isinstance(item, dict) else item)
            if v > 0:
                wanted.add(v)
        except (TypeError, ValueError, KeyError):
            continue
    if not wanted:
        return {}
    root = replays_root(base_dir)
    out: dict[int, bool] = {}
    for mid in wanted:
        p = idx_dir / f"{mid}.json"
        if not p.is_file():
            continue
        try:
            idx = json.loads(p.read_text(encoding="utf-8"))
            rel = idx.get("file") if isinstance(idx, dict) else None
            if isinstance(rel, str) and rel and "/" not in rel and "\\" not in rel and ".." not in rel:
                cand = root / rel
                if cand.is_file():
                    out[mid] = True
                elif rel.endswith(REPLAY_SUFFIX) and (root / (strip_replay_suffix(rel) + REPLAY_GZ_SUFFIX)).is_file():
                    out[mid] = True
        except (OSError, ValueError):
            continue
    return out


def load_latest_replay(
    base_dir: Path | None = None,
    *,
    normalizer: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    root = replays_root(base_dir)
    index_path = root / LATEST_INDEX_NAME
    if not index_path.is_file():
        return None
    try:
        idx = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    rel = idx.get("file") if isinstance(idx, dict) else None
    if not isinstance(rel, str) or not rel or "/" in rel or "\\" in rel or ".." in rel:
        return None
    return load_replay_file(root / rel, normalizer=normalizer)


def prune_old_replays(root: Path, keep: int = MAX_REPLAY_FILES) -> None:
    if not root.is_dir():
        return
    files = sorted(
        (p for p in root.iterdir() if p.is_file() and is_replay_filename(p.name)),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    removed_names: set[str] = set()
    removed_keys: set[str] = set()
    for stale in files[keep:]:
        try:
            stale_key = str(stale.resolve())
        except OSError:
            stale_key = ""
        try:
            stale.unlink()
            removed_names.add(stale.name)
            if stale_key:
                removed_keys.add(stale_key)
        except OSError:
            pass
    if removed_names:
        bm_dir = root / BY_MATCH_DIR_NAME
        if bm_dir.is_dir():
            for idx_file in bm_dir.iterdir():
                if not idx_file.is_file() or idx_file.suffix.lower() != ".json":
                    continue
                try:
                    idx_obj = json.loads(idx_file.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                rel = idx_obj.get("file") if isinstance(idx_obj, dict) else None
                if isinstance(rel, str) and rel in removed_names and not (root / rel).is_file():
                    try:
                        idx_file.unlink()
                    except OSError:
                        pass
    if removed_keys:
        idx_path = root / SUMMARY_INDEX_NAME
        if idx_path.is_file():
            with _INDEX_LOCK:
                idx = _load_summary_index_unlocked(idx_path)
                entries = idx["entries"]
                pruned = False
                for k in removed_keys:
                    if entries.pop(k, None) is not None:
                        pruned = True
                if pruned:
                    _save_summary_index_unlocked(idx_path, idx)
