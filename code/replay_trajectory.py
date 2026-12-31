"""赛后小地图轨迹配准 跳伞段分类 隧道位置估算与多源大地图锚点融合模块"""

from __future__ import annotations

import inspect
import math
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

import minimap_vo
from replay_crops import load_map_calibration, try_load_map_register
from replay_io import find_map_backdrop, list_available_map_backdrops, list_map_variants
from replay_telemetry import resolve_map_info

def _obj_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _serialize_anchor(anchor: Any) -> dict[str, Any] | None:
    to_dict = getattr(anchor, "to_replay_dict", None)
    if callable(to_dict):
        res = to_dict()
        if isinstance(res, dict):
            return res
    t = _obj_field(anchor, "t")
    if t is None:
        t = _obj_field(anchor, "t_sec")
    if t is None:
        return None
    xy = _obj_field(anchor, "player_xy")
    if xy is None:
        xy = _obj_field(anchor, "xy")
    safe_zone = _obj_field(anchor, "safe_zone")
    if safe_zone is not None and not isinstance(safe_zone, dict):
        safe_zone = {
            "cx": float(_obj_field(safe_zone, "cx")),
            "cy": float(_obj_field(safe_zone, "cy")),
            "r": float(_obj_field(safe_zone, "r")),
        }
    out: dict[str, Any] = {
        "t": round(float(t), 3),
        "segment_id": int(_obj_field(anchor, "segment_id", 0) or 0),
        "player_xy": [round(float(xy[0]), 5), round(float(xy[1]), 5)] if xy is not None and len(xy) >= 2 else None,
        "safe_zone": safe_zone,  # 未观测到毒圈边缘时诚实保留 None
    }
    teammates = _obj_field(anchor, "teammates_xy")
    if isinstance(teammates, (list, tuple)) and teammates:
        out["teammates_xy"] = [[round(float(p[0]), 5), round(float(p[1]), 5)] for p in teammates if p is not None and len(p) >= 2]
    zoomed = _obj_field(anchor, "zoomed")
    if zoomed is not None:
        out["zoomed"] = bool(zoomed)
    conf = _obj_field(anchor, "conf")
    if conf is not None:
        out["conf"] = round(float(conf), 4)
    return out


def _find_nearby_minimap_for_fullmap(
    t_fm: float,
    seg_id: int,
    frames_96: Sequence[np.ndarray | bytes],
    vo_steps: Sequence[minimap_vo.VoStep],
    *,
    skydive_mask: Sequence[bool] | None = None,
    headings_deg: Sequence[float | None] | None = None,
    max_dt: float = 6.0,
) -> tuple[np.ndarray | bytes | None, float | None]:
    """为 M 帧查找同段 ±6s 内最邻近的有效 96x96 小地图帧与朝向，供自中心核验根除队友误认。"""
    n = min(len(frames_96), len(vo_steps))
    best_dt = max_dt + 1e-6
    best_idx: int | None = None
    for i in range(n):
        if int(vo_steps[i].segment_id) != int(seg_id):
            continue
        if skydive_mask is not None and i < len(skydive_mask) and skydive_mask[i]:
            continue
        if frames_96[i] is None:
            continue
        dt = abs(float(vo_steps[i].t) - float(t_fm))
        if dt <= best_dt:
            best_dt = dt
            best_idx = i
    if best_idx is None:
        return None, None
    hdg = None
    if headings_deg is not None and best_idx < len(headings_deg) and headings_deg[best_idx] is not None:
        hdg = float(headings_deg[best_idx])
    elif vo_steps[best_idx].heading_deg is not None:
        hdg = float(vo_steps[best_idx].heading_deg)
    return frames_96[best_idx], hdg


def _classify_true_skydive_mask(
    vo_steps: Sequence[minimap_vo.VoStep],
    raw_mask: Sequence[bool] | None,
    *,
    min_mid_skydive_sec: float = 6.0,
) -> list[bool] | None:
    """区分真正的跳伞阶段与局内短时小地图遮挡（开背包/舔盒/按M/闪白）。

    仅保留：
    1) 每个存活段段首首次落地前的连续无小地图帧（真正开局/复活跳伞）；
    2) 落地后持续 >= min_mid_skydive_sec 的连续无小地图段（跳塔起飞/末段过场）。
    落地后 0.5–5.9 秒的短时遮挡不再标为 skydive，交由后续 GPS 隧道估算平滑衔接。
    """
    if raw_mask is None or len(raw_mask) != len(vo_steps):
        return list(raw_mask) if raw_mask is not None else None
    n = len(vo_steps)
    out = [False] * n
    i = 0
    while i < n:
        seg = int(vo_steps[i].segment_id)
        seg_start = i
        while i < n and int(vo_steps[i].segment_id) == seg:
            i += 1
        seg_end = i
        first_visible = next((k for k in range(seg_start, seg_end) if not raw_mask[k]), None)
        if first_visible is None:
            for k in range(seg_start, seg_end):
                out[k] = True
            continue
        # 段首落地前：真正跳伞
        for k in range(seg_start, first_visible):
            out[k] = True
        # 落地之后 仅中途起飞且后续重新落地才标为跳伞 末尾掉线或报错过场留作 lost
        k = first_visible
        while k < seg_end:
            if not raw_mask[k]:
                k += 1
                continue
            r_start = k
            while k < seg_end and raw_mask[k]:
                k += 1
            r_end = k
            if r_end >= seg_end:
                continue
            t0 = float(vo_steps[r_start - 1].t) if r_start > seg_start else float(vo_steps[r_start].t)
            t1 = float(vo_steps[r_end].t)
            if (t1 - t0) >= min_mid_skydive_sec:
                for m in range(r_start, r_end):
                    out[m] = True
    return out


def _bridge_gps_tunnel_estimates(
    track_points: list[dict[str, Any]],
    *,
    max_gap_sec: float = 15.0,
    max_speed_norm_per_sec: float = 0.018,
    stationary_occlusion_max_dist: float = 0.016,
    stationary_occlusion_max_sec: float = 25.0,
) -> list[dict[str, Any]]:
    """同存活段短断档估算 并纠偏落地后站桩开背包或舔盒被误标跳伞的片段"""
    n = len(track_points)
    if n < 3:
        return track_points
    i = 0
    while i < n:
        seg = int(track_points[i].get("segment_id", 0))
        seg_start = i
        while i < n and int(track_points[i].get("segment_id", 0)) == seg:
            i += 1
        seg_end = i
        valid_idxs = [
            k
            for k in range(seg_start, seg_end)
            if isinstance(track_points[k].get("minimap_xy"), (list, tuple))
            and len(track_points[k]["minimap_xy"]) == 2
            and track_points[k].get("minimap_state") not in ("lost", "skydive")
        ]
        for a, b in zip(valid_idxs, valid_idxs[1:]):
            if b <= a + 1:
                continue
            ta = float(track_points[a]["t"])
            tb = float(track_points[b]["t"])
            dt = tb - ta
            if dt <= 0.0:
                continue
            xa, ya = float(track_points[a]["minimap_xy"][0]), float(track_points[a]["minimap_xy"][1])
            xb, yb = float(track_points[b]["minimap_xy"][0]), float(track_points[b]["minimap_xy"][1])
            dist = math.hypot(xb - xa, yb - ya)
            has_skydive = any(track_points[k].get("minimap_state") == "skydive" for k in range(a + 1, b))
            if has_skydive:
                # 落地后中途无小地图且前后几乎原地未动 判定为开背包或舔盒遮挡 否则保留真实跳塔跳伞
                if dt > stationary_occlusion_max_sec or dist > stationary_occlusion_max_dist:
                    continue
            else:
                if dt > max_gap_sec or dist / max(dt, 0.25) > max_speed_norm_per_sec:
                    continue
            for k in range(a + 1, b):
                tk = float(track_points[k]["t"])
                u = max(0.0, min(1.0, (tk - ta) / dt))
                track_points[k]["minimap_xy"] = [round(xa + (xb - xa) * u, 5), round(ya + (yb - ya) * u, 5)]
                track_points[k]["minimap_state"] = "estimated"
                track_points[k]["minimap_conf"] = 0.25
    return track_points


def register_sealed_trajectory(
    *,
    frames_96: Sequence[np.ndarray | bytes],
    vo_steps: Sequence[minimap_vo.VoStep],
    fullmap_frames: Sequence[dict[str, Any]] = (),
    skydive_mask: Sequence[bool] | None = None,
    headings_deg: Sequence[float | None] | None = None,
    minimap_rotate: bool | None = None,
    ring_t_secs: Sequence[float] | None = None,
    ring_clock_secs: Sequence[int | None] | None = None,
    ring_closings: Sequence[bool] | None = None,
    ring_phases: Sequence[int | None] | None = None,
    map_slug: str | None = None,
    base_dir: Path | None = None,
    out_meta: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """热插拔桥接 code/map_register.py：跨 6 图盲认与变体择优 + M 锚点硬种子 + 小地图配准 + 零 M 键安全区重建。"""
    mod = try_load_map_register()
    if mod is None:
        return [], []

    # 绝不把 None 强转为 False：未显式提供时直接继承 VO 自动判别的旋转模式
    eff_rotate: bool | None = minimap_rotate
    if eff_rotate is None:
        eff_rotate = next((st.minimap_rotate for st in vo_steps if getattr(st, "minimap_rotate", None) is not None), None)

    # P1-1：缺失 map_slug 时跨 6 图自动盲认；已有主图（含中文图名）先规范化为英文 slug 再择优变体底图
    eff_slug = map_slug
    if eff_slug and "__" not in str(eff_slug):
        norm_s, _ = resolve_map_info({"match": {"map": str(eff_slug)}})
        if norm_s:
            eff_slug = norm_s
    id_fn = getattr(mod, "identify_map_from_minimap", None)
    raw_calib_all: dict[str, Any] | None = None
    if callable(id_fn) and frames_96 and vo_steps:
        load_all_fn = getattr(mod, "load_map_calibration", None)
        if callable(load_all_fn):
            try:
                raw_calib_all = load_all_fn()
            except Exception:
                raw_calib_all = None
        if not eff_slug:
            cands = list_available_map_backdrops(base_dir=base_dir)
            if len(cands) >= 1:
                best_s, best_sc = id_fn(
                    frames_96,
                    vo_steps,
                    cands,
                    raw_calib_all,
                    headings_deg=headings_deg,
                    minimap_rotate=eff_rotate,
                )
                if best_s:
                    eff_slug = str(best_s)
                    if out_meta is not None:
                        out_meta["map_id_score"] = float(best_sc)
        if eff_slug:
            var_cands = list_map_variants(eff_slug, base_dir=base_dir)
            if len(var_cands) >= 2:
                best_v, best_vsc = id_fn(
                    frames_96,
                    vo_steps,
                    var_cands,
                    raw_calib_all,
                    headings_deg=headings_deg,
                    minimap_rotate=eff_rotate,
                    is_variant_check=True,
                )
                if best_v:
                    eff_slug = str(best_v)
                    if out_meta is not None:
                        out_meta["variant_id_score"] = float(best_vsc)

    if not eff_slug:
        return [], []
    map_calib = load_map_calibration(eff_slug, base_dir=base_dir)
    atlas_path = find_map_backdrop(eff_slug, base_dir=base_dir)
    if atlas_path is None and "__" in eff_slug:
        atlas_path = find_map_backdrop(eff_slug.split("__", 1)[0], base_dir=base_dir)
    if map_calib is None or atlas_path is None:
        return [], []

    pyr_cls = getattr(mod, "MapAtlasPyramid", None)
    if pyr_cls is not None and callable(getattr(pyr_cls, "from_image", None)):
        try:
            atlas_ref: Any = pyr_cls.from_image(atlas_path)
        except Exception:
            return [], []
    else:
        try:
            raw_a = Path(atlas_path).read_bytes()
        except OSError:
            raw_a = b""
        atlas_ref = cv2.imdecode(np.frombuffer(raw_a, dtype=np.uint8), cv2.IMREAD_COLOR) if raw_a else None
        if atlas_ref is None or atlas_ref.size == 0:
            return [], []

    if out_meta is not None:
        out_meta["resolved_map_slug"] = eff_slug
        out_meta["atlas_ref"] = atlas_ref
        out_meta["map_calib"] = map_calib

    # 先按可用缩圈时钟与圈号划分安全区轮次窗口，仅纳入 ring_closing 非空的真实局内观测帧（绝不把 None 伪造成等待态 False）
    ring_windows: list[Any] = []
    infer_win_fn = getattr(mod, "infer_ring_windows_from_clock", None)
    if (
        callable(infer_win_fn)
        and ring_t_secs is not None
        and ring_clock_secs is not None
        and ring_closings is not None
        and len(ring_t_secs) >= 2
    ):
        obs_t: list[float] = []
        obs_clk: list[int | None] = []
        obs_cls: list[bool] = []
        obs_ph: list[int | None] = []
        n_r = min(len(ring_t_secs), len(ring_clock_secs), len(ring_closings))
        for ri in range(n_r):
            rc_val = ring_closings[ri]
            if rc_val is None:
                continue
            obs_t.append(float(ring_t_secs[ri]))
            obs_clk.append(ring_clock_secs[ri])
            obs_cls.append(bool(rc_val))
            obs_ph.append(ring_phases[ri] if (ring_phases is not None and ri < len(ring_phases)) else None)
        if len(obs_t) >= 2:
            ring_windows = list(
                infer_win_fn(
                    obs_t,
                    obs_clk,
                    obs_cls,
                    ring_phases=obs_ph,
                )
                or []
            )

    def _round_for_t(t_val: float) -> int | None:
        for rw in ring_windows:
            if float(rw.t_start) <= t_val <= float(rw.t_end):
                return int(rw.round_idx)
        return None

    raw_anchors: list[Any] = []
    serialized_anchors: list[dict[str, Any]] = []
    extract_fn = getattr(mod, "extract_fullmap_anchor", None)
    if callable(extract_fn):
        try:
            ext_params = inspect.signature(extract_fn).parameters
        except (TypeError, ValueError):
            ext_params = {}
        for fm in fullmap_frames:
            img_data = fm.get("jpeg") if isinstance(fm, dict) else None
            if not img_data:
                continue
            t_fm = float(fm["t"])
            seg_fm = int(fm.get("segment_id", 0))
            ext_kwargs: dict[str, Any] = {}
            if "nearby_minimap_96" in ext_params:
                nb_mm, nb_hdg = _find_nearby_minimap_for_fullmap(
                    t_fm,
                    seg_fm,
                    frames_96,
                    vo_steps,
                    skydive_mask=skydive_mask,
                    headings_deg=headings_deg,
                    max_dt=6.0,
                )
                if nb_mm is not None:
                    ext_kwargs["nearby_minimap_96"] = nb_mm
                if "nearby_heading_deg" in ext_params and nb_hdg is not None:
                    ext_kwargs["nearby_heading_deg"] = nb_hdg
            if "minimap_rotate" in ext_params and eff_rotate is not None:
                ext_kwargs["minimap_rotate"] = bool(eff_rotate)
            if "ring_phase" in ext_params:
                rp_fm = _round_for_t(t_fm)
                # 若落在轮次切换边界 ±8s 内（新圈已切出而 wait_streak 尚未满 6 帧），交由 extract_fullmap_anchor 凭实测半径自动吸附精确圈号
                near_boundary = any(abs(t_fm - float(rw.t_end)) <= 8.0 for rw in ring_windows)
                if rp_fm is not None and not near_boundary:
                    ext_kwargs["ring_phase"] = rp_fm
            anc = extract_fn(img_data, t_fm, seg_fm, atlas_ref, map_calib, **ext_kwargs)
            if anc is not None:
                raw_anchors.append(anc)
                s_anc = _serialize_anchor(anc)
                if s_anc is not None:
                    if isinstance(s_anc.get("safe_zone"), dict):
                        if "ring_phase" in ext_kwargs:
                            s_anc["safe_zone"].setdefault("round", int(ext_kwargs["ring_phase"]))
                        else:
                            radii_fn = getattr(mod, "get_known_ring_radii_norm", None)
                            if callable(radii_fn) and s_anc["safe_zone"].get("r") is not None:
                                r_obs = float(s_anc["safe_zone"]["r"])
                                known_r = radii_fn(map_calib)
                                if known_r:
                                    best_rk, best_rv = min(known_r.items(), key=lambda kv: abs(kv[1] - r_obs))
                                    if abs(best_rv - r_obs) / max(best_rv, 1e-6) <= 0.12:
                                        s_anc["safe_zone"].setdefault("round", int(best_rk))
                    serialized_anchors.append(s_anc)

    # 始终将已有 M 锚点作为 seed_anchors 传入小地图配准，防止开局按两次 M 后半场长达十余分钟失锁
    mosaic_fn = getattr(mod, "register_vo_mosaic_to_map", None)
    mosaic_anchors: list[Any] = []
    all_anchors: list[Any] = list(raw_anchors)
    if frames_96 and vo_steps and callable(mosaic_fn):
        mosaic_kwargs: dict[str, Any] = {"max_anchors": 16}
        try:
            params = inspect.signature(mosaic_fn).parameters
            if "headings_deg" in params and headings_deg is not None:
                mosaic_kwargs["headings_deg"] = headings_deg
            if "minimap_rotate" in params:
                mosaic_kwargs["minimap_rotate"] = eff_rotate
            if "seed_anchors" in params and raw_anchors:
                mosaic_kwargs["seed_anchors"] = raw_anchors
        except (TypeError, ValueError):
            pass
        mosaic_anchors = list(mosaic_fn(frames_96, vo_steps, atlas_ref, map_calib, **mosaic_kwargs) or [])
        all_anchors.extend(mosaic_anchors)

    fuse_fn = getattr(mod, "fuse_vo_and_anchors", None)
    track_points: list[dict[str, Any]] = []
    eff_skydive_mask = _classify_true_skydive_mask(vo_steps, skydive_mask)
    if vo_steps and callable(fuse_fn):
        fused = list(fuse_fn(vo_steps, all_anchors, map_calib, skydive_mask=eff_skydive_mask) or [])

        # 零 M 键确定性安全区重建：仅在存在验证通过的视觉证据时补齐无 M 键轮次，绝不覆盖已有 M 真圈
        recon_fn = getattr(mod, "reconstruct_safe_zones_from_minimap", None)
        attach_fn = getattr(mod, "attach_safe_zones_to_track", None)
        if (
            fused
            and ring_windows
            and frames_96
            and callable(recon_fn)
            and hasattr(fused[0], "minimap_xy")
        ):
            fm_objs = [a for a in raw_anchors if hasattr(a, "viewport_norm")]
            ma_objs = [a for a in mosaic_anchors if hasattr(a, "sz4k")]
            reconstructed = list(
                recon_fn(
                    frames_96,
                    fused,
                    vo_steps,
                    atlas_ref,
                    map_calib,
                    ring_windows=ring_windows,
                    anchors=ma_objs,
                    fullmap_anchors=fm_objs,
                    headings_deg=headings_deg,
                    minimap_rotate=eff_rotate,
                )
                or []
            )
            if reconstructed:
                if callable(attach_fn):
                    fused = list(attach_fn(fused, reconstructed, overwrite_existing=False) or fused)
                for sz in reconstructed:
                    # 若本轮尚无 M 键安全区锚点，将重建真圈写入 fullmap_anchors（player_xy=None 防画伪 M 菱形）
                    has_existing = any(
                        a.get("safe_zone") is not None
                        and float(sz.t_start) <= float(a.get("t", -1.0)) <= float(sz.t_end)
                        for a in serialized_anchors
                    )
                    if not has_existing:
                        seg_match = next(
                            (int(st.segment_id) for st in vo_steps if float(sz.t_start) <= float(st.t) <= float(sz.t_end)),
                            int(vo_steps[0].segment_id),
                        )
                        serialized_anchors.append(
                            {
                                "t": round(float(sz.t_start), 3),
                                "segment_id": seg_match,
                                "player_xy": None,
                                "safe_zone": sz.to_safe_zone_dict(),
                                "source": str(sz.source),
                            }
                        )
                serialized_anchors.sort(key=lambda a: float(a.get("t") or 0.0))

        if out_meta is not None:
            out_meta["fused_objs"] = fused
            out_meta["anchors_objs"] = [a for a in mosaic_anchors if hasattr(a, "sz4k")]

        for idx, pt in enumerate(fused):
            xy = _obj_field(pt, "minimap_xy")
            if xy is None:
                xy = _obj_field(pt, "xy")
            st = _obj_field(pt, "minimap_state") or _obj_field(pt, "state") or ("locked" if xy is not None else "lost")
            t_val = _obj_field(pt, "t")
            if t_val is None and idx < len(vo_steps):
                t_val = vo_steps[idx].t
            seg_val = _obj_field(pt, "segment_id")
            if seg_val is None and idx < len(vo_steps):
                seg_val = vo_steps[idx].segment_id
            conf_val = _obj_field(pt, "minimap_conf")
            if conf_val is None:
                conf_val = _obj_field(pt, "conf")
            t_num = float(t_val or 0.0)
            track_points.append(
                {
                    "t": t_num,
                    "segment_id": int(seg_val or 0),
                    "minimap_xy": [round(float(xy[0]), 5), round(float(xy[1]), 5)] if xy is not None and len(xy) >= 2 and st not in ("lost", "skydive") else None,
                    "minimap_conf": round(float(conf_val), 4) if conf_val is not None else None,
                    "minimap_state": str(st),
                    "safe_zone": _obj_field(pt, "safe_zone"),
                    "ring_phase": _round_for_t(t_num),
                }
            )
        _bridge_gps_tunnel_estimates(track_points)
    return track_points, serialized_anchors

