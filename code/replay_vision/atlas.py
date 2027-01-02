"""底图官方标定 多尺度金字塔缓存与掩码归一化互相关基础原语"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import threading
from typing import Any, Sequence

import cv2
import numpy as np

from paths import CONFIG_DIR
from .inmatch_hud import resolve_bars
from .minimap_vo import VoStep, derotate_minimap_96

DEFAULT_CALIB_PATH = CONFIG_DIR / "crnn_hud" / "map_calibration.json"
FULLMAP_CROP_SIZE = 512
_ATLAS_PYR_CACHE: OrderedDict[tuple[str, int], "MapAtlasPyramid"] = OrderedDict()
_ATLAS_PYR_CACHE_MAX = 1
_ATLAS_PYR_LOCK = threading.Lock()


def clear_atlas_pyramid_cache() -> int:
    """清空底图多尺度金字塔进程缓存并返回释放条目数"""
    with _ATLAS_PYR_LOCK:
        count = len(_ATLAS_PYR_CACHE)
        _ATLAS_PYR_CACHE.clear()
        return count


def _to_sobel_mag_f32(img: np.ndarray) -> np.ndarray:
    """计算对比度归一化 Sobel 梯度幅值 支撑雪地与暗夜光照不变匹配"""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) if img.ndim == 3 else img.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    scale = 255.0 / max(float(np.percentile(mag, 99)), 1.0)
    return np.clip(mag * scale, 0.0, 255.0).astype(np.float32)


@dataclass(frozen=True)
class RingWindow:
    round_idx: int
    t_start: float
    t_close: float | None
    t_end: float


@dataclass(frozen=True)
class ReconstructedSafeZone:
    round_idx: int
    t_start: float
    t_end: float
    cx: float
    cy: float
    r: float
    source: str
    conf: float
    arc_frames: int = 0
    ray_inliers: int = 0

    def to_safe_zone_dict(self) -> dict[str, Any]:
        return {
            "cx": round(float(self.cx), 4),
            "cy": round(float(self.cy), 4),
            "r": round(float(self.r), 4),
            "round": int(self.round_idx),
            "source": str(self.source),
            "conf": round(float(self.conf), 4),
        }


@dataclass(frozen=True)
class FullMapAnchor:
    t: float
    segment_id: int
    player_xy: tuple[float, float] | None
    teammates_xy: list[tuple[float, float]]
    safe_zone: dict[str, float] | None
    zoomed: bool
    conf: float
    viewport_norm: tuple[float, float, float, float]
    teammates_hues_deg: list[float] | None = None

    def to_replay_dict(self) -> dict[str, Any]:
        return {
            "t": round(float(self.t), 3),
            "segment_id": int(self.segment_id),
            "player_xy": [round(float(self.player_xy[0]), 4), round(float(self.player_xy[1]), 4)]
            if self.player_xy is not None
            else None,
            "teammates_xy": [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in self.teammates_xy],
            "teammates_hues_deg": [round(float(h) % 360.0, 1) for h in self.teammates_hues_deg]
            if self.teammates_hues_deg is not None
            else None,
            "safe_zone": {
                "cx": round(float(self.safe_zone["cx"]), 4),
                "cy": round(float(self.safe_zone["cy"]), 4),
                "r": round(float(self.safe_zone["r"]), 4),
            }
            if self.safe_zone is not None
            else None,
            "zoomed": bool(self.zoomed),
        }


@dataclass(frozen=True)
class MapAnchor:
    t: float
    segment_id: int
    xy: tuple[float, float]
    conf: float
    source: str
    frame_idx: int | None = None
    sz4k: float | None = None
    safe_zone: dict[str, float] | None = None


@dataclass(frozen=True)
class MapTrackPoint:
    t: float
    segment_id: int
    minimap_xy: tuple[float, float] | None
    minimap_conf: float
    minimap_state: str
    safe_zone: dict[str, float] | None = None


def _static_geom_mask(sz: int, *, circular_outer: bool, center_frac: float = 0.14, border_frac: float = 0.05) -> np.ndarray:
    """构造单尺度各帧共享的静态几何地形掩码"""
    mask = np.ones((sz, sz), dtype=np.uint8)
    yy, xx = np.mgrid[0:sz, 0:sz]
    c = (sz - 1) / 2.0
    rr = np.hypot(xx - c, yy - c)
    if center_frac > 0.0:
        mask[rr < sz * center_frac] = 0
    if circular_outer:
        mask[rr > sz * 0.45] = 0
    pad = max(2, int(round(sz * border_frac)))
    if sz > 2 * pad:
        mask[:pad, :] = 0
        mask[-pad:, :] = 0
        mask[:, :pad] = 0
        mask[:, -pad:] = 0
    return mask


class MapAtlasPyramid:
    """可复用多分辨率底图金字塔缓存 预计算二五六档局部能量与惰性梯度"""

    def __init__(
        self,
        bgr_256: np.ndarray,
        bgr_512: np.ndarray,
        bgr_1024: np.ndarray,
        gray_256: np.ndarray,
        gray_512: np.ndarray,
        gray_1024: np.ndarray,
    ) -> None:
        self.bgr_256 = bgr_256
        self.bgr_512 = bgr_512
        self.bgr_1024 = bgr_1024
        self.gray_256 = gray_256
        self.gray_512 = gray_512
        self.gray_1024 = gray_1024
        self._bgr_256_f32 = tuple(bgr_256[:, :, ch].astype(np.float32) for ch in range(3))
        self._grad_256: np.ndarray | None = None
        self._grad_512: np.ndarray | None = None
        self._var256_cache: dict[tuple[str, int, bool], tuple[tuple[np.ndarray, ...], float]] = {}

    @property
    def grad_256(self) -> np.ndarray:
        if self._grad_256 is None:
            self._grad_256 = _to_sobel_mag_f32(self.gray_256)
        return self._grad_256

    @property
    def grad_512(self) -> np.ndarray:
        if self._grad_512 is None:
            self._grad_512 = _to_sobel_mag_f32(self.gray_512)
        return self._grad_512

    def get_inv_std_256(self, is_bgr: bool | str, sz: int, circular_outer: bool) -> tuple[tuple[np.ndarray, ...], float]:
        """按模式与模板尺寸缓存二五六档局部逆标准差图 加速单次互相关"""
        if isinstance(is_bgr, str):
            mode = is_bgr
        else:
            mode = "bgr" if is_bgr else "gray"
        key = (mode, int(sz), bool(circular_outer))
        hit = self._var256_cache.get(key)
        if hit is not None:
            return hit
        m_u8 = _static_geom_mask(sz, circular_outer=circular_outer)
        m = m_u8.astype(np.float32)
        m_area = max(float(m.sum()), 1.0)
        if mode == "bgr":
            channels = self._bgr_256_f32
        elif mode == "grad":
            channels = (self.grad_256,)
        else:
            channels = (self.gray_256,)
        inv_stds: list[np.ndarray] = []
        for im in channels:
            i_sum = cv2.matchTemplate(im, m, cv2.TM_CCORR)
            i2_sum = cv2.matchTemplate(im * im, m, cv2.TM_CCORR)
            var = np.maximum(i2_sum - (i_sum * i_sum) / m_area, 1.0)
            inv_stds.append((1.0 / np.sqrt(var)).astype(np.float32))
        val = (tuple(inv_stds), m_area)
        self._var256_cache[key] = val
        return val

    @classmethod
    def from_image(
        cls,
        atlas_input: np.ndarray | str | Path | "MapAtlasPyramid",
        *,
        use_cache: bool = True,
    ) -> "MapAtlasPyramid":
        if isinstance(atlas_input, MapAtlasPyramid):
            return atlas_input
        cache_key: tuple[str, int] | None = None
        if isinstance(atlas_input, (str, Path)):
            fp = Path(atlas_input)
            try:
                st = fp.stat()
                cache_key = (str(fp.resolve()), int(st.st_mtime_ns))
            except OSError:
                cache_key = None
            if cache_key is not None:
                with _ATLAS_PYR_LOCK:
                    cached = _ATLAS_PYR_CACHE.get(cache_key)
                    if cached is not None:
                        _ATLAS_PYR_CACHE.move_to_end(cache_key)
                        return cached
            # 走字节解码读取底图 兼容 Windows 中文目录路径
            try:
                raw_buf = fp.read_bytes()
            except OSError:
                raw_buf = b""
            img = cv2.imdecode(np.frombuffer(raw_buf, dtype=np.uint8), cv2.IMREAD_UNCHANGED) if raw_buf else None
            if img is None or img.size == 0:
                raise FileNotFoundError(f"Failed to read map atlas image: {atlas_input}")
        else:
            img = np.asarray(atlas_input)

        if img.ndim == 2:
            bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.ndim == 3 and img.shape[2] == 4:
            # 清理原图首行首列透明打包边 防止降采样边缘黑线干扰配准
            bgr = img[:, :, :3].copy()
            alpha = img[:, :, 3]
            if bgr.shape[0] > 1 and int((alpha[0, :] == 0).sum()) > bgr.shape[1] // 2:
                bgr[0, :] = bgr[1, :]
            if bgr.shape[1] > 1 and int((alpha[:, 0] == 0).sum()) > bgr.shape[0] // 2:
                bgr[:, 0] = bgr[:, 1]
        elif img.ndim == 3 and img.shape[2] == 3:
            bgr = img
        else:
            raise ValueError(f"Unsupported map atlas shape: {img.shape}")

        if bgr.dtype != np.uint8:
            bgr = np.clip(bgr, 0, 255).astype(np.uint8)
        bgr_1024 = cv2.resize(bgr, (1024, 1024), interpolation=cv2.INTER_AREA) if bgr.shape[:2] != (1024, 1024) else bgr
        bgr_512 = cv2.resize(bgr_1024, (512, 512), interpolation=cv2.INTER_AREA)
        bgr_256 = cv2.resize(bgr_512, (256, 256), interpolation=cv2.INTER_AREA)
        gray_1024 = cv2.cvtColor(bgr_1024, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray_512 = cv2.cvtColor(bgr_512, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray_256 = cv2.cvtColor(bgr_256, cv2.COLOR_BGR2GRAY).astype(np.float32)
        pyr = cls(
            bgr_256=bgr_256,
            bgr_512=bgr_512,
            bgr_1024=bgr_1024,
            gray_256=gray_256,
            gray_512=gray_512,
            gray_1024=gray_1024,
        )
        if use_cache and cache_key is not None:
            with _ATLAS_PYR_LOCK:
                _ATLAS_PYR_CACHE[cache_key] = pyr
                _ATLAS_PYR_CACHE.move_to_end(cache_key)
                while len(_ATLAS_PYR_CACHE) > _ATLAS_PYR_CACHE_MAX:
                    _ATLAS_PYR_CACHE.popitem(last=False)
        return pyr


def load_map_calibration(path: str | Path | None = None) -> dict[str, Any]:
    """加载统一地图标定配置 含官方世界坐标边界与安全区半径"""
    fp = Path(path) if path is not None else DEFAULT_CALIB_PATH
    return json.loads(fp.read_text(encoding="utf-8"))


def resolve_map_calib(calib_or_entry: dict[str, Any] | None, map_key: str | None = None) -> dict[str, Any]:
    """兼容整表与单图条目 解析指定地图或变体对应标定字典"""
    if not calib_or_entry:
        return {}
    if "maps" in calib_or_entry and isinstance(calib_or_entry["maps"], dict):
        maps = calib_or_entry["maps"]
        if map_key:
            mk = str(map_key).strip().lower()
            if mk in maps:
                return maps[mk]
            for entry in maps.values():
                if (
                    str(entry.get("map_code") or "").lower() == mk
                    or str(entry.get("map_name") or "").lower() == mk
                    or str(entry.get("map_name_zh") or "").lower() == mk
                ):
                    return entry
                for var in entry.get("variants") or ():
                    if isinstance(var, dict) and (
                        str(var.get("slug") or "").lower() == mk
                        or str(var.get("map_code") or "").lower() == mk
                    ):
                        return entry
        return {}
    return calib_or_entry


def get_known_ring_radii_norm(map_calib: dict[str, Any] | None, map_key: str | None = None) -> dict[int, float]:
    """返回指定地图已核实的各轮归一化安全区半径字典"""
    entry = resolve_map_calib(map_calib, map_key)
    raw = entry.get("ring_radii_norm")
    out: dict[int, float] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            if v is None:
                continue
            try:
                rnd = int(k)
                rv = float(v)
            except (TypeError, ValueError):
                continue
            if rnd >= 1 and rv > 0.0:
                out[rnd] = rv
    if out:
        return out
    raw_u = entry.get("ring_radii_units")
    span_u = float(entry.get("span_units") or 0.0)
    if isinstance(raw_u, dict) and span_u > 1.0:
        for k, v in raw_u.items():
            if v is None:
                continue
            try:
                rnd = int(k)
                rv = float(v) / span_u
            except (TypeError, ValueError):
                continue
            if rnd >= 1 and rv > 0.0:
                out[rnd] = rv
    return out


def get_ring_radius_norm(
    map_calib: dict[str, Any] | None,
    ring_phase: int | None,
    map_key: str | None = None,
) -> float | None:
    if ring_phase is None:
        return None
    known = get_known_ring_radii_norm(map_calib, map_key)
    return known.get(int(ring_phase))


def _is_color_frame_fast(frame: np.ndarray | bytes | bytearray | memoryview | None) -> bool:
    if frame is None:
        return False
    if isinstance(frame, np.ndarray):
        return frame.ndim == 3 and frame.shape[2] == 3
    return isinstance(frame, (bytes, bytearray, memoryview))


def _rect_from_bars(h: int, w: int, resolved: tuple[float, float, float, float] | None) -> tuple[int, int, int, int]:
    """将左右上下四边黑边比例换算为有效游戏画面像素矩形"""
    if resolved is None:
        return 0, 0, w, h
    # 严格遵守统一四元组顺序 左 上 右 下 与 screen_cropper 和底座保持一致
    bl, bt, br, bb = resolved
    x0 = max(0, min(w - 1, int(round(bl * w))))
    x1 = max(x0 + 1, min(w, int(round((1.0 - br) * w))))
    y0 = max(0, min(h - 1, int(round(bt * h))))
    y1 = max(y0 + 1, min(h, int(round((1.0 - bb) * h))))
    return x0, y0, x1 - x0, y1 - y0


def _active_game_rect(frame_bgr: np.ndarray, *, aspect: str | float | None = None, bars: Any = "auto") -> tuple[int, int, int, int]:
    h, w = frame_bgr.shape[:2]
    _, resolved = resolve_bars(frame_bgr, aspect=aspect, bars=bars)
    return _rect_from_bars(h, w, resolved)


def _to_gray_slice(patch: np.ndarray) -> np.ndarray:
    if patch.ndim == 2:
        return patch
    return cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)


def _decode_bgr_input(img_in: np.ndarray | bytes | bytearray | memoryview | None) -> np.ndarray | None:
    if img_in is None:
        return None
    if isinstance(img_in, (bytes, bytearray, memoryview)):
        buf = np.frombuffer(img_in, dtype=np.uint8)
        if buf.size == 0:
            return None
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return img if (img is not None and img.size > 0) else None
    arr = np.asarray(img_in)
    if arr.size == 0:
        return None
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.ndim != 3 or arr.shape[2] != 3:
        return None
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _decode_minimap_keep_mode(
    frame: np.ndarray | bytes | bytearray | memoryview | None,
) -> tuple[np.ndarray | None, bool]:
    """解码小地图帧 彩色帧保留三通道 灰度帧维持单通道"""
    if frame is None:
        return None, False
    if isinstance(frame, (bytes, bytearray, memoryview)):
        buf = np.frombuffer(frame, dtype=np.uint8)
        if buf.size == 0:
            return None, False
        img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if img is None or img.size == 0:
            return None, False
    else:
        img = np.asarray(frame)
        if img.size == 0:
            return None, False
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    is_bgr = bool(img.ndim == 3 and img.shape[2] == 3)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.shape[0] != 96 or img.shape[1] != 96:
        img = cv2.resize(img, (96, 96), interpolation=cv2.INTER_AREA)
    return img, is_bgr


def _derotate_any_96(img_96: np.ndarray, heading_deg: float) -> np.ndarray:
    if img_96.ndim == 2:
        return derotate_minimap_96(img_96, heading_deg)
    c = (img_96.shape[1] - 1) / 2.0
    rot_mat = cv2.getRotationMatrix2D((c, c), -float(heading_deg), 1.0)
    return cv2.warpAffine(
        img_96,
        rot_mat,
        (img_96.shape[1], img_96.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def _build_terrain_mask(
    img: np.ndarray,
    *,
    mask_center_frac: float = 0.0,
    border_frac: float = 0.04,
    circular_outer: bool = False,
) -> np.ndarray:
    """构建保留地形纹理并屏蔽高饱和标识与白字的掩码"""
    h, w = img.shape[:2]
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        # 屏蔽高于 165 的高亮界面文字水印及高饱和霓虹图标 避免降采样混叠污染地形相关
        overlay = (gray > 165) | ((hsv[:, :, 1] > 135) & (hsv[:, :, 2] > 95))
    else:
        gray = img
        overlay = gray > 165
    k_sz = 5 if min(h, w) >= 64 else 3
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    overlay = cv2.dilate(overlay.astype(np.uint8), k) > 0
    mask = (~overlay).astype(np.uint8)
    # 仅在旋转模式下屏蔽旋正黑边零像素与外接圆四角 固定北保留完整方形四角地形
    if circular_outer:
        mask[gray <= 2] = 0
    if mask_center_frac > 0.0 or circular_outer:
        yy, xx = np.mgrid[0:h, 0:w]
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        rr = np.hypot(xx - cx, yy - cy)
        if mask_center_frac > 0.0:
            mask[rr < min(h, w) * mask_center_frac] = 0
        if circular_outer:
            mask[rr > min(h, w) * 0.45] = 0
    pad = max(2, int(round(min(h, w) * border_frac)))
    if h > 2 * pad and w > 2 * pad:
        mask[:pad, :] = 0
        mask[-pad:, :] = 0
        mask[:, :pad] = 0
        mask[:, -pad:] = 0
    return mask


def _resize_with_native_mask(
    img_native: np.ndarray,
    mask_native: np.ndarray,
    dst_w: int,
    dst_h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """在原生分辨率先做掩码再联同缩放 避免高亮叠层混叠进底图"""
    src_h, src_w = img_native.shape[:2]
    if src_w == dst_w and src_h == dst_h:
        return img_native, mask_native
    interp = cv2.INTER_AREA if (dst_w <= src_w and dst_h <= src_h) else cv2.INTER_LINEAR
    img_r = cv2.resize(img_native, (dst_w, dst_h), interpolation=interp)
    if dst_w <= src_w and dst_h <= src_h:
        # 严格剔除包含高亮图标混叠像素的降采样单元 若剩余面积不足则温和回退
        m_area = cv2.resize(mask_native * 255, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
        m_r = (m_area >= 242).astype(np.uint8)
        if int(m_r.sum()) < max(36, int(dst_w * dst_h * 0.16)):
            m_r = (m_area >= 180).astype(np.uint8)
    else:
        m_r = (cv2.resize(mask_native * 255, (dst_w, dst_h), interpolation=cv2.INTER_NEAREST) >= 128).astype(np.uint8)
    return img_r, m_r


def _masked_ncc_map(
    atlas_arr: np.ndarray,
    tpl_arr: np.ndarray,
    mask_u8: np.ndarray,
) -> np.ndarray | None:
    """计算单通道或三通道精确掩码零均值归一化互相关响应图"""
    if atlas_arr.shape[0] < tpl_arr.shape[0] or atlas_arr.shape[1] < tpl_arr.shape[1]:
        return None
    m = mask_u8.astype(np.float32)
    msum = float(m.sum())
    if msum < 24.0:
        return None

    if atlas_arr.ndim == 3 and tpl_arr.ndim == 3:
        acc = None
        used = 0
        for ch in range(3):
            im = atlas_arr[:, :, ch].astype(np.float32)
            tp = tpl_arr[:, :, ch].astype(np.float32)
            t_mean = float((tp * m).sum() / msum)
            t_zm = (tp - t_mean) * m
            t_norm = float(np.sqrt((t_zm * t_zm).sum()))
            if t_norm < 1e-4:
                continue
            num = cv2.matchTemplate(im, t_zm, cv2.TM_CCORR)
            i_sum = cv2.matchTemplate(im, m, cv2.TM_CCORR)
            i2_sum = cv2.matchTemplate(im * im, m, cv2.TM_CCORR)
            var = np.maximum(i2_sum - (i_sum * i_sum) / msum, 1.0)
            ncc = num / (np.sqrt(var) * t_norm)
            acc = ncc if acc is None else (acc + ncc)
            used += 1
        if acc is None or used == 0:
            return None
        return acc / float(used)

    im = atlas_arr.astype(np.float32) if atlas_arr.dtype != np.float32 else atlas_arr
    tp = tpl_arr.astype(np.float32) if tpl_arr.dtype != np.float32 else tpl_arr
    t_mean = float((tp * m).sum() / msum)
    t_zm = (tp - t_mean) * m
    t_norm = float(np.sqrt((t_zm * t_zm).sum()))
    if t_norm < 1e-4:
        return None
    num = cv2.matchTemplate(im, t_zm, cv2.TM_CCORR)
    i_sum = cv2.matchTemplate(im, m, cv2.TM_CCORR)
    i2_sum = cv2.matchTemplate(im * im, m, cv2.TM_CCORR)
    var = np.maximum(i2_sum - (i_sum * i_sum) / msum, 1.0)
    return num / (np.sqrt(var) * t_norm)


def _fast_cached_ncc_256(
    pyr: MapAtlasPyramid,
    tpl_arr: np.ndarray,
    mask_u8: np.ndarray,
    *,
    is_bgr: bool,
    circular_outer: bool,
    use_grad: bool = False,
) -> np.ndarray | None:
    """复用缓存局部能量图做单次互相关 重度遮挡时自动切换精确掩码互相关防虚高"""
    sz = int(tpl_arr.shape[0])
    if sz >= 254 or sz < 16:
        return None
    m = mask_u8.astype(np.float32)
    msum = float(m.sum())
    if msum < 24.0:
        return None
    mode = "grad" if use_grad else ("bgr" if is_bgr else "gray")
    inv_stds, geom_area = pyr.get_inv_std_256(mode, sz, circular_outer)
    raw_ratio = msum / max(geom_area, 1.0)
    # 有效掩码不足两成四属反白雪地或极端全屏遮挡 主动弃权让梯度回退接管
    if raw_ratio < 0.24:
        return None
    # 浓毒圈或大面积叠层遮挡导致有效掩码不足七成时 改走精确掩码互相关杜绝缩放系数虚高假峰
    if raw_ratio < 0.70:
        # 极小模板残留像素过少极易触发随机高相关 达不到最低样本量直接弃权
        if sz <= 30 and msum < 160.0:
            return None
        atlas_ref = pyr.grad_256 if mode == "grad" else (pyr.bgr_256 if mode == "bgr" else pyr.gray_256)
        return _masked_ncc_map(atlas_ref, tpl_arr, mask_u8)
    area_ratio = float(np.clip(raw_ratio, 0.70, 1.0))
    scale_corr = 1.0 / math.sqrt(area_ratio)

    if mode == "bgr":
        channels_im = pyr._bgr_256_f32
    elif mode == "grad":
        channels_im = (pyr.grad_256,)
    else:
        channels_im = (pyr.gray_256,)
    acc = None
    used = 0
    for ch, im in enumerate(channels_im):
        tp = tpl_arr[:, :, ch].astype(np.float32) if mode == "bgr" else tpl_arr.astype(np.float32)
        t_mean = float((tp * m).sum() / msum)
        t_zm = (tp - t_mean) * m
        t_norm = float(np.sqrt((t_zm * t_zm).sum()))
        if t_norm < 1e-4:
            continue
        num = cv2.matchTemplate(im, t_zm, cv2.TM_CCORR)
        ncc = (num * inv_stds[ch]) * (scale_corr / t_norm)
        acc = ncc if acc is None else (acc + ncc)
        used += 1
    if acc is None or used == 0:
        return None
    return acc / float(used)


def _subpixel_peak(ncc_map: np.ndarray, mx: int, my: int, tw: int, th: int) -> tuple[float, float]:
    h_n, w_n = ncc_map.shape
    dx = 0.0
    dy = 0.0
    if 0 < mx < w_n - 1:
        l_v, c_v, r_v = float(ncc_map[my, mx - 1]), float(ncc_map[my, mx]), float(ncc_map[my, mx + 1])
        denom = l_v - 2.0 * c_v + r_v
        if abs(denom) > 1e-9:
            dx = float(np.clip(0.5 * (l_v - r_v) / denom, -0.5, 0.5))
    if 0 < my < h_n - 1:
        u_v, c_v, d_v = float(ncc_map[my - 1, mx]), float(ncc_map[my, mx]), float(ncc_map[my + 1, mx])
        denom = u_v - 2.0 * c_v + d_v
        if abs(denom) > 1e-9:
            dy = float(np.clip(0.5 * (u_v - d_v) / denom, -0.5, 0.5))
    return mx + dx + (tw - 1) / 2.0, my + dy + (th - 1) / 2.0


def _top_k_peaks(ncc_map: np.ndarray, tw: int, th: int, *, k: int = 3, min_sep: int = 12) -> list[tuple[float, float, float]]:
    work = ncc_map.copy()
    peaks: list[tuple[float, float, float]] = []
    h_n, w_n = work.shape
    for _ in range(k):
        _, max_val, _, max_loc = cv2.minMaxLoc(work)
        if not math.isfinite(max_val) or max_val <= 0.0:
            break
        mx, my = int(max_loc[0]), int(max_loc[1])
        cx, cy = _subpixel_peak(ncc_map, mx, my, tw, th)
        peaks.append((float(max_val), cx, cy))
        y0 = max(0, my - min_sep)
        y1 = min(h_n, my + min_sep + 1)
        x0 = max(0, mx - min_sep)
        x1 = min(w_n, mx + min_sep + 1)
        work[y0:y1, x0:x1] = -1.0
    return peaks


def _build_lost_time_prefix(vo_steps: Sequence[VoStep]) -> np.ndarray:
    """计算非锁定里程计时间前缀和 供跨失锁段动态放宽锚点容差"""
    n = len(vo_steps)
    pref = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        st = vo_steps[i]
        dt = max(0.0, float(st.dt)) if st.segment_id == vo_steps[i - 1].segment_id else 0.0
        if st.state == "lost":
            pref[i] = pref[i - 1] + dt
        elif st.state == "estimated":
            pref[i] = pref[i - 1] + 0.45 * dt
        else:
            pref[i] = pref[i - 1]
    return pref


def sample_atlas_patch_96(
    pyr: MapAtlasPyramid,
    cx_n: float,
    cy_n: float,
    sz4k: float,
    *,
    need_bgr: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """按归一化坐标与视野尺度从底图采样正北对齐的九十六像素切片"""
    half_1024 = (sz4k / 4096.0) * 1024.0 * 0.5
    scale = (2.0 * half_1024) / 96.0
    mat = np.array(
        [[scale, 0.0, cx_n * 1024.0 - 47.5 * scale], [0.0, scale, cy_n * 1024.0 - 47.5 * scale]],
        dtype=np.float32,
    )
    ag = cv2.warpAffine(
        pyr.gray_1024,
        mat,
        (96, 96),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    ab = (
        cv2.warpAffine(
            pyr.bgr_1024,
            mat,
            (96, 96),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        if need_bgr
        else None
    )
    return ag, ab


def align_minimap_and_atlas_96(
    mm_img_96: np.ndarray,
    pyr: MapAtlasPyramid,
    cx_n: float,
    cy_n: float,
    sz4k: float,
    *,
    is_rot: bool = False,
    heading_deg: float | None = None,
    need_bgr: bool = True,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray | None]:
    """将小地图反旋至正北并与对应视野尺度的九十六像素底图切片对齐"""
    if mm_img_96 is None or mm_img_96.size == 0 or mm_img_96.shape[:2] != (96, 96):
        return None, np.empty((0, 0), dtype=np.float32), None
    if is_rot and heading_deg is None:
        return None, np.empty((0, 0), dtype=np.float32), None
    aligned_mm = _derotate_any_96(mm_img_96, float(heading_deg)) if is_rot else mm_img_96
    ag, ab = sample_atlas_patch_96(pyr, cx_n, cy_n, sz4k, need_bgr=need_bgr)
    return aligned_mm, ag, ab

