"""无底图小地图队友燕尾标检测推理模块 零 PyTorch 依赖 兼容 OpenCV dnn"""

from __future__ import annotations

import json
import math
from pathlib import Path
import threading
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

import layout
from .inmatch_hud import (
    MINIMAP_ANCHOR,
    MINIMAP_BASE_RES,
    MINIMAP_ROI,
    resolve_bars,
    unsqueeze_crop_to_base_aspect,
)

DART160_INPUT_SIZE = 160
DART160_GRID_SIZE = 40
DART160_STRIDE = 4
DART160_CENTER_PX = 79.5
DART160_DEFAULT_DM = 0.50
DART160_DEFAULT_ORTH_PEN = 0.75
DART160_DEFAULT_OFF_SCALE = 5.0
DART160_DEFAULT_ALPHA_SHAPE = 0.25
DART160_DEFAULT_INTERIOR_HALF_PX = 66.0
DART160_WEIGHT_FILENAMES: tuple[str, ...] = (
    "teammate_dart160_6ch_40_fp16.onnx",
    "teammate_dart160_6ch_40.onnx",
)
DEFAULT_DART160_THRESHOLDS: dict[str, float] = {
    "t_birth": 0.44,
    "t_birth_2f": 0.28,
    "t_keep": 0.15,
    "ctr_birth_margin": 0.12,
}

_K3 = np.ones((3, 3), dtype=np.uint8)
_PX160_TO_PX96 = 96.0 / float(DART160_INPUT_SIZE)
_OUTER_SHAPE_GATE_RADIUS_PX = 8.0
_YY, _XX = np.ogrid[:DART160_INPUT_SIZE, :DART160_INPUT_SIZE]
_CENTER_GAUSS_160 = np.exp(
    -((_XX.astype(np.float32) - DART160_CENTER_PX) ** 2 + (_YY.astype(np.float32) - DART160_CENTER_PX) ** 2)
    / (2.0 * 4.5 * 4.5)
).astype(np.float32)


def _safe_sigmoid(logits: np.ndarray) -> np.ndarray:
    """对输入 logits 执行数值稳定的 sigmoid 转换避免指数溢出"""
    x = np.clip(np.asarray(logits, dtype=np.float32), -60.0, 60.0)
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32, copy=False)


def _is_valid_hue(hue_deg: float | None) -> bool:
    """检查目标色相角是否为有效有限数值"""
    if hue_deg is None:
        return False
    return math.isfinite(float(hue_deg))


def hue_deg_to_crcb_unit(hue_deg: float) -> tuple[float, float]:
    """将色相角度确定性映射为 YCrCb 色度平面单位向量"""
    h_cv = int(round((float(hue_deg) % 360.0) / 2.0)) % 180
    hsv = np.uint8([[[h_cv, 255, 255]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)[0, 0].astype(np.float32)
    cr = float(ycc[1]) - 128.0
    cb = float(ycc[2]) - 128.0
    nrm = max(math.hypot(cr, cb), 1e-6)
    return cr / nrm, cb / nrm


def screen_offset_to_north(dx_s: float, dy_s: float, heading_deg: float) -> tuple[float, float]:
    """将旋转小地图屏幕偏移按航向角逆旋回正北坐标系"""
    hr = math.radians(float(heading_deg))
    c = math.cos(hr)
    s = math.sin(hr)
    dx = float(dx_s)
    dy = float(dy_s)
    return c * dx - s * dy, s * dx + c * dy


def _resize_to_160(mm_bgr: np.ndarray) -> np.ndarray:
    """将任意有效三通道小地图裁片缩放至一百六十乘一百六十"""
    if mm_bgr is None or mm_bgr.ndim != 3 or mm_bgr.shape[2] != 3 or mm_bgr.size == 0:
        shape = None if mm_bgr is None else mm_bgr.shape
        raise ValueError(f"Expected 3-channel BGR minimap image, got shape={shape}")
    h, w = mm_bgr.shape[:2]
    if h == DART160_INPUT_SIZE and w == DART160_INPUT_SIZE:
        return np.ascontiguousarray(mm_bgr)
    interp = cv2.INTER_AREA if (h > DART160_INPUT_SIZE or w > DART160_INPUT_SIZE) else cv2.INTER_LINEAR
    return cv2.resize(mm_bgr, (DART160_INPUT_SIZE, DART160_INPUT_SIZE), interpolation=interp)


def crop_minimap_160(
    img_bgr: np.ndarray,
    *,
    aspect: str | float | None = None,
    bars: tuple[float, float, float, float] | str | None = "auto",
) -> np.ndarray:
    """按多画幅与黑边自动适配裁剪还原物理正方形并缩放至一百六十小地图"""
    if img_bgr is None or img_bgr.ndim != 3 or img_bgr.shape[2] != 3 or img_bgr.size == 0:
        shape = None if img_bgr is None else img_bgr.shape
        raise ValueError(f"Expected 3-channel BGR full frame, got shape={shape}")
    asp, resolved_bars = resolve_bars(img_bgr, aspect=aspect, bars=bars)
    m_tl = layout.Mapping(img_bgr.shape, MINIMAP_BASE_RES, MINIMAP_ANCHOR, aspect=asp, bars=resolved_bars)
    x0, y0, x1, y1 = m_tl.box(MINIMAP_ROI)
    fh, fw = img_bgr.shape[:2]
    x0, y0 = max(0, min(fw, x0)), max(0, min(fh, y0))
    x1, y1 = max(x0, min(fw, x1)), max(y0, min(fh, y1))
    raw_mm = img_bgr[y0:y1, x0:x1]
    if raw_mm.size == 0:
        raise ValueError("Cropped minimap region is empty")
    sq_mm = unsqueeze_crop_to_base_aspect(raw_mm, m_tl)
    return _resize_to_160(sq_mm)


class _Dart160PreprocessWorkspace:
    """预分配六通道预处理缓冲 复用 OpenCV 向量指令降低单帧耗时"""

    def __init__(self) -> None:
        s = DART160_INPUT_SIZE
        self.ycc = np.empty((s, s, 3), dtype=np.uint8)
        self.y_u8 = np.empty((s, s), dtype=np.uint8)
        self.cr_u8 = np.empty((s, s), dtype=np.uint8)
        self.cb_u8 = np.empty((s, s), dtype=np.uint8)
        self.y_b9 = np.empty((s, s), dtype=np.float32)
        self.cr_b15 = np.empty((s, s), dtype=np.float32)
        self.cb_b15 = np.empty((s, s), dtype=np.float32)
        self.cr_q = np.empty((s, s), dtype=np.float32)
        self.cb_q = np.empty((s, s), dtype=np.float32)
        self.par = np.empty((s, s), dtype=np.float32)
        self.orth = np.empty((s, s), dtype=np.float32)
        self.orth_abs = np.empty((s, s), dtype=np.float32)
        self.zero = np.zeros((s, s), dtype=np.float32)
        self.out = np.empty((6, s, s), dtype=np.float32)
        self.out[3] = _CENTER_GAUSS_160
        self.out_batch = self.out[None, ...]


_TLS = threading.local()


def _get_thread_workspace() -> _Dart160PreprocessWorkspace:
    """获取当前线程复用的预处理中间工作区 避免重复分配临时数组"""
    ws = getattr(_TLS, "dart160_ws", None)
    if ws is None:
        ws = _Dart160PreprocessWorkspace()
        _TLS.dart160_ws = ws
    return ws


_HUE_UNIT_CACHE: dict[float, tuple[float, float]] = {}


def _cached_hue_unit(hue_deg: float) -> tuple[float, float]:
    """缓存色相角度对应的单位色度向量 避免单局重复调用色彩空间转换"""
    key = float(hue_deg)
    val = _HUE_UNIT_CACHE.get(key)
    if val is None:
        val = hue_deg_to_crcb_unit(key)
        if len(_HUE_UNIT_CACHE) > 256:
            _HUE_UNIT_CACHE.clear()
        _HUE_UNIT_CACHE[key] = val
    return val


def _fill_dart160_input_6ch(
    mm_160: np.ndarray,
    mate1_hue_deg: float | None,
    mate2_hue_deg: float | None,
    *,
    dm: float,
    orth_pen: float,
    ws: _Dart160PreprocessWorkspace,
    dst: np.ndarray,
) -> np.ndarray:
    """使用纯 OpenCV 向量算子写入旋转不变六通道圆锥色相查询张量"""
    cv2.cvtColor(mm_160, cv2.COLOR_BGR2YCrCb, ws.ycc)
    cv2.extractChannel(ws.ycc, 0, ws.y_u8)
    cv2.extractChannel(ws.ycc, 1, ws.cr_u8)
    cv2.extractChannel(ws.ycc, 2, ws.cb_u8)

    inv128 = 1.0 / 128.0
    inv64 = 1.0 / 64.0
    dm_f = float(dm)
    orth_f = float(orth_pen)

    cv2.boxFilter(ws.y_u8, cv2.CV_32F, (9, 9), ws.y_b9, borderType=cv2.BORDER_REPLICATE)
    cv2.addWeighted(ws.y_u8, inv128, ws.zero, 0.0, -1.0, dst[0], dtype=cv2.CV_32F)
    cv2.addWeighted(ws.y_u8, inv64, ws.y_b9, -inv64, 0.0, dst[1], dtype=cv2.CV_32F)

    if dm_f != 0.0:
        cv2.boxFilter(ws.cr_u8, cv2.CV_32F, (15, 15), ws.cr_b15, borderType=cv2.BORDER_REPLICATE)
        cv2.boxFilter(ws.cb_u8, cv2.CV_32F, (15, 15), ws.cb_b15, borderType=cv2.BORDER_REPLICATE)
        gamma = -(1.0 - dm_f)
        cv2.addWeighted(ws.cr_u8, inv128, ws.cr_b15, -dm_f * inv128, gamma, ws.cr_q, dtype=cv2.CV_32F)
        cv2.addWeighted(ws.cb_u8, inv128, ws.cb_b15, -dm_f * inv128, gamma, ws.cb_q, dtype=cv2.CV_32F)
    else:
        cv2.addWeighted(ws.cr_u8, inv128, ws.zero, 0.0, -1.0, ws.cr_q, dtype=cv2.CV_32F)
        cv2.addWeighted(ws.cb_u8, inv128, ws.zero, 0.0, -1.0, ws.cb_q, dtype=cv2.CV_32F)

    cv2.magnitude(ws.cr_q, ws.cb_q, dst[2])
    if dst is not ws.out:
        np.copyto(dst[3], _CENTER_GAUSS_160)

    # 目标色相缺失或非有限值时对应查询通道严格清零 保持双槽对称
    for slot, hue_deg in ((0, mate1_hue_deg), (1, mate2_hue_deg)):
        ch = dst[4 + slot]
        if not _is_valid_hue(hue_deg):
            ch.fill(0.0)
            continue
        ur, ub = _cached_hue_unit(float(hue_deg))
        cv2.addWeighted(ws.cr_q, ur, ws.cb_q, ub, 0.0, ws.par)
        cv2.addWeighted(ws.cr_q, -ub, ws.cb_q, ur, 0.0, ws.orth)
        cv2.absdiff(ws.orth, 0.0, ws.orth_abs)
        cv2.addWeighted(ws.par, 1.0, ws.orth_abs, -orth_f, 0.0, ch)
    return dst


def build_dart160_input_6ch(
    mm_bgr: np.ndarray,
    mate1_hue_deg: float | None,
    mate2_hue_deg: float | None,
    *,
    dm: float = DART160_DEFAULT_DM,
    orth_pen: float = DART160_DEFAULT_ORTH_PEN,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """构造无底图六通道小地图圆锥色相查询特征张量"""
    mm_160 = _resize_to_160(mm_bgr)
    ws = _get_thread_workspace()
    if out is None:
        dst = np.empty((6, DART160_INPUT_SIZE, DART160_INPUT_SIZE), dtype=np.float32)
        return _fill_dart160_input_6ch(
            mm_160,
            mate1_hue_deg,
            mate2_hue_deg,
            dm=dm,
            orth_pen=orth_pen,
            ws=ws,
            dst=dst,
        )
    expected = (6, DART160_INPUT_SIZE, DART160_INPUT_SIZE)
    if out.shape != expected or out.dtype != np.float32:
        raise ValueError(f"Expected out buffer shape {expected} and float32 dtype, got {out.shape} {out.dtype}")
    return _fill_dart160_input_6ch(
        mm_160,
        mate1_hue_deg,
        mate2_hue_deg,
        dm=dm,
        orth_pen=orth_pen,
        ws=ws,
        dst=out,
    )


def decode_dart160_peaks(
    logits_7x40x40: np.ndarray,
    *,
    is_rot: bool = False,
    heading_deg: float | None = None,
    min_prob: float = 0.15,
    dead_slots: Sequence[int] = (),
    max_k: int = 5,
    alpha_shape: float = DART160_DEFAULT_ALPHA_SHAPE,
    off_scale: float = DART160_DEFAULT_OFF_SCALE,
    interior_half_px: float = DART160_DEFAULT_INTERIOR_HALF_PX,
) -> dict[int, list[dict[str, float]]]:
    """从七通道四十乘四十输出张量解码亚像素双槽候选点并按需旋回正北"""
    arr = np.asarray(logits_7x40x40, dtype=np.float32)
    expected = (7, DART160_GRID_SIZE, DART160_GRID_SIZE)
    if arr.shape != expected:
        raise ValueError(f"Expected logits shape {expected}, got {arr.shape}")

    out: dict[int, list[dict[str, float]]] = {0: [], 1: []}
    limit = max(0, int(max_k))
    if limit == 0:
        return out

    dead_set = {int(s) for s in dead_slots}
    thr = float(min_prob)
    a_sh = float(alpha_shape)
    o_sc = float(off_scale)
    half_px = float(interior_half_px)
    rot_active = bool(is_rot and heading_deg is not None and math.isfinite(float(heading_deg)))
    hdg = float(heading_deg) if rot_active else 0.0
    p_sh = _safe_sigmoid(arr[0])

    for slot in (0, 1):
        if slot in dead_set:
            continue
        base = 1 + 3 * slot
        hm = _safe_sigmoid(arr[base])
        if float(hm.max()) < thr:
            continue
        dil = cv2.dilate(hm, _K3)
        ys, xs = np.where((hm >= dil - 1e-7) & (hm >= thr))
        cands: list[dict[str, float]] = []
        for py, px in zip(ys.tolist(), xs.tolist()):
            ug = float(DART160_STRIDE * px) + 2.0
            vg = float(DART160_STRIDE * py) + 2.0
            if max(abs(ug - DART160_CENTER_PX), abs(vg - DART160_CENTER_PX)) > half_px:
                continue
            du = o_sc * math.tanh(float(arr[base + 1, py, px]))
            dv = o_sc * math.tanh(float(arr[base + 2, py, px]))
            u_160 = ug + du
            v_160 = vg + dv
            dx_s = u_160 - DART160_CENTER_PX
            dy_s = v_160 - DART160_CENTER_PX
            if max(abs(dx_s), abs(dy_s)) > half_px:
                continue

            r_160 = math.hypot(dx_s, dy_s)
            ps_val = float(hm[py, px])
            psh_val = float(p_sh[py, px])
            # 仅在中心八像素以外施加形态概率门控 保留中心重叠加权响应
            if a_sh > 0.0 and r_160 >= _OUTER_SHAPE_GATE_RADIUS_PX:
                score = ps_val * (max(psh_val, 1e-4) ** a_sh)
            else:
                score = ps_val

            dx_n, dy_n = screen_offset_to_north(dx_s, dy_s, hdg) if rot_active else (dx_s, dy_s)
            dx_96 = dx_n * _PX160_TO_PX96
            dy_96 = dy_n * _PX160_TO_PX96
            cands.append(
                {
                    "slot": slot,
                    "dx": dx_96,
                    "dy": dy_96,
                    "r_px": math.hypot(dx_96, dy_96),
                    "prob": score,
                    "u_160": u_160,
                    "v_160": v_160,
                    "dx_160": dx_n,
                    "dy_160": dy_n,
                    "dx_screen_160": dx_s,
                    "dy_screen_160": dy_s,
                    "p_slot": ps_val,
                    "p_shape": psh_val,
                }
            )

        cands.sort(key=lambda item: item["prob"], reverse=True)
        out[slot] = cands[:limit]
    return out


def _resolve_model_path(
    model_path: str | Path | None,
    model_dir: str | Path | None,
) -> Path | None:
    """按显式文件路径或目录默认文件名顺序解析权重文件位置"""
    if model_path is not None:
        return Path(model_path)
    if model_dir is None:
        return None
    base = Path(model_dir)
    for fname in DART160_WEIGHT_FILENAMES:
        cand = base / fname
        if cand.is_file():
            return cand
    return base / DART160_WEIGHT_FILENAMES[0]


def _load_sidecar_meta(path: Path) -> dict[str, Any]:
    """安全读取权重同名前缀元数据文件 缺失半精度侧车时回退主元数据"""
    candidates = [Path(f"{path}.meta.json")]
    if path.name.endswith("_fp16.onnx"):
        candidates.append(path.with_name(path.name.replace("_fp16.onnx", ".onnx.meta.json")))
    elif path.name.endswith("_fp16w32.onnx"):
        candidates.append(path.with_name(path.name.replace("_fp16w32.onnx", ".onnx.meta.json")))
    for meta_path in candidates:
        if not meta_path.is_file():
            continue
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            return loaded if isinstance(loaded, dict) else {}
        except Exception:
            return {}
    return {}


class TeammateDart160Inferencer:
    """基于 OpenCV dnn 的无底图队友燕尾标推理器 支持预分配亚毫秒推理与优雅回退"""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        model_dir: str | Path | None = None,
        strict: bool = False,
    ) -> None:
        self._model_path: Path | None = _resolve_model_path(model_path, model_dir)
        self._net: Any = None
        self._meta: dict[str, Any] = {}
        self._thresholds: dict[str, float] = dict(DEFAULT_DART160_THRESHOLDS)
        self._dm = DART160_DEFAULT_DM
        self._orth_pen = DART160_DEFAULT_ORTH_PEN
        self._off_scale = DART160_DEFAULT_OFF_SCALE
        self._alpha_shape = DART160_DEFAULT_ALPHA_SHAPE
        self._interior_half_px = DART160_DEFAULT_INTERIOR_HALF_PX
        self._workspace = _Dart160PreprocessWorkspace()
        self._lock = threading.Lock()

        if self._model_path is None or not self._model_path.is_file():
            if strict:
                raise FileNotFoundError(f"Teammate dart160 ONNX weight not found: {self._model_path}")
            return

        try:
            # 使用字节缓冲加载模型 完整兼容中文路径与不同 OpenCV 版本
            raw_bytes = self._model_path.read_bytes()
            buf = np.frombuffer(raw_bytes, dtype=np.uint8)
            self._net = cv2.dnn.readNetFromONNX(buf)
        except Exception:
            if strict:
                raise
            self._net = None
            return

        meta = _load_sidecar_meta(self._model_path)
        self._meta = meta
        rec_thr = meta.get("recommended_thresholds")
        if isinstance(rec_thr, Mapping):
            thr_src = rec_thr.get("balanced") if isinstance(rec_thr.get("balanced"), Mapping) else rec_thr
            for key in DEFAULT_DART160_THRESHOLDS:
                val = thr_src.get(key)
                if isinstance(val, (int, float)) and math.isfinite(float(val)):
                    self._thresholds[key] = float(val)

        formula = meta.get("input_formula")
        if isinstance(formula, Mapping):
            for attr, field, allow_zero in (
                ("_dm", "dm", True),
                ("_orth_pen", "orth_pen", True),
                ("_off_scale", "off_scale", False),
                ("_alpha_shape", "alpha_shape", True),
                ("_interior_half_px", "interior_half_px", False),
            ):
                val = formula.get(field)
                if isinstance(val, (int, float)) and math.isfinite(float(val)):
                    fval = float(val)
                    if (allow_zero and fval >= 0.0) or (not allow_zero and fval > 0.0):
                        setattr(self, attr, fval)

    @property
    def available(self) -> bool:
        """指示推理权重是否已成功加载并可用于前向计算"""
        return self._net is not None

    @property
    def model_path(self) -> Path | None:
        """返回解析得到的模型权重文件路径"""
        return self._model_path

    @property
    def meta(self) -> dict[str, Any]:
        """返回权重附带元数据字典的浅拷贝"""
        return dict(self._meta)

    @property
    def thresholds(self) -> dict[str, float]:
        """返回生效的跟踪与解码门限字典拷贝"""
        return dict(self._thresholds)

    def infer_logits(self, x_6ch: np.ndarray) -> np.ndarray:
        """执行前向推理 支持单样本六通道与批量四维输入张量"""
        if self._net is None:
            raise RuntimeError("TeammateDart160Inferencer is not initialized with a valid ONNX model")
        arr = np.asarray(x_6ch, dtype=np.float32)
        if arr.ndim == 3:
            if arr.shape != (6, DART160_INPUT_SIZE, DART160_INPUT_SIZE):
                raise ValueError(f"Expected single input (6, 160, 160), got {arr.shape}")
            batch = np.ascontiguousarray(arr[None, ...])
            single = True
        elif arr.ndim == 4:
            if arr.shape[1:] != (6, DART160_INPUT_SIZE, DART160_INPUT_SIZE):
                raise ValueError(f"Expected batched input (B, 6, 160, 160), got {arr.shape}")
            batch = np.ascontiguousarray(arr)
            single = False
        else:
            raise ValueError(f"Expected 3D or 4D input tensor, got ndim={arr.ndim}")

        with self._lock:
            self._net.setInput(batch)
            out = np.asarray(self._net.forward(), dtype=np.float32).copy()
        return out[0] if single else out

    def predict_frame(
        self,
        mm_bgr: np.ndarray,
        mate1_hue_deg: float | None,
        mate2_hue_deg: float | None,
        *,
        is_rot: bool = False,
        heading_deg: float | None = None,
        min_prob: float | None = None,
        dead_slots: Sequence[int] = (),
        max_k: int = 5,
        min_valid_bright_frac: float = 0.45,
    ) -> dict[int, list[dict[str, float]]] | None:
        """对单帧小地图执行暗屏拦截 特征构造 推理与双槽峰值解码 未就绪返回空"""
        if not self.available:
            return None
        mm_160 = _resize_to_160(mm_bgr)
        # 过滤跳伞或载入黑遮罩伪小地图 避免向跟踪器输出虚假候选点
        if float((mm_160.max(axis=2) > 15).mean()) < float(min_valid_bright_frac):
            return {0: [], 1: []}

        dead_eff = {int(s) for s in dead_slots}
        if not _is_valid_hue(mate1_hue_deg):
            dead_eff.add(0)
        if not _is_valid_hue(mate2_hue_deg):
            dead_eff.add(1)
        if 0 in dead_eff and 1 in dead_eff:
            return {0: [], 1: []}

        thr = self._thresholds["t_keep"] if min_prob is None else float(min_prob)
        with self._lock:
            _fill_dart160_input_6ch(
                mm_160,
                mate1_hue_deg,
                mate2_hue_deg,
                dm=self._dm,
                orth_pen=self._orth_pen,
                ws=self._workspace,
                dst=self._workspace.out,
            )
            self._net.setInput(self._workspace.out_batch)
            logits = np.asarray(self._net.forward(), dtype=np.float32).copy()[0]
        return decode_dart160_peaks(
            logits,
            is_rot=is_rot,
            heading_deg=heading_deg,
            min_prob=thr,
            dead_slots=tuple(dead_eff),
            max_k=max_k,
            alpha_shape=self._alpha_shape,
            off_scale=self._off_scale,
            interior_half_px=self._interior_half_px,
        )

    def predict_batch(
        self,
        frames_160: Sequence[np.ndarray | None],
        mate1_hue_deg: float | None,
        mate2_hue_deg: float | None,
        *,
        is_rot_list: Sequence[bool],
        headings_deg: Sequence[float | None],
        dead_slots_list: Sequence[Sequence[int]],
        min_prob: float | None = None,
        max_k: int = 3,
        min_valid_bright_frac: float = 0.05,
        batch_size: int = 16,
    ) -> list[dict[int, list[dict[str, Any]]]]:
        """按小批次执行无底图双槽队友前向推理 并保持单帧解码数值完全一致"""
        count = len(frames_160)
        results: list[dict[int, list[dict[str, Any]]]] = [{0: [], 1: []} for _ in range(count)]
        if count == 0 or not self.available:
            return results

        m1_valid = _is_valid_hue(mate1_hue_deg)
        m2_valid = _is_valid_hue(mate2_hue_deg)
        if not m1_valid and not m2_valid:
            return results

        thr = self._thresholds["t_keep"] if min_prob is None else float(min_prob)
        bright_thr = float(min_valid_bright_frac)
        bs = max(1, int(batch_size))

        active_indices: list[int] = []
        active_mm: list[np.ndarray] = []
        active_dead: list[tuple[int, ...]] = []
        for idx, frame in enumerate(frames_160):
            if frame is None:
                continue
            dead_eff = {int(s) for s in dead_slots_list[idx]}
            if not m1_valid:
                dead_eff.add(0)
            if not m2_valid:
                dead_eff.add(1)
            if 0 in dead_eff and 1 in dead_eff:
                continue
            mm_160 = _resize_to_160(frame)
            if float((mm_160.max(axis=2) > 15).mean()) < bright_thr:
                continue
            active_indices.append(idx)
            active_mm.append(mm_160)
            active_dead.append(tuple(dead_eff))

        if not active_indices:
            return results

        for start in range(0, len(active_indices), bs):
            end = min(len(active_indices), start + bs)
            cur_bs = end - start
            batch_buf = np.empty((cur_bs, 6, DART160_INPUT_SIZE, DART160_INPUT_SIZE), dtype=np.float32)
            with self._lock:
                for b_i in range(cur_bs):
                    _fill_dart160_input_6ch(
                        active_mm[start + b_i],
                        mate1_hue_deg,
                        mate2_hue_deg,
                        dm=self._dm,
                        orth_pen=self._orth_pen,
                        ws=self._workspace,
                        dst=batch_buf[b_i],
                    )
                self._net.setInput(batch_buf)
                logits_batch = np.asarray(self._net.forward(), dtype=np.float32).copy()
            for b_i in range(cur_bs):
                orig_idx = active_indices[start + b_i]
                results[orig_idx] = decode_dart160_peaks(
                    logits_batch[b_i],
                    is_rot=bool(is_rot_list[orig_idx]),
                    heading_deg=headings_deg[orig_idx],
                    min_prob=thr,
                    dead_slots=active_dead[start + b_i],
                    max_k=max_k,
                    alpha_shape=self._alpha_shape,
                    off_scale=self._off_scale,
                    interior_half_px=self._interior_half_px,
                )
        return results

    def predict_full_frame(
        self,
        img_bgr: np.ndarray,
        mate1_hue_deg: float | None,
        mate2_hue_deg: float | None,
        *,
        aspect: str | float | None = None,
        bars: tuple[float, float, float, float] | str | None = "auto",
        is_rot: bool = False,
        heading_deg: float | None = None,
        min_prob: float | None = None,
        dead_slots: Sequence[int] = (),
        max_k: int = 5,
        min_valid_bright_frac: float = 0.45,
    ) -> dict[int, list[dict[str, float]]] | None:
        """从全屏多画幅帧裁剪小地图并执行无底图双槽队友检测"""
        if not self.available:
            return None
        mm_160 = crop_minimap_160(img_bgr, aspect=aspect, bars=bars)
        return self.predict_frame(
            mm_160,
            mate1_hue_deg,
            mate2_hue_deg,
            is_rot=is_rot,
            heading_deg=heading_deg,
            min_prob=min_prob,
            dead_slots=dead_slots,
            max_k=max_k,
            min_valid_bright_frac=min_valid_bright_frac,
        )
