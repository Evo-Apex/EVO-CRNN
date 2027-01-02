"""小地图队友残差热图推理模块 零 PyTorch 依赖 兼容 OpenCV dnn"""

from __future__ import annotations

import json
import math
from pathlib import Path
import threading
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

HEATMAP_INPUT_SIZE = 96
HEATMAP_OUTPUT_SIZE = 48
DEFAULT_HUE_SIGMA_DEG = 24.0
DEFAULT_SAT_NORM = 50.0
DEFAULT_VAL_NORM = 80.0
DEFAULT_WEIGHT_FILENAMES: tuple[str, ...] = (
    "teammate_heatmap_5ch_48.onnx",
    "teammate_heatmap_5ch_48_fp16.onnx",
)
DEFAULT_HEATMAP_THRESHOLDS: dict[str, float] = {
    "t_birth": 0.42,
    "t_birth_2f": 0.32,
    "t_keep": 0.18,
    "ctr_birth_margin": 0.20,
}

_K3 = np.ones((3, 3), dtype=np.uint8)
_ROT_INNER_RADIUS_PX = 36.5
_FIX_INNER_HALF_PX = 41.5
_CENTER_COORD_96 = (HEATMAP_INPUT_SIZE - 1) * 0.5


def _safe_sigmoid(logits: np.ndarray) -> np.ndarray:
    """对输入 logits 执行数值稳定的 sigmoid 转换避免指数溢出"""
    x = np.clip(np.asarray(logits, dtype=np.float32), -60.0, 60.0)
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32, copy=False)


def build_teammate_heatmap_input_5ch(
    mm_bgr_96: np.ndarray,
    atlas_bgr_96: np.ndarray,
    mate1_hue_deg: float | None,
    mate2_hue_deg: float | None,
    *,
    sigma_deg: float = DEFAULT_HUE_SIGMA_DEG,
    sat_norm: float = DEFAULT_SAT_NORM,
    val_norm: float = DEFAULT_VAL_NORM,
) -> np.ndarray:
    """构造五通道小地图残差与零光晕目标色相输入特征张量"""
    expected = (HEATMAP_INPUT_SIZE, HEATMAP_INPUT_SIZE, 3)
    if mm_bgr_96.shape != expected or atlas_bgr_96.shape != expected:
        raise ValueError(f"Expected BGR patches of shape {expected}, got {mm_bgr_96.shape} and {atlas_bgr_96.shape}")

    out = np.zeros((5, HEATMAP_INPUT_SIZE, HEATMAP_INPUT_SIZE), dtype=np.float32)
    valid = mm_bgr_96.max(axis=2) > 0
    has_invalid = not bool(valid.all())

    # 前三通道存放原始小地图与底图差分 无效黑角统一置零
    diff = (mm_bgr_96.astype(np.float32) - atlas_bgr_96.astype(np.float32)) * (1.0 / 255.0)
    if has_invalid:
        diff[~valid] = 0.0
    out[0] = diff[:, :, 0]
    out[1] = diff[:, :, 1]
    out[2] = diff[:, :, 2]

    if mate1_hue_deg is None and mate2_hue_deg is None:
        return out

    # 后两通道计算目标色相环形高斯响应 保留低饱和色盲信号
    hsv = cv2.cvtColor(mm_bgr_96, cv2.COLOR_BGR2HSV)
    hh = hsv[:, :, 0].astype(np.float32) * 2.0
    sv_w = np.clip(hsv[:, :, 1].astype(np.float32) * (1.0 / float(sat_norm)), 0.0, 1.0) * np.clip(
        hsv[:, :, 2].astype(np.float32) * (1.0 / float(val_norm)), 0.0, 1.0
    )
    if has_invalid:
        sv_w[~valid] = 0.0

    inv_2s2 = -0.5 / (float(sigma_deg) * float(sigma_deg))
    for ci, hue_target in ((3, mate1_hue_deg), (4, mate2_hue_deg)):
        if hue_target is None:
            continue
        dh = np.abs(hh - (float(hue_target) % 360.0))
        dh = np.minimum(dh, 360.0 - dh)
        out[ci] = np.exp(inv_2s2 * (dh * dh)) * sv_w

    # 两名队友色相间距小于五十五度时启用逐像素胜者独占 消除红绿色盲跨槽互抑
    if mate1_hue_deg is not None and mate2_hue_deg is not None:
        dh01 = abs((float(mate1_hue_deg) % 360.0) - (float(mate2_hue_deg) % 360.0))
        dh01 = min(dh01, 360.0 - dh01)
        if dh01 < 55.0:
            c0 = out[3].copy()
            c1 = out[4].copy()
            out[3] = np.where(c0 > c1, c0, 0.0)
            out[4] = np.where(c1 > c0, c1, 0.0)
    return out


def decode_teammate_heatmap_peaks(
    probs_2x48x48: np.ndarray,
    *,
    is_rot: bool = False,
    min_prob: float = 0.18,
    dead_slots: Sequence[int] = (),
    max_k: int = 3,
) -> dict[int, list[dict[str, float]]]:
    """从双槽四十八乘四十八概率热图解码亚像素局部极大值候选点"""
    arr = np.asarray(probs_2x48x48, dtype=np.float32)
    if arr.shape != (2, HEATMAP_OUTPUT_SIZE, HEATMAP_OUTPUT_SIZE):
        raise ValueError(f"Expected heatmap shape (2, {HEATMAP_OUTPUT_SIZE}, {HEATMAP_OUTPUT_SIZE}), got {arr.shape}")

    out: dict[int, list[dict[str, float]]] = {0: [], 1: []}
    limit = max(0, int(max_k))
    if limit == 0:
        return out

    dead_set = {int(s) for s in dead_slots}
    thr = float(min_prob)
    for slot in (0, 1):
        if slot in dead_set:
            continue
        hm = arr[slot]
        if float(hm.max()) < thr:
            continue
        dil = cv2.dilate(hm, _K3)
        ys, xs = np.where((hm >= dil - 1e-7) & (hm >= thr))
        cands: list[dict[str, float]] = []
        for py, px in zip(ys.tolist(), xs.tolist()):
            pk = float(hm[py, px])
            # 局部三乘三窗口去底噪加权软质心 按精确对称网格映射回原图偏移
            y0, y1 = max(0, py - 1), min(HEATMAP_OUTPUT_SIZE, py + 2)
            x0, x1 = max(0, px - 1), min(HEATMAP_OUTPUT_SIZE, px + 2)
            patch = hm[y0:y1, x0:x1]
            w = np.maximum(patch - min(0.10, pk * 0.25), 0.0)
            ws = float(w.sum())
            if ws > 1e-6:
                gy = np.arange(y0, y1, dtype=np.float32)[:, None]
                gx = np.arange(x0, x1, dtype=np.float32)[None, :]
                sx = float((w * gx).sum()) / ws
                sy = float((w * gy).sum()) / ws
            else:
                sx, sy = float(px), float(py)

            dx = (2.0 * sx + 0.5) - _CENTER_COORD_96
            dy = (2.0 * sy + 0.5) - _CENTER_COORD_96
            r_px = math.hypot(dx, dy)
            in_domain = (
                (r_px <= _ROT_INNER_RADIUS_PX)
                if is_rot
                else (abs(dx) <= _FIX_INNER_HALF_PX and abs(dy) <= _FIX_INNER_HALF_PX)
            )
            if in_domain:
                cands.append({"slot": slot, "dx": dx, "dy": dy, "r_px": r_px, "prob": pk})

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
    for fname in DEFAULT_WEIGHT_FILENAMES:
        cand = base / fname
        if cand.is_file():
            return cand
    return base / DEFAULT_WEIGHT_FILENAMES[0]


def _load_sidecar_meta(path: Path) -> dict[str, Any]:
    """安全读取权重同名前缀元数据文件 缺失半精度侧车时回退主元数据"""
    candidates = [Path(f"{path}.meta.json")]
    if path.name.endswith("_fp16.onnx"):
        candidates.append(path.with_name(path.name.replace("_fp16.onnx", ".onnx.meta.json")))
    for meta_path in candidates:
        if not meta_path.is_file():
            continue
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            return loaded if isinstance(loaded, dict) else {}
        except Exception:
            return {}
    return {}


class TeammateHeatmapInferencer:
    """基于 OpenCV dnn 的队友残差热图推理器 支持缺失权重优雅回退"""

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
        self._thresholds: dict[str, float] = dict(DEFAULT_HEATMAP_THRESHOLDS)
        self._sigma_deg = DEFAULT_HUE_SIGMA_DEG
        self._sat_norm = DEFAULT_SAT_NORM
        self._val_norm = DEFAULT_VAL_NORM
        self._lock = threading.Lock()

        if self._model_path is None or not self._model_path.is_file():
            if strict:
                raise FileNotFoundError(f"Teammate heatmap ONNX weight not found: {self._model_path}")
            return

        try:
            # 使用字节缓冲加载模型 完整兼容中文路径及不同 OpenCV 版本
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
            # 兼容扁平阈值字典以及按档位嵌套的默认平衡档位
            thr_src = rec_thr.get("balanced") if isinstance(rec_thr.get("balanced"), Mapping) else rec_thr
            for key in DEFAULT_HEATMAP_THRESHOLDS:
                val = thr_src.get(key)
                if isinstance(val, (int, float)) and math.isfinite(float(val)):
                    self._thresholds[key] = float(val)

        formula = meta.get("input_formula")
        if isinstance(formula, Mapping):
            for attr, field in (
                ("_sigma_deg", "hue_sigma_deg"),
                ("_sat_norm", "sat_norm"),
                ("_val_norm", "val_norm"),
            ):
                val = formula.get(field)
                if isinstance(val, (int, float)) and float(val) > 0.0 and math.isfinite(float(val)):
                    setattr(self, attr, float(val))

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
        """返回生效的热图解码与跟踪门限字典拷贝"""
        return dict(self._thresholds)

    def infer_logits(self, x_5ch: np.ndarray) -> np.ndarray:
        """执行前向推理 支持单样本五通道与批量四维输入张量"""
        if self._net is None:
            raise RuntimeError("TeammateHeatmapInferencer is not initialized with a valid ONNX model")
        arr = np.asarray(x_5ch, dtype=np.float32)
        if arr.ndim == 3:
            if arr.shape != (5, HEATMAP_INPUT_SIZE, HEATMAP_INPUT_SIZE):
                raise ValueError(f"Expected single input (5, 96, 96), got {arr.shape}")
            batch = np.ascontiguousarray(arr[None, ...])
            single = True
        elif arr.ndim == 4:
            if arr.shape[1:] != (5, HEATMAP_INPUT_SIZE, HEATMAP_INPUT_SIZE):
                raise ValueError(f"Expected batched input (B, 5, 96, 96), got {arr.shape}")
            batch = np.ascontiguousarray(arr)
            single = False
        else:
            raise ValueError(f"Expected 3D or 4D input tensor, got ndim={arr.ndim}")

        with self._lock:
            self._net.setInput(batch)
            out = np.asarray(self._net.forward(), dtype=np.float32).copy()
        return out[0] if single else out

    def infer_probs(self, x_5ch: np.ndarray) -> np.ndarray:
        """执行前向推理并返回数值安全的概率热图"""
        return _safe_sigmoid(self.infer_logits(x_5ch))

    def predict_frame(
        self,
        mm_bgr_96: np.ndarray,
        atlas_bgr_96: np.ndarray,
        mate1_hue_deg: float | None,
        mate2_hue_deg: float | None,
        *,
        is_rot: bool = False,
        min_prob: float | None = None,
        dead_slots: Sequence[int] = (),
        max_k: int = 3,
    ) -> dict[int, list[dict[str, float]]] | None:
        """对单帧小地图与底图执行特征构造 推理与亚像素峰值解码 未就绪返回空"""
        if not self.available:
            return None
        x = build_teammate_heatmap_input_5ch(
            mm_bgr_96,
            atlas_bgr_96,
            mate1_hue_deg,
            mate2_hue_deg,
            sigma_deg=self._sigma_deg,
            sat_norm=self._sat_norm,
            val_norm=self._val_norm,
        )
        probs = self.infer_probs(x)
        thr = self._thresholds["t_keep"] if min_prob is None else float(min_prob)
        return decode_teammate_heatmap_peaks(
            probs,
            is_rot=is_rot,
            min_prob=thr,
            dead_slots=dead_slots,
            max_k=max_k,
        )
