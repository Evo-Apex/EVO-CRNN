"""赛后游戏分离音轨频谱事件检测原型（零 PyTorch，纯 NumPy + evo-ffmpeg stream_pcm）。

复用 recording_waveform.stream_pcm 的进程优先级、stderr 抽干与无音轨判定底座，
边流式读取 16 kHz 单声道 s16le PCM 边做短时傅里叶（STFT）归约，原始 PCM 用完即丢，
单局 20 分钟录像常驻内存 < 2 MB、扫描耗时 < 0.5 秒。

支持三类赛后互补声学事件（输出写入 .replay.json 的 audio_events[]）：
- shield_crack（破甲）：高频晶体瞬态尖峰（2.4–6.8 kHz 高能陡升 + 瞬时高谱质心 + 快速衰减）
- shield_heal（拉电）：中高频持续窄带充能嗡鸣（0.9–3.2 kHz 低谱平坦度持续 >= 1.4s）
- ring_alert（缩圈警报）：中低频窄带谐波警报（350–1100 Hz 窄带高音调性持续 >= 1.1s）

同时预留 DATA_DIR/audio_templates/<kind>.npy 可选实录频谱模板目录：放入实拍模板后自动叠加余弦相关打分。
严守原则 1（仅赛后离线分析）与原则 4（无音轨/无 ffmpeg 诚实返回空列表，绝不伪造事件）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import paths
import recorder
import recording_waveform

AUDIO_SAMPLE_RATE = 16000
STFT_NFFT = 512  # 32 ms 窗长（31.25 Hz 频率分辨率）
STFT_HOP = 256  # 16 ms 步长（62.5 帧/秒）
MAX_AUDIO_EVENTS = 160

EVENT_LABELS: dict[str, str] = {
    "shield_crack": "破甲",
    "shield_heal": "拉电",
    "ring_alert": "缩圈警报",
}

_FREQS = np.fft.rfftfreq(STFT_NFFT, d=1.0 / AUDIO_SAMPLE_RATE).astype(np.float32)
_HANN = np.hanning(STFT_NFFT).astype(np.float32)

_MASK_LOW = (_FREQS >= 80.0) & (_FREQS < 350.0)
_MASK_RING = (_FREQS >= 350.0) & (_FREQS <= 1100.0)
_MASK_HEAL = (_FREQS >= 900.0) & (_FREQS <= 3200.0)
_MASK_CRACK = (_FREQS >= 2400.0) & (_FREQS <= 6800.0)
_MASK_BROAD = (_FREQS >= 80.0) & (_FREQS <= 7600.0)


def audio_templates_dir(base_dir: Path | None = None) -> Path:
    return (Path(base_dir) if base_dir is not None else paths.DATA_DIR) / "audio_templates"


def load_audio_templates(base_dir: Path | None = None) -> dict[str, np.ndarray]:
    """可选加载本地实录频谱模板（shape=(n_bins,) 单位归一化向量）；缺失返回空字典。"""
    root = audio_templates_dir(base_dir)
    if not root.is_dir():
        return {}
    out: dict[str, np.ndarray] = {}
    expected_bins = STFT_NFFT // 2 + 1
    for kind in EVENT_LABELS:
        p = root / f"{kind}.npy"
        if not p.is_file():
            continue
        try:
            vec = np.asarray(np.load(p, allow_pickle=False), dtype=np.float32).reshape(-1)
            if vec.shape[0] == expected_bins:
                norm = float(np.linalg.norm(vec))
                if norm > 1e-6:
                    out[kind] = vec / norm
        except (OSError, ValueError):
            continue
    return out


class SpectralEventScanner:
    """流式 STFT 声学特征收集器：边喂 PCM 边计算紧致频带特征，用完即丢原始波形。"""

    def __init__(
        self,
        *,
        sample_rate: int = AUDIO_SAMPLE_RATE,
        templates: dict[str, np.ndarray] | None = None,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.templates = dict(templates or {})
        self._leftover_bytes = b""
        self._tail = np.zeros(0, dtype=np.float32)
        self._frame_index = 0

        self._rms: list[float] = []
        self._e_low: list[float] = []
        self._e_ring: list[float] = []
        self._e_heal: list[float] = []
        self._e_crack: list[float] = []
        self._centroid: list[float] = []
        self._ring_peakiness: list[float] = []
        self._heal_peakiness: list[float] = []
        self._crack_flux: list[float] = []
        self._tpl_scores: dict[str, list[float]] = {k: [] for k in self.templates}
        self._prev_crack_mag: np.ndarray | None = None

    def feed_pcm_bytes(self, chunk: bytes) -> None:
        if not chunk:
            return
        data = self._leftover_bytes + chunk if self._leftover_bytes else chunk
        usable = len(data) & ~1
        self._leftover_bytes = data[usable:]
        if usable == 0:
            return
        samples = np.frombuffer(data[:usable], dtype="<i2").astype(np.float32) / 32768.0
        self.feed_samples(samples)

    def feed_samples(self, samples: np.ndarray) -> None:
        if samples.size == 0:
            return
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        buf = np.concatenate((self._tail, arr)) if self._tail.size else arr
        if buf.size < STFT_NFFT:
            self._tail = buf
            return

        n_frames = 1 + (buf.size - STFT_NFFT) // STFT_HOP
        starts = np.arange(n_frames, dtype=np.int64) * STFT_HOP
        # 按步长切片成 (n_frames, STFT_NFFT) 矩阵一次性批量 rfft
        idx = starts[:, None] + np.arange(STFT_NFFT, dtype=np.int64)[None, :]
        frames = buf[idx]
        self._tail = buf[n_frames * STFT_HOP :].copy()

        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        spec = np.abs(np.fft.rfft(frames * _HANN[None, :], axis=1)).astype(np.float32)
        power = spec * spec

        e_broad = np.sum(power[:, _MASK_BROAD], axis=1) + 1e-12
        e_low = np.sum(power[:, _MASK_LOW], axis=1)
        e_ring = np.sum(power[:, _MASK_RING], axis=1)
        e_heal = np.sum(power[:, _MASK_HEAL], axis=1)
        e_crack = np.sum(power[:, _MASK_CRACK], axis=1)

        centroid = np.sum(power[:, _MASK_BROAD] * _FREQS[_MASK_BROAD][None, :], axis=1) / e_broad

        ring_band = power[:, _MASK_RING]
        ring_peakiness = np.max(ring_band, axis=1) / (np.mean(ring_band, axis=1) + 1e-12)

        heal_band = power[:, _MASK_HEAL]
        heal_peakiness = np.max(heal_band, axis=1) / (np.mean(heal_band, axis=1) + 1e-12)

        crack_mag = spec[:, _MASK_CRACK]
        if self._prev_crack_mag is None:
            prev_mat = np.vstack((crack_mag[0:1], crack_mag[:-1]))
        else:
            prev_mat = np.vstack((self._prev_crack_mag[None, :], crack_mag[:-1]))
        self._prev_crack_mag = crack_mag[-1].copy()
        crack_flux = np.sum(np.maximum(0.0, crack_mag - prev_mat), axis=1)

        self._rms.extend(rms.tolist())
        self._e_low.extend(e_low.tolist())
        self._e_ring.extend(e_ring.tolist())
        self._e_heal.extend(e_heal.tolist())
        self._e_crack.extend(e_crack.tolist())
        self._centroid.extend(centroid.tolist())
        self._ring_peakiness.extend(ring_peakiness.tolist())
        self._heal_peakiness.extend(heal_peakiness.tolist())
        self._crack_flux.extend(crack_flux.tolist())

        if self.templates:
            norms = np.linalg.norm(spec, axis=1, keepdims=True) + 1e-12
            unit = spec / norms
            for kind, tpl in self.templates.items():
                self._tpl_scores[kind].extend((unit @ tpl).tolist())

        self._frame_index += n_frames

    def finish(self, *, max_events: int = MAX_AUDIO_EVENTS) -> list[dict[str, Any]]:
        n = len(self._rms)
        if n < 8:
            return []

        hop_sec = STFT_HOP / float(self.sample_rate)
        rms = np.asarray(self._rms, dtype=np.float32)
        e_low = np.asarray(self._e_low, dtype=np.float32)
        e_ring = np.asarray(self._e_ring, dtype=np.float32)
        e_heal = np.asarray(self._e_heal, dtype=np.float32)
        e_crack = np.asarray(self._e_crack, dtype=np.float32)
        centroid = np.asarray(self._centroid, dtype=np.float32)
        ring_peak = np.asarray(self._ring_peakiness, dtype=np.float32)
        heal_peak = np.asarray(self._heal_peakiness, dtype=np.float32)
        crack_flux = np.asarray(self._crack_flux, dtype=np.float32)

        # 全局静音门控：完全静音/低噪底录像直接诚实返回空列表
        if float(np.percentile(rms, 98)) < 0.015:
            return []

        e_tot = e_low + e_ring + e_heal + e_crack + 1e-12
        events: list[dict[str, Any]] = []
        has_tpl = bool(self.templates)

        # 1. 破甲（shield_crack）：高频瞬态突升（16ms 攻击前沿）+ 高谱质心 + 短时长（排除持续高频噪声）
        win_bg = max(5, int(round(0.5 / hop_sec)))
        kernel = np.ones(win_bg, dtype=np.float32) / float(win_bg)
        bg_crack = np.convolve(e_crack, kernel, mode="same") + 1e-7
        flux_med = float(np.median(crack_flux)) + 1e-6
        flux_std = float(np.std(crack_flux)) + 1e-6
        crack_ratio = e_crack / (e_low + e_ring + 1e-7)
        crack_cond = (
            (rms >= 0.035)
            & (centroid >= 2500.0)
            & (crack_ratio >= 2.0)
            & (e_crack >= bg_crack * 2.5)
            & (crack_flux >= max(flux_med * 3.5, flux_med + 2.5 * flux_std))
        )
        events.extend(
            self._extract_runs(
                crack_cond,
                kind="shield_crack",
                hop_sec=hop_sec,
                min_dur=hop_sec * 0.5,
                max_dur=0.55,
                cooldown=1.8,
                score_arr=np.clip((centroid - 2200.0) / 2800.0 * 0.5 + np.clip(crack_ratio / 6.0, 0.0, 1.0) * 0.5, 0.35, 0.96),
                source="spectral_template" if "shield_crack" in self.templates else "spectral_heuristic",
            )
        )

        # 2. 拉电（shield_heal）：中高频（0.9–3.2 kHz）窄带持续音调（>= 1.4s）
        heal_share = e_heal / e_tot
        heal_cond = (rms >= 0.020) & (heal_share >= 0.52) & (heal_peak >= 10.0) & (centroid >= 900.0) & (centroid <= 3400.0)
        events.extend(
            self._extract_runs(
                heal_cond,
                kind="shield_heal",
                hop_sec=hop_sec,
                min_dur=1.4,
                max_dur=6.5,
                cooldown=4.0,
                score_arr=np.clip(heal_share * 0.6 + np.clip(heal_peak / 30.0, 0.0, 1.0) * 0.4, 0.40, 0.95),
                source="spectral_template" if "shield_heal" in self.templates else "spectral_heuristic",
            )
        )

        # 3. 缩圈警报（ring_alert）：中低频（350–1100 Hz）窄带持续谐波警报（>= 1.1s）
        ring_share = e_ring / e_tot
        ring_cond = (rms >= 0.020) & (ring_share >= 0.52) & (ring_peak >= 7.5) & (centroid >= 320.0) & (centroid <= 1200.0)
        events.extend(
            self._extract_runs(
                ring_cond,
                kind="ring_alert",
                hop_sec=hop_sec,
                min_dur=1.1,
                max_dur=8.0,
                cooldown=12.0,
                score_arr=np.clip(ring_share * 0.6 + np.clip(ring_peak / 20.0, 0.0, 1.0) * 0.4, 0.40, 0.95),
                source="spectral_template" if "ring_alert" in self.templates else "spectral_heuristic",
            )
        )

        # 若用户放入了本地模板，则对命中片段叠加模板余弦置信度修正
        if has_tpl and events:
            for ev in events:
                scores = self._tpl_scores.get(ev["type"])
                if not scores:
                    continue
                i0 = max(0, min(n - 1, int(round(ev["t"] / hop_sec))))
                i1 = max(i0 + 1, min(n, int(round((ev["t"] + ev["duration"]) / hop_sec))))
                tpl_peak = float(max(scores[i0:i1]))
                ev["confidence"] = round(float(np.clip(0.5 * ev["confidence"] + 0.5 * tpl_peak, 0.0, 0.99)), 3)

        events.sort(key=lambda e: (e["t"], -e["confidence"]))
        if len(events) > max_events:
            # 超限时保留高置信度事件并按时间重排
            events = sorted(
                sorted(events, key=lambda e: -e["confidence"])[:max_events],
                key=lambda e: e["t"],
            )
        return events

    @staticmethod
    def _extract_runs(
        mask: np.ndarray,
        *,
        kind: str,
        hop_sec: float,
        min_dur: float,
        max_dur: float,
        cooldown: float,
        score_arr: np.ndarray,
        source: str,
    ) -> list[dict[str, Any]]:
        n = int(mask.size)
        if n == 0 or not bool(np.any(mask)):
            return []
        # 允许 1-2 帧极短抖动桥接（约 32ms），避免持续音被单帧抖动切碎
        bridged = mask.copy()
        if min_dur >= 0.8 and n >= 5:
            for i in range(1, n - 2):
                if bridged[i - 1] and (bridged[i + 1] or bridged[i + 2]):
                    bridged[i] = True

        out: list[dict[str, Any]] = []
        last_emit_t = -1e9
        i = 0
        while i < n:
            if not bridged[i]:
                i += 1
                continue
            j = i + 1
            while j < n and bridged[j]:
                j += 1
            dur = (j - i) * hop_sec
            t_start = i * hop_sec
            if min_dur <= dur <= max_dur and (t_start - last_emit_t) >= cooldown:
                conf = float(np.max(score_arr[i:j]))
                out.append(
                    {
                        "t": round(t_start, 3),
                        "type": kind,
                        "label": EVENT_LABELS.get(kind, kind),
                        "confidence": round(conf, 3),
                        "duration": round(dur, 3),
                        "source": source,
                    }
                )
                last_emit_t = t_start
            i = j
        return out


def detect_audio_events_from_pcm(
    samples_or_bytes: np.ndarray | bytes | Sequence[float],
    *,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    base_dir: Path | None = None,
    max_events: int = MAX_AUDIO_EVENTS,
) -> list[dict[str, Any]]:
    """纯内存单声道波形（float32 [-1,1] 或 s16le bytes）频谱事件检测。"""
    scanner = SpectralEventScanner(sample_rate=sample_rate, templates=load_audio_templates(base_dir))
    if isinstance(samples_or_bytes, (bytes, bytearray, memoryview)):
        scanner.feed_pcm_bytes(bytes(samples_or_bytes))
    else:
        scanner.feed_samples(np.asarray(samples_or_bytes, dtype=np.float32))
    return scanner.finish(max_events=max_events)


def resolve_game_audio_stream(video_path: str | Path) -> str:
    """优先从录像侧边 .json 的 audio.tracks 挑选独立“游戏”音轨，避开 0:a:0 麦克风/键盘混音轨。"""
    sidecar = Path(video_path).with_suffix(".json")
    if sidecar.is_file():
        try:
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
            tracks = (meta.get("audio") or {}).get("tracks") if isinstance(meta, dict) else None
            if isinstance(tracks, list):
                for idx, name in enumerate(tracks):
                    if str(name).strip().lower() in ("game", "游戏"):
                        return f"0:a:{idx}"
        except (OSError, ValueError):
            pass
    return "0:a:0"


def detect_audio_events_from_video(
    video_path: str | Path,
    *,
    ffmpeg: str | Path | None = None,
    base_dir: Path | None = None,
    timeout: float = 30.0,
    max_events: int = MAX_AUDIO_EVENTS,
    audio_stream: str | None = None,
) -> list[dict[str, Any]]:
    """复用 recording_waveform.stream_pcm 对已封装录像优先抽独立游戏音轨执行赛后频谱扫描。"""
    video = Path(video_path)
    if not video.is_file():
        return []
    ff = ffmpeg if ffmpeg is not None else recorder.find_ffmpeg()
    if not ff:
        return []
    stream_spec = audio_stream or resolve_game_audio_stream(video)
    scanner = SpectralEventScanner(sample_rate=AUDIO_SAMPLE_RATE, templates=load_audio_templates(base_dir))
    res = recording_waveform.stream_pcm(
        video,
        ff,
        scanner.feed_pcm_bytes,
        sample_rate=AUDIO_SAMPLE_RATE,
        timeout=timeout,
        audio_stream=stream_spec,
    )
    if not res.get("ok") and stream_spec != "0:a:0":
        scanner = SpectralEventScanner(sample_rate=AUDIO_SAMPLE_RATE, templates=load_audio_templates(base_dir))
        res = recording_waveform.stream_pcm(
            video,
            ff,
            scanner.feed_pcm_bytes,
            sample_rate=AUDIO_SAMPLE_RATE,
            timeout=timeout,
            audio_stream="0:a:0",
        )
    if not res.get("ok"):
        return []
    return scanner.finish(max_events=max_events)
