"""离线复盘动态资源调度器 按游戏是否在后台自动切换高速解析与低占用模式"""

from __future__ import annotations

from dataclasses import dataclass
import os
import subprocess
import threading
import time
from typing import Any, Callable

import game_window
import process_info

MODE_TURBO = "turbo"
MODE_ECO = "eco_game_running"

OVERRIDE_AUTO = "auto"
OVERRIDE_ECO = "eco"
OVERRIDE_TURBO = "turbo"
VALID_OVERRIDES = frozenset({OVERRIDE_AUTO, OVERRIDE_ECO, OVERRIDE_TURBO})

_MODE_LABELS = {
    MODE_TURBO: "高速解析",
    MODE_ECO: "低占用模式",
}


def normalize_mode_override(value: Any) -> str:
    """规范化手动解析档位覆盖参数"""
    text = str(value or "").strip().lower()
    if text in ("eco", "eco_game_running", "low"):
        return OVERRIDE_ECO
    if text in ("turbo", "high"):
        return OVERRIDE_TURBO
    return OVERRIDE_AUTO


@dataclass(frozen=True)
class ResourceProfile:
    """当前解析档位资源参数"""

    power_mode: str
    label: str
    apex_running: bool
    shards: int
    ffmpeg_threads: int
    allow_hwaccel: bool
    cv_threads: int
    high_freq_hz: float
    batch_overlap: int
    mode_override: str = OVERRIDE_AUTO

    def to_dict(self) -> dict[str, Any]:
        return {
            "power_mode": self.power_mode,
            "label": self.label,
            "apex_running": self.apex_running,
            "shards": self.shards,
            "ffmpeg_threads": self.ffmpeg_threads,
            "allow_hwaccel": self.allow_hwaccel,
            "cv_threads": self.cv_threads,
            "high_freq_hz": self.high_freq_hz,
            "batch_overlap": self.batch_overlap,
            "mode_override": self.mode_override,
        }


def is_apex_running() -> bool:
    """只读检测 Apex 游戏进程是否正在运行 不打开游戏进程句柄"""
    try:
        return game_window.game_pid() is not None
    except Exception:
        return False


def apply_worker_thread_eco(eco: bool) -> None:
    """在 Windows 下调整当前分析线程优先级 低占用模式主动避让前台游戏"""
    if os.name != "nt":
        return
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        get_thread = kernel32.GetCurrentThread
        get_thread.restype = wintypes.HANDLE
        set_prio = kernel32.SetThreadPriority
        set_prio.argtypes = [wintypes.HANDLE, ctypes.c_int]
        set_prio.restype = wintypes.BOOL
        # 低优先级常数为负一 普通优先级常数为零
        set_prio(get_thread(), -1 if eco else 0)
    except Exception:
        pass


def build_profile(
    apex_running: bool,
    *,
    cpu_count: int | None = None,
    duration_sec: float | None = None,
    mode_override: str = OVERRIDE_AUTO,
) -> ResourceProfile:
    """根据游戏运行态与手动覆盖及核心数计算当前档位参数"""
    ov = normalize_mode_override(mode_override)
    running = bool(apex_running)
    use_eco = (ov == OVERRIDE_ECO) or (ov == OVERRIDE_AUTO and running)
    cores = max(2, int(cpu_count if cpu_count is not None else (os.cpu_count() or 4)))
    if use_eco:
        eco_shards = 2 if cores >= 16 else 1
        if duration_sec is not None and duration_sec > 0:
            eco_shards = max(1, min(eco_shards, int(duration_sec // 60) + 1))
        label = "低占用模式（手动）" if (ov == OVERRIDE_ECO and not running) else _MODE_LABELS[MODE_ECO]
        return ResourceProfile(
            power_mode=MODE_ECO,
            label=label,
            apex_running=running,
            shards=eco_shards,
            ffmpeg_threads=2,
            allow_hwaccel=False,
            cv_threads=2,
            high_freq_hz=10.0,
            batch_overlap=1,
            mode_override=ov,
        )

    # 无游戏运行时预留两核保持系统与界面流畅 其余算力全力用于分段并行解码
    avail = max(2, cores - 2)
    turbo_shards = min(16, max(2, avail // 2 if avail >= 8 else avail))
    if duration_sec is not None and duration_sec > 0:
        # 避免极短视频启动过多子进程 每片至少覆盖 25 秒
        max_useful = max(1, int(duration_sec // 25))
        turbo_shards = max(1, min(turbo_shards, max_useful))
    label = "高速解析（手动）" if (ov == OVERRIDE_TURBO and running) else _MODE_LABELS[MODE_TURBO]
    return ResourceProfile(
        power_mode=MODE_TURBO,
        label=label,
        apex_running=running,
        shards=turbo_shards,
        ffmpeg_threads=2,
        allow_hwaccel=True,
        cv_threads=min(8, max(2, cores // 2)),
        high_freq_hz=20.0,
        batch_overlap=2 if cores >= 8 else 1,
        mode_override=ov,
    )


class AnalyzeResourceGovernor:
    """每秒巡检游戏运行状态 进游戏零秒降权限速 退游戏五秒防抖恢复高速"""

    def __init__(
        self,
        *,
        detector: Callable[[], bool] | None = None,
        recover_delay_sec: float = 5.0,
        poll_interval_sec: float = 1.0,
        cpu_count: int | None = None,
        mode_override: str = OVERRIDE_AUTO,
    ) -> None:
        self._detector = detector or is_apex_running
        self._recover_delay_sec = max(0.0, float(recover_delay_sec))
        self._poll_interval_sec = max(0.2, float(poll_interval_sec))
        self._cpu_count = cpu_count
        self._lock = threading.Lock()
        self._procs: dict[int, subprocess.Popen[Any]] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        initial_apex = bool(self._detector())
        self._eco_active = initial_apex
        self._mode_override = normalize_mode_override(mode_override)
        self._last_apex_seen = time.monotonic() if initial_apex else -1e9
        self._prev_cv_threads: int | None = None
        self._apply_cv_threads(self.current_profile())

    def _effective_eco_locked(self) -> bool:
        if self._mode_override == OVERRIDE_ECO:
            return True
        if self._mode_override == OVERRIDE_TURBO:
            return False
        return self._eco_active

    @property
    def mode_override(self) -> str:
        with self._lock:
            return self._mode_override

    def set_mode_override(self, mode_override: str) -> ResourceProfile:
        """动态切换手动解析档位覆盖并立即生效"""
        active_procs: list[subprocess.Popen[Any]] = []
        with self._lock:
            prev_eco = self._effective_eco_locked()
            ov = normalize_mode_override(mode_override)
            self._mode_override = ov
            new_eco = self._effective_eco_locked()
            eco_now = self._eco_active
            changed = new_eco != prev_eco
            if changed:
                active_procs = list(self._procs.values())
        prof = build_profile(eco_now, cpu_count=self._cpu_count, mode_override=ov)
        if changed:
            self._apply_cv_threads(prof)
            for p in active_procs:
                if p.poll() is None:
                    self._apply_proc_policy(p, new_eco)
        return prof

    def _apply_cv_threads(self, prof: ResourceProfile) -> None:
        try:
            import cv2

            with self._lock:
                if self._prev_cv_threads is None:
                    self._prev_cv_threads = int(cv2.getNumThreads())
            cv2.setNumThreads(int(prof.cv_threads))
        except Exception:
            pass

    def _apply_proc_policy(self, proc: subprocess.Popen[Any], eco: bool) -> None:
        pid = getattr(proc, "pid", None)
        handle = getattr(proc, "_handle", None)
        if not pid:
            return
        try:
            if eco:
                process_info.set_process_priority(pid, process_info.BELOW_NORMAL_PRIORITY_CLASS)
                process_info.throttle(pid, handle=handle)
            else:
                process_info.set_process_priority(pid, process_info.NORMAL_PRIORITY_CLASS)
        except Exception:
            pass

    def current_profile(self, *, duration_sec: float | None = None) -> ResourceProfile:
        with self._lock:
            eco = self._eco_active
            ov = self._mode_override
        return build_profile(eco, cpu_count=self._cpu_count, duration_sec=duration_sec, mode_override=ov)

    def refresh_once(self, now: float | None = None) -> ResourceProfile:
        """执行单次状态检测 并按迟滞规则切换高低占用档位"""
        t_now = time.monotonic() if now is None else float(now)
        running = bool(self._detector())
        switched_to: bool | None = None
        active_procs: list[subprocess.Popen[Any]] = []
        with self._lock:
            prev_eff = self._effective_eco_locked()
            if running:
                self._last_apex_seen = t_now
                if not self._eco_active:
                    self._eco_active = True
            else:
                if self._eco_active and (t_now - self._last_apex_seen) >= self._recover_delay_sec:
                    self._eco_active = False
            new_eff = self._effective_eco_locked()
            if new_eff != prev_eff:
                switched_to = new_eff
                active_procs = list(self._procs.values())
            eco_now = self._eco_active
            ov = self._mode_override

        prof = build_profile(eco_now, cpu_count=self._cpu_count, mode_override=ov)
        if switched_to is not None:
            self._apply_cv_threads(prof)
            for p in active_procs:
                if p.poll() is None:
                    self._apply_proc_policy(p, switched_to)
        return prof

    def register_process(self, proc: subprocess.Popen[Any]) -> None:
        """登记活跃子进程 绑定随主进程退出并立即套用当前优先级策略"""
        try:
            process_info.kill_with_me(proc)
        except Exception:
            pass
        with self._lock:
            pid = getattr(proc, "pid", None)
            if pid:
                self._procs[int(pid)] = proc
            eco = self._effective_eco_locked()
        self._apply_proc_policy(proc, eco)

    def unregister_process(self, proc: subprocess.Popen[Any]) -> None:
        pid = getattr(proc, "pid", None)
        if not pid:
            return
        with self._lock:
            self._procs.pop(int(pid), None)

    def creation_flags(self) -> int:
        flags = int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
        with self._lock:
            eco = self._effective_eco_locked()
        if eco:
            flags |= int(process_info.BELOW_NORMAL_PRIORITY_CLASS)
        return flags

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="replay-governor", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.5)
        with self._lock:
            prev_threads = self._prev_cv_threads
            self._prev_cv_threads = None
        if prev_threads is not None:
            try:
                import cv2

                cv2.setNumThreads(int(prev_threads))
            except Exception:
                pass

    def _loop(self) -> None:
        while not self._stop.wait(self._poll_interval_sec):
            try:
                self.refresh_once()
            except Exception:
                pass

    def __enter__(self) -> AnalyzeResourceGovernor:
        self.refresh_once()
        self.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.stop()
