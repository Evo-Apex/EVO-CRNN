"""Shared path bootstrap helpers for tests."""

from pathlib import Path
from contextlib import contextmanager
import logging
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "code"
TOOLS = ROOT / "tools"


def ensure_path(*dirs: Path) -> None:
    """Insert each directory at the front of sys.path if not already present."""
    for d in reversed(dirs):
        s = str(d)
        if s not in sys.path:
            sys.path.insert(0, s)


def add_tools_path() -> Path:
    """Ensure tools/ is on sys.path and return its Path."""
    ensure_path(TOOLS)
    return TOOLS


def panel_css(read=None) -> str:
    """面板的全部样式：panel/static/style.css 只是入口，各页的样式在它 @import 的 style_*.css 里，
    这里按顺序拼回一整份（和拆开以前一样读）。read(文件名) 不给时从磁盘读，给了可以经面板取（client.get）。"""
    import re
    static = ROOT / "panel" / "static"
    if read is None:
        read = lambda name: (static / name).read_text(encoding="utf-8")
    return re.sub(r'@import url\("([^"]+)"\);[^\n]*\n', lambda m: read(m.group(1)), read("style.css"))


def panel_template(name: str) -> str:
    """面板模板的源码，拆出去的片段拼回原处：大模板只是入口，几段搬进了同目录的 _<页面>_*.html，
    在原处用顶格的一行 {% include "片段" %} 放回去；这里把那一行换回片段的内容（去掉片段末尾的 {#- 说明 #}），
    和拆开以前的那一整份一样读。"""
    import re
    templates = ROOT / "panel" / "templates"

    def fragment(m):
        text = panel_template(m.group(1))
        return re.sub(r"\{#-(?:(?!#\}).)*#\}\n?\Z", "", text, flags=re.S)
    text = (templates / name).read_text(encoding="utf-8")
    return re.sub(r'^\{% include "(_[^"]+)" %\}\n', fragment, text, flags=re.M)


def wait_until(predicate, timeout: float = 5.0, interval: float = 0.01) -> bool:
    """轮询等待条件成立，避免测试用短 sleep 硬赌后台线程或磁盘调度耗时。"""
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            return False
        time.sleep(interval)
    return True


def join_thread(name: str, timeout: float = 5.0) -> None:
    """等待指定名称的后台测试线程退出，避免残留线程串扰后续用例。"""
    current = threading.current_thread()
    for t in list(threading.enumerate()):
        if t.name == name and t is not current:
            t.join(timeout)


def track_inflight_waiters(flight, count: int) -> threading.Event:
    """包装 single-flight 的 flight['event'].wait，待 count 个并发调用方进入等待后置位事件。"""
    if not isinstance(flight, dict) or not hasattr(flight.get("event"), "wait"):
        raise AssertionError(f"single-flight 未进入在途状态或缺少 event.wait: {flight!r}")
    ready = threading.Event()
    event = flight["event"]
    orig_wait = event.wait
    lock = threading.Lock()
    joined = 0

    def tracked_wait(*args, **kwargs):
        nonlocal joined
        with lock:
            joined += 1
            if joined >= count:
                ready.set()
        return orig_wait(*args, **kwargs)

    event.wait = tracked_wait
    return ready


@contextmanager
def capture_evo_logs(level=logging.DEBUG, *, formatted=False, target=None):
    """捕获 evo 日志器，替代旧的 log=列表回调；默认返回消息正文，formatted=True 时带统一前缀。"""
    ensure_path(CODE)
    import evo_log

    evo_log.reset_rate_limits()
    logger = logging.getLogger("evo")
    old_handlers, old_level, old_propagate = logger.handlers[:], logger.level, logger.propagate
    lines = [] if target is None else target

    class _Capture(logging.Handler):
        def emit(self, record):
            lines.append(self.format(record) if formatted else record.getMessage())

    handler = _Capture(level)
    if formatted:
        handler.setFormatter(evo_log.EvoFormatter())
    logger.handlers = [handler]
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    try:
        yield lines
    finally:
        logger.handlers = old_handlers
        logger.setLevel(old_level)
        logger.propagate = old_propagate


_evo_capture = None


def evo_log_list(level=logging.DEBUG):
    """测试用日志列表：安装捕获处理器并返回列表；下一次创建新列表时切换到新列表。"""
    global _evo_capture
    _evo_capture = capture_evo_logs(level)
    return _evo_capture.__enter__()
