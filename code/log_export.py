"""读取本地与导出日志：兼容新前缀、旧版日志和旧版倒序压缩包，按原写入顺序分析。"""

import re

# 墙上时间；旧日志到秒，新日志到毫秒
_WALL = r"[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{3})?"
_COLUMN = "  │  "
# 新前缀：[单调秒 墙上时间(毫秒)] [I/W/E|文件模块] 消息
_NEW_ENTRY = re.compile(rf"^\[([0-9]+(?:\.[0-9]+)?) ({_WALL})\] \[([DIWEC])\|([^\]\r\n]+)\] (.*)$")
# 旧版：墙上时间 [级别] 消息；旧版倒序导出在时间后还有双栏分隔符
_OLD_ENTRY = re.compile(rf"^({_WALL})({_COLUMN}| )(.*)$")
# 兼容老无级别日志与旧 [INFO]/[WARN]/[ERROR] 日志
_OLD_LEVEL = re.compile(r"^\[(?:DEBUG|INFO|WARN|WARNING|ERROR|CRITICAL)\] ")


def chronological_entries(path):
    """按原写入顺序产出带续行的记录。支持新旧正序混排，以及旧版倒序压缩包。"""
    with open(path, encoding="utf-8-sig", errors="replace") as stream:
        legacy_reversed = None
        rows = []
        current = None

        def flush():
            nonlocal current
            if current is None:
                return
            entry = (current[0], "\n".join(current[1]))
            current = None
            if legacy_reversed:
                rows.append(entry)
                return None
            return entry

        for raw_line in stream:
            line = raw_line.rstrip("\r\n")
            new_match = _NEW_ENTRY.match(line)
            old_match = None if new_match else _OLD_ENTRY.match(line)
            if new_match or old_match:
                if (ready := flush()) is not None:
                    yield ready
                if new_match:
                    _mono, stamp, _level, _module, message = new_match.groups()
                    if legacy_reversed is None:
                        legacy_reversed = False
                else:
                    stamp, separator, message = old_match.groups()
                    message = _OLD_LEVEL.sub("", message, count=1)
                    if legacy_reversed is None:
                        # 此处有意为之 仅按首条旧记录的栏位判定是否为倒序导出
                        legacy_reversed = separator == _COLUMN
                current = [stamp, [message]]
            elif current is not None:
                if not line or line.startswith(("Fatal Python error:", "Windows fatal exception:")):
                    if (ready := flush()) is not None:
                        yield ready
                else:
                    current[1].append(line)
        if (ready := flush()) is not None:
            yield ready
    yield from reversed(rows)
