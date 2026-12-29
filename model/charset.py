from __future__ import annotations

from typing import Iterable

# v1/v1.1 default HUD alphabet: 0-9 digits plus '+', '-', '?'.
CHARSET = "0123456789+-?"
# v2 unified numeric alphabet (HUD + Summary + XP): adds ':' (duration) and '/' (KDA).
CHARSET_V2 = "0123456789+-?:/"
CHARSET_PRESETS: dict[str, str] = {
    "v1": CHARSET,
    "v2": CHARSET_V2,
}

BLANK_INDEX = 0
CHAR_TO_INDEX = {ch: idx + 1 for idx, ch in enumerate(CHARSET)}
INDEX_TO_CHAR = {idx: ch for ch, idx in CHAR_TO_INDEX.items()}
NUM_CLASSES = len(CHARSET) + 1  # blank + 13 symbols


def resolve_charset(spec: str | None) -> str:
    if not spec:
        return CHARSET
    if spec in CHARSET_PRESETS:
        return CHARSET_PRESETS[spec]
    if len(set(spec)) != len(spec):
        raise ValueError(f"Duplicate characters in custom charset: {spec!r}")
    return spec


def charset_maps(charset: str = CHARSET) -> tuple[dict[str, int], dict[int, str]]:
    if charset == CHARSET:
        return CHAR_TO_INDEX, INDEX_TO_CHAR
    c2i = {ch: idx + 1 for idx, ch in enumerate(charset)}
    i2c = {idx: ch for ch, idx in c2i.items()}
    return c2i, i2c


def num_classes_for_charset(charset: str = CHARSET) -> int:
    return len(charset) + 1


def encode_text(text: str, charset: str = CHARSET) -> list[int]:
    c2i, _ = charset_maps(charset)
    try:
        return [c2i[ch] for ch in text]
    except KeyError as exc:
        raise ValueError(f"Character {exc.args[0]!r} is not in charset {charset!r}") from exc


def decode_text(indices: Iterable[int], charset: str = CHARSET) -> str:
    _, i2c = charset_maps(charset)
    chars: list[str] = []
    for index in indices:
        index = int(index)
        if index == BLANK_INDEX:
            continue
        try:
            chars.append(i2c[index])
        except KeyError as exc:
            raise ValueError(f"Invalid class index: {index}") from exc
    return "".join(chars)
