from __future__ import annotations

from typing import Iterable

# User-confirmed target alphabet: 0-9 digits plus '+', '-', '?'.
CHARSET = "0123456789+-?"
BLANK_INDEX = 0
CHAR_TO_INDEX = {ch: idx + 1 for idx, ch in enumerate(CHARSET)}
INDEX_TO_CHAR = {idx: ch for ch, idx in CHAR_TO_INDEX.items()}
NUM_CLASSES = len(CHARSET) + 1  # blank + 13 symbols


def encode_text(text: str) -> list[int]:
    try:
        return [CHAR_TO_INDEX[ch] for ch in text]
    except KeyError as exc:
        raise ValueError(f"Character {exc.args[0]!r} is not in charset {CHARSET!r}") from exc


def decode_text(indices: Iterable[int]) -> str:
    chars: list[str] = []
    for index in indices:
        index = int(index)
        if index == BLANK_INDEX:
            continue
        try:
            chars.append(INDEX_TO_CHAR[index])
        except KeyError as exc:
            raise ValueError(f"Invalid class index: {index}") from exc
    return "".join(chars)
