"""零依赖的中英文混合分词器。

英文按词切分，中文按「单字 + 相邻二字词」切分。
之所以不引入 jieba 等分词库，是为了让整个项目在纯净 Python 环境下即可训练与推理。
"""

from __future__ import annotations

import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u3400-\u9fff]+", re.IGNORECASE)
_KEEP_RE = re.compile(r"[a-z0-9\u3400-\u9fff]+", re.IGNORECASE)


def normalize(text: str) -> str:
    """只保留中英文与数字，统一为空格分隔，便于精确匹配比较。"""
    return " ".join(_KEEP_RE.findall((text or "").lower()))


def tokenize(text: str) -> list[str]:
    """返回 token 列表；中文同时产出单字与 bigram，兼顾召回与区分度。"""
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(normalize(text)):
        piece = match.group(0)
        if piece[0].isascii():
            tokens.append(piece)
        else:
            tokens.extend(piece)  # 单字
            tokens.extend(piece[i : i + 2] for i in range(len(piece) - 1))  # 二字词
    return tokens


def counts(text: str) -> Counter[str]:
    """返回 token 词频。"""
    return Counter(tokenize(text))


def unique(text: str) -> set[str]:
    """返回去重 token 集合。"""
    return set(tokenize(text))
