"""知识库与样本集的读写、持久化。

一条知识记录：
    {"id": "q1a2b3c4", "q": "问题", "a": "答案", "tags": ["数学"], "source": "seed"}

数据以 JSONL 存储，纯文本、可 diff、可手工编辑，便于社区协作训练。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Iterator


def read_jsonl(path: Path | str) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # 跳过坏行，保证单个损坏样本不会拖垮整个模型
    return rows


def write_jsonl(path: Path | str, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def make_id(question: str) -> str:
    """用问题文本生成稳定短 ID，重复提问不会产生重复记录。"""
    digest = hashlib.sha1(question.strip().lower().encode("utf-8")).hexdigest()[:8]
    return "q" + digest


class KnowledgeBase:
    """可增长的知识库：种子数据 + 用户持续注入的数据。"""

    def __init__(self, seed_path: Path | str, state_path: Path | str) -> None:
        self.seed_path = Path(seed_path)
        self.state_path = Path(state_path)
        self._rows: dict[str, dict] = {}
        for row in read_jsonl(self.seed_path):
            if row.get("q") and row.get("a"):
                row.setdefault("id", make_id(row["q"]))
                row.setdefault("tags", [])
                row.setdefault("source", "seed")
                self._rows[row["id"]] = row
        for row in read_jsonl(self.state_path):
            if row.get("q") and row.get("a"):
                row.setdefault("id", make_id(row["q"]))
                row.setdefault("tags", [])
                row.setdefault("source", "user")
                self._rows[row["id"]] = row  # 用户数据可覆盖同 ID 种子数据

    def all(self) -> list[dict]:
        return list(self._rows.values())

    def get(self, item_id: str) -> dict | None:
        return self._rows.get(item_id)

    def find_by_question(self, question: str) -> dict | None:
        item_id = make_id(question)
        return self._rows.get(item_id)

    def add(self, question: str, answer: str, tags: list[str] | None = None, source: str = "user") -> dict:
        question, answer = question.strip(), answer.strip()
        if not question or not answer:
            raise ValueError("问题和答案都不能为空")
        row = {
            "id": make_id(question),
            "q": question,
            "a": answer,
            "tags": tags or [],
            "source": source,
        }
        self._rows[row["id"]] = row
        self.save()
        return row

    def correct(self, item_id: str, new_answer: str, reason: str = "") -> dict:
        row = self._rows.get(item_id)
        if row is None:
            raise KeyError(f"未知知识条目: {item_id}")
        row = dict(row)
        row["a"] = new_answer.strip()
        row["source"] = row.get("source", "seed") + "+corrected"
        if reason:
            row["correction_reason"] = reason
        self._rows[item_id] = row
        self.save()
        return row

    def save(self) -> None:
        """只持久化用户新增/修正过的条目，种子数据仍由 data/seed.jsonl 维护。"""
        user_rows = [row for row in self._rows.values() if row.get("source") != "seed"]
        write_jsonl(self.state_path, user_rows)

    def __len__(self) -> int:
        return len(self._rows)
