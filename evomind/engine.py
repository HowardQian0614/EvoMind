"""EvoMind 引擎：把可训练模型、知识库与「自知力引擎」串起来。

独有能力 —— 自知力引擎（Humility Engine）：
  1. 每个回答都带 Platt 校准后的可信度，而不是模型自说自话的分数；
  2. 低于阈值时主动承认「我不知道」，绝不硬编答案；
  3. 不知道的问题进入学习队列；可选通用大模型兜底，但其答案仅作为「待审核候选」；
  4. 人工确认或纠正后，立刻变成新的训练样本，重新训练即成为自有能力。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .backends import ask_llm, llm_available
from .dataset import KnowledgeBase, make_id, read_jsonl, write_jsonl
from .model import FEATURE_NAMES, Ranker, sigmoid

DEFAULT_THRESHOLD = 0.55


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Engine:
    """线程安全的轻量推理/训练引擎（单进程内共享即可）。"""

    def __init__(self, root: Path | str | None = None, threshold: float = DEFAULT_THRESHOLD) -> None:
        self.root = Path(root) if root else Path(__file__).resolve().parent.parent
        self.data_dir = self.root / "data"
        self.state_dir = self.root / "state"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.threshold = float(threshold)

        self.kb = KnowledgeBase(self.data_dir / "seed.jsonl", self.state_dir / "knowledge.jsonl")
        self.unknown_questions = [
            row["q"] for row in read_jsonl(self.data_dir / "unknown.jsonl") if row.get("q")
        ]
        self.ranker = Ranker()
        self.needs_retrain = False
        self._load_or_train()

    # ---------- 模型生命周期 ----------

    def _load_or_train(self) -> None:
        model_path = self.state_dir / "model.json"
        if model_path.exists():
            try:
                self.ranker.from_dict(json.loads(model_path.read_text(encoding="utf-8")))
                self.ranker.reindex(self.kb.all())
                known = set(self.ranker.doc_ids)
                self.needs_retrain = known != {doc["id"] for doc in self.kb.all()}
                return
            except (ValueError, KeyError, json.JSONDecodeError, TypeError):
                pass  # 模型文件损坏时自动重训，不让用户卡住
        self.train()

    def train(self) -> dict:
        """用当前全部知识重新训练模型并落盘 checkpoint。"""
        self.ranker.train(self.kb.all(), self.unknown_questions)
        self.needs_retrain = False
        checkpoint = self.state_dir / "model.json"
        checkpoint.write_text(
            json.dumps(self.ranker.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return {
            "version": self.ranker.version,
            "training_pairs": self.ranker.training_pairs,
            "trained_at": self.ranker.trained_at,
            "kb_size": len(self.kb),
            "features": list(FEATURE_NAMES),
        }

    # ---------- 推理 ----------

    def answer(self, question: str, use_llm: bool = True) -> dict:
        question = (question or "").strip()
        if not question:
            return self._empty_result(question, "请先输入一个问题。")
        docs = self.kb.all()
        if not docs:
            return self._empty_result(question, "知识库还是空的，请先教我一个问题。")

        raw_scores = self.ranker.raw_scores(question, docs)
        order = sorted(range(len(docs)), key=lambda i: raw_scores[i], reverse=True)
        top = order[0]
        # 自知力：用「领先第二名多少」校准出的可信度，而非绝对分数
        confidence = round(float(self.ranker.confidence(question, docs)), 4)
        alternatives = [
            {
                "id": docs[i]["id"],
                "question": docs[i]["q"],
                "confidence": round(float(sigmoid(self.ranker.platt_a * raw_scores[i] + self.ranker.platt_b)), 4),
            }
            for i in order[1:4]
        ]

        if confidence >= self.threshold:
            doc = docs[top]
            return {
                "question": question,
                "answer": doc["a"],
                "confidence": confidence,
                "id": doc["id"],
                "source": doc.get("source", "seed"),
                "tags": doc.get("tags", []),
                "alternatives": alternatives,
                "abstained": False,
                "from_llm": False,
                "needs_review": False,
                "queue_id": None,
                "version": self.ranker.version,
            }

        # 自知力：低置信 → 承认不知道 + 进入学习队列
        queue_id = self._log_queue(question, confidence, docs[top]["id"])
        base = {
            "question": question,
            "confidence": confidence,
            "id": None,
            "source": None,
            "tags": [],
            "alternatives": alternatives,
            "from_llm": False,
            "needs_review": True,
            "queue_id": queue_id,
            "version": self.ranker.version,
        }

        if use_llm and llm_available():
            generated = ask_llm(question)
            if generated:
                self._update_queue_candidate(queue_id, generated)
                return {
                    **base,
                    "answer": generated,
                    "abstained": False,
                    "from_llm": True,
                    "source": "llm-candidate",
                }

        return {
            **base,
            "answer": (
                f"我不确定这个问题的答案（可信度 {confidence:.0%}，低于阈值 {self.threshold:.0%}）。"
                "我不想在不确定的时候编造。你可以用 `learn` 命令把正确答案教给我，我会立即重新训练。"
            ),
            "abstained": True,
        }

    @staticmethod
    def _empty_result(question: str, message: str) -> dict:
        return {
            "question": question,
            "answer": message,
            "confidence": 0.0,
            "id": None,
            "source": None,
            "tags": [],
            "alternatives": [],
            "abstained": True,
            "from_llm": False,
            "needs_review": False,
            "queue_id": None,
            "version": 0,
        }

    # ---------- 学习队列 ----------

    def _queue_path(self) -> Path:
        return self.state_dir / "learning_queue.jsonl"

    def _log_queue(self, question: str, confidence: float, nearest_id: str | None) -> str:
        queue_id = "u" + make_id(question)[1:]
        rows = read_jsonl(self._queue_path())
        for row in rows:
            if row.get("id") == queue_id and row.get("status") == "pending":
                return queue_id
        rows.append(
            {
                "id": queue_id,
                "q": question,
                "confidence": confidence,
                "nearest_id": nearest_id,
                "candidate_answer": None,
                "status": "pending",
                "created_at": _now(),
            }
        )
        write_jsonl(self._queue_path(), rows)
        return queue_id

    def _update_queue_candidate(self, queue_id: str, candidate: str) -> None:
        rows = read_jsonl(self._queue_path())
        for row in rows:
            if row.get("id") == queue_id:
                row["candidate_answer"] = candidate
                row["source"] = "llm"
        write_jsonl(self._queue_path(), rows)

    def list_queue(self, status: str | None = None) -> list[dict]:
        rows = read_jsonl(self._queue_path())
        return [row for row in rows if status is None or row.get("status") == status]

    def approve(self, queue_id: str, auto_train: bool = True) -> dict:
        """把候选答案转正为自有知识，并重新训练。"""
        row = next((r for r in self.list_queue() if r.get("id") == queue_id), None)
        if row is None:
            raise KeyError(f"待审核队列中没有: {queue_id}")
        answer = row.get("candidate_answer")
        if not answer:
            raise ValueError("该条目没有候选答案，请使用 learn 提供正确答案")
        item = self.learn(row["q"], answer, source="llm-approved", auto_train=auto_train)
        rows = read_jsonl(self._queue_path())
        for entry in rows:
            if entry.get("id") == queue_id:
                entry["status"] = "approved"
                entry["knowledge_id"] = item["id"]
        write_jsonl(self._queue_path(), rows)
        return item

    def reject(self, queue_id: str) -> bool:
        rows = read_jsonl(self._queue_path())
        changed = False
        for row in rows:
            if row.get("id") == queue_id:
                row["status"] = "rejected"
                changed = True
        if changed:
            write_jsonl(self._queue_path(), rows)
        return changed

    def clear_queue(self) -> int:
        rows = read_jsonl(self._queue_path())
        remaining = [r for r in rows if r.get("status") == "pending"]
        write_jsonl(self._queue_path(), remaining)
        return len(rows) - len(remaining)

    # ---------- 教学与纠正 ----------

    def learn(
        self,
        question: str,
        answer: str,
        tags: list[str] | None = None,
        source: str = "user",
        auto_train: bool = True,
    ) -> dict:
        item = self.kb.add(question, answer, tags, source=source)
        self.needs_retrain = True
        if auto_train:
            self.train()
        return item

    def correct(self, item_id: str, new_answer: str, reason: str = "", auto_train: bool = True) -> dict:
        item = self.kb.correct(item_id, new_answer, reason)
        feedback_path = self.state_dir / "feedback.jsonl"
        rows = read_jsonl(feedback_path)
        rows.append(
            {"id": item_id, "answer": new_answer, "reason": reason, "at": _now()}
        )
        write_jsonl(feedback_path, rows)
        self.needs_retrain = True
        if auto_train:
            self.train()
        return item

    # ---------- 评测 ----------

    def evaluate(self) -> dict:
        """在留出集上评测 Top-1 准确率、拒答召回与期望校准误差（ECE）。"""
        rows = read_jsonl(self.data_dir / "eval.jsonl")
        if not rows:
            return {"error": "没有评测集"}
        records: list[tuple[bool, float]] = []
        known_correct = known_total = 0
        unknown_correct = unknown_total = 0
        for row in rows:
            expected = row.get("expect")
            result = self.answer(row["q"], use_llm=False)
            if expected is None:
                ok = bool(result["abstained"])
                unknown_correct += int(ok)
                unknown_total += 1
            else:
                ok = (not result["abstained"]) and result.get("id") == expected
                known_correct += int(ok)
                known_total += 1
            records.append((ok, float(result["confidence"])))

        bins: dict[int, list[bool]] = {}
        for ok, confidence in records:
            key = min(9, int(confidence * 10))
            bins.setdefault(key, []).append(ok)
        ece = sum(
            (len(values) / len(records)) * abs(sum(values) / len(values) - (key + 0.5) / 10)
            for key, values in bins.items()
        )

        metrics = {
            "version": self.ranker.version,
            "kb_size": len(self.kb),
            "n": len(records),
            "top1_accuracy": round(known_correct / max(1, known_total), 4),
            "abstain_recall": round(unknown_correct / max(1, unknown_total), 4),
            "ece": round(ece, 4),
            "mean_confidence": round(sum(c for _, c in records) / len(records), 4),
            "at": _now(),
        }
        metrics_path = self.state_dir / "metrics.jsonl"
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(metrics, ensure_ascii=False) + "\n")
        return metrics

    def stats(self) -> dict:
        queue = read_jsonl(self._queue_path())
        history = read_jsonl(self.state_dir / "metrics.jsonl")
        return {
            "version": self.ranker.version,
            "trained_at": self.ranker.trained_at,
            "kb_size": len(self.kb),
            "training_pairs": self.ranker.training_pairs,
            "features": list(FEATURE_NAMES),
            "threshold": self.threshold,
            "queue_pending": sum(1 for r in queue if r.get("status") == "pending"),
            "queue_total": len(queue),
            "needs_retrain": self.needs_retrain,
            "llm_available": llm_available(),
            "last_metrics": history[-1] if history else None,
            "metrics_history": history[-20:],
        }
