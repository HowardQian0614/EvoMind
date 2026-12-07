"""可训练的学习排序模型（Learning-to-Rank）。

这不是硬编码规则：模型用梯度下降从问答样本中学习 8 维匹配特征的最优权重，
再用 Platt Scaling 把原始分数校准为「可信概率」。知识增加后重新训练即可进化。

整体思路与工业界搜索/问答的召回排序一致，只是全部用标准库实现，零依赖、可审计。
"""

from __future__ import annotations

import math
import random
from collections import Counter
from datetime import datetime, timezone

from .tokenizer import counts, normalize, tokenize

FEATURE_NAMES = (
    "cos_question",
    "cos_answer",
    "coverage_question",
    "coverage_answer",
    "jaccard_question",
    "idf_coverage",
    "coverage_tag",
    "length_similarity",
)
N_FEATURES = len(FEATURE_NAMES)


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


class Ranker:
    """把 (问题, 候选知识) 映射为一个校准后的相关概率。"""

    def __init__(self) -> None:
        self.idf: dict[str, float] = {}
        self.doc_ids: list[str] = []
        self._q_text: list[str] = []
        self._q_counts: list[Counter[str]] = []
        self._a_counts: list[Counter[str]] = []
        self._q_norm: list[float] = []
        self._a_norm: list[float] = []
        self._q_sets: list[set[str]] = []
        self._a_sets: list[set[str]] = []
        self._tag_sets: list[set[str]] = []
        self.w: list[float] = [0.0] * N_FEATURES
        self.b: float = 0.0
        self.platt_a: float = 1.0
        self.platt_b: float = 0.0
        self.version: int = 0
        self.trained_at: str = ""
        self.training_pairs: int = 0

    # ---------- 索引 ----------

    def _build_idf(self, docs: list[dict]) -> None:
        df: Counter[str] = Counter()
        for doc in docs:
            df.update(set(tokenize(doc.get("q", "") + " " + doc.get("a", ""))))
            df.update(set(tokenize(" ".join(doc.get("tags", [])))))
        n = max(1, len(docs))
        self.idf = {tok: math.log((n + 1) / (freq + 1)) + 1.0 for tok, freq in df.items()}

    def reindex(self, docs: list[dict]) -> None:
        """用已保存的 IDF 为当前知识库重建索引（不重训权重）。"""
        self.doc_ids = [doc["id"] for doc in docs]
        self._q_text = [doc.get("q", "") for doc in docs]
        self._q_counts = [counts(doc.get("q", "")) for doc in docs]
        self._a_counts = [counts(doc.get("a", "")) for doc in docs]
        self._q_sets = [set(c) for c in self._q_counts]
        self._a_sets = [set(c) for c in self._a_counts]
        self._tag_sets = [
            set(t for tag in doc.get("tags", []) for t in tokenize(tag)) for doc in docs
        ]
        self._q_norm = [self._norm(c) for c in self._q_counts]
        self._a_norm = [self._norm(c) for c in self._a_counts]

    def _weight(self, token: str) -> float:
        return self.idf.get(token, math.log(2.0) + 1.0)  # 未登录词给保守权重

    def _norm(self, counter: Counter[str]) -> float:
        return math.sqrt(sum((v * self._weight(t)) ** 2 for t, v in counter.items())) or 1.0

    def _cosine(self, query_counts: Counter[str], doc_counts: Counter[str], doc_norm: float, q_norm: float) -> float:
        shared = set(query_counts) & set(doc_counts)
        numerator = sum(
            query_counts[t] * doc_counts[t] * self._weight(t) ** 2 for t in shared
        )
        return numerator / (q_norm * doc_norm)

    # ---------- 特征 ----------

    def features(self, question: str, doc_index: int) -> list[float]:
        q_tokens = tokenize(question)
        q_set = set(q_tokens)
        q_counts = Counter(q_tokens)
        q_norm = self._norm(q_counts)

        dq, da = self._q_sets[doc_index], self._a_sets[doc_index]
        tags = self._tag_sets[doc_index]
        union = q_set | dq
        evidence = dq | da | tags

        return [
            self._cosine(q_counts, self._q_counts[doc_index], self._q_norm[doc_index], q_norm),
            self._cosine(q_counts, self._a_counts[doc_index], self._a_norm[doc_index], q_norm),
            len(q_set & dq) / max(1, len(q_set)),
            len(q_set & da) / max(1, len(q_set)),
            len(q_set & dq) / max(1, len(union)),
            sum(self._weight(t) for t in q_set & evidence)
            / max(1e-9, sum(self._weight(t) for t in q_set)),
            len(q_set & tags) / max(1, len(q_set)),
            min(len(q_set), len(dq)) / max(1, max(len(q_set), len(dq))),
        ]

    # ---------- 打分 ----------

    def raw_scores(self, question: str, docs: list[dict]) -> list[float]:
        if not docs:
            return []
        return [
            self.b + sum(w * x for w, x in zip(self.w, self.features(question, i)))
            for i in range(len(docs))
        ]

    def probabilities(self, question: str, docs: list[dict]) -> list[float]:
        """每个候选的校准相关概率（用于排序展示）。"""
        return [sigmoid(self.platt_a * s + self.platt_b) for s in self.raw_scores(question, docs)]

    def margin(self, question: str, docs: list[dict]) -> float:
        """第一名与第二名的原始分差；分差越大，答案越独占。"""
        scores = self.raw_scores(question, docs)
        if len(scores) < 2:
            return 1.0
        ordered = sorted(scores, reverse=True)
        return ordered[0] - ordered[1]

    def confidence(self, question: str, docs: list[dict]) -> float:
        """自知力分数：对「领先幅度」做 Platt 校准后的可信概率。"""
        return sigmoid(self.platt_a * self.margin(question, docs) + self.platt_b)

    # ---------- 训练 ----------

    _QUESTION_WORDS = ("请问", "什么", "怎么", "如何", "为什么", "多少", "呢", "吗", "？", "?", "的是", "等于", "公式是")

    def _augmented_queries(self, doc: dict) -> list[str]:
        """合成释义问法，避免模型死背原题原文（这是本项目训练的关键一步）。"""
        question = doc.get("q", "")
        variants: list[str] = []
        stripped = question
        for word in self._QUESTION_WORDS:
            stripped = stripped.replace(word, " ")
        stripped = " ".join(stripped.split())
        if stripped and stripped != question:
            variants.append(stripped)
        # 关键词式问法：只用问题里的高信息量 token（用户常常只打「git commit」这样的关键词）
        q_tokens = tokenize(question)
        q_keywords = " ".join(sorted(set(q_tokens), key=self._weight, reverse=True)[:6])
        if q_keywords and q_keywords != stripped:
            variants.append(q_keywords)
        # 混合问法：问题 + 答案中的高信息量 token
        tokens = tokenize(question + " " + doc.get("a", ""))
        keywords = " ".join(sorted(set(tokens), key=self._weight, reverse=True)[:7])
        if keywords:
            variants.append(keywords)
        return variants

    def _build_pairs(self, docs: list[dict], hard_negatives: int = 3, easy_negatives: int = 1) -> list[tuple[list[float], float]]:
        rng = random.Random(42)
        pairs: list[tuple[list[float], float]] = []
        n = len(docs)
        for i, doc in enumerate(docs):
            queries = [doc["q"], *self._augmented_queries(doc)]
            others = [j for j in range(n) if j != i]
            for question in queries:
                pairs.append((self.features(question, i), 1.0))
                # 难负样本：字面最相似但答案错误的条目，迫使模型学会细粒度区分
                ranked = sorted(
                    others,
                    key=lambda j: self.features(question, j)[0] + self.features(question, j)[4],
                    reverse=True,
                )
                for j in ranked[:hard_negatives]:
                    pairs.append((self.features(question, j), 0.0))
                for j in rng.sample(others, min(easy_negatives, len(others))):
                    pairs.append((self.features(question, j), 0.0))
        return pairs

    def _fit_logistic(self, pairs: list[tuple[list[float], float]], epochs: int, lr: float, l2: float) -> None:
        n = max(1, len(pairs))
        for _ in range(epochs):
            grad_w = [0.0] * N_FEATURES
            grad_b = 0.0
            for x, y in pairs:
                error = sigmoid(self.b + sum(w * v for w, v in zip(self.w, x))) - y
                for k in range(N_FEATURES):
                    grad_w[k] += error * x[k]
                grad_b += error
            for k in range(N_FEATURES):
                self.w[k] -= lr * (grad_w[k] / n + l2 * self.w[k])
            self.b -= lr * grad_b / n

    def _calibrate(self, docs: list[dict], unknown_questions: list[str]) -> None:
        """在「Top-1 领先幅度是否足以判定正确」这件事上做 Platt 校准。

        绝对分数会随知识库规模漂移，分差（margin）则稳定得多，也更符合直觉：
        只有当最佳候选明显优于第二名时，我们才应该自信地作答。
        """
        samples: list[tuple[float, float]] = []
        for i, doc in enumerate(docs):
            for question in [doc["q"], *self._augmented_queries(doc)]:
                scores = self.raw_scores(question, docs)
                top = max(range(len(scores)), key=lambda k: scores[k])
                ordered = sorted(scores, reverse=True)
                margin = ordered[0] - (ordered[1] if len(ordered) > 1 else ordered[0] - 1.0)
                samples.append((margin, 1.0 if top == i else 0.0))
        for question in unknown_questions:
            scores = self.raw_scores(question, docs)
            if scores:
                ordered = sorted(scores, reverse=True)
                margin = ordered[0] - (ordered[1] if len(ordered) > 1 else ordered[0] - 1.0)
                samples.append((margin, 0.0))

        if not samples:
            return
        a, b = 1.0, 0.0
        n = len(samples)
        for _ in range(600):
            ga = gb = 0.0
            for score, label in samples:
                error = sigmoid(a * score + b) - label
                ga += error * score
                gb += error
            a -= 0.02 * ga / n
            b -= 0.02 * gb / n
        self.platt_a, self.platt_b = a, b

    def train(
        self,
        docs: list[dict],
        unknown_questions: list[str] | None = None,
        epochs: int = 320,
        lr: float = 0.18,
        l2: float = 1e-3,
    ) -> None:
        if not docs:
            return
        self._build_idf(docs)
        self.reindex(docs)
        pairs = self._build_pairs(docs)
        self.training_pairs = len(pairs)
        self._fit_logistic(pairs, epochs=epochs, lr=lr, l2=l2)
        self._calibrate(docs, unknown_questions or [])
        self.version += 1
        self.trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # ---------- 持久化 ----------

    def to_dict(self) -> dict:
        return {
            "idf": self.idf,
            "doc_ids": self.doc_ids,
            "w": self.w,
            "b": self.b,
            "platt_a": self.platt_a,
            "platt_b": self.platt_b,
            "version": self.version,
            "trained_at": self.trained_at,
            "training_pairs": self.training_pairs,
            "feature_names": list(FEATURE_NAMES),
        }

    def from_dict(self, data: dict) -> None:
        self.idf = dict(data.get("idf", {}))
        self.doc_ids = list(data.get("doc_ids", []))
        self.w = [float(v) for v in data.get("w", [0.0] * N_FEATURES)]
        if len(self.w) != N_FEATURES:
            self.w = [0.0] * N_FEATURES
        self.b = float(data.get("b", 0.0))
        self.platt_a = float(data.get("platt_a", 1.0))
        self.platt_b = float(data.get("platt_b", 0.0))
        self.version = int(data.get("version", 0))
        self.trained_at = str(data.get("trained_at", ""))
        self.training_pairs = int(data.get("training_pairs", 0))
