"""EvoMind 回归测试：python -m unittest discover -s tests -v"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from evomind import Engine
from evomind.tokenizer import tokenize

ROOT = Path(__file__).resolve().parent.parent


class EvoMindTest(unittest.TestCase):
    def make_engine(self) -> tuple[Engine, Path]:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        shutil.copytree(ROOT / "data", root / "data")
        return Engine(root=root), root

    def test_tokenizer_mixed_language(self):
        tokens = tokenize("EvoMind 的 Humility Engine 能解决基础问题吗？")
        self.assertIn("evomind", tokens)
        self.assertIn("humility", tokens)
        self.assertIn("基础", tokens)  # 中文 bigram
        self.assertIn("问", tokens)  # 中文单字

    def test_model_is_actually_trained(self):
        engine, _ = self.make_engine()
        self.assertGreaterEqual(engine.ranker.version, 1)
        self.assertGreater(engine.ranker.training_pairs, 100)
        self.assertTrue(any(abs(w) > 1e-6 for w in engine.ranker.w))

    def test_eval_accuracy_and_abstention(self):
        engine, _ = self.make_engine()
        metrics = engine.evaluate()
        self.assertGreaterEqual(metrics["top1_accuracy"], 0.9)
        self.assertGreaterEqual(metrics["abstain_recall"], 0.9)
        self.assertLess(metrics["ece"], 0.3)

    def test_confidence_separates_known_from_unknown(self):
        engine, _ = self.make_engine()
        known = engine.answer("勾股定理是什么？", use_llm=False)["confidence"]
        unknown = engine.answer("今天上海的天气怎么样？", use_llm=False)["confidence"]
        self.assertGreater(known, unknown + 0.2)

    def test_learning_loop_makes_new_knowledge_answerable(self):
        engine, _ = self.make_engine()
        question = "EvoMind 的独有能力叫什么？"
        self.assertTrue(engine.answer(question, use_llm=False)["abstained"])
        old_version = engine.stats()["version"]
        engine.learn(question, "自知力引擎。", tags=["EvoMind"])
        result = engine.answer("EvoMind 自知力引擎是什么？", use_llm=False)
        self.assertFalse(result["abstained"])
        self.assertEqual(result["id"], engine.kb.find_by_question(question)["id"])
        self.assertGreater(engine.stats()["version"], old_version)

    def test_correction_updates_answer(self):
        engine, _ = self.make_engine()
        item = engine.learn("测试知识点是什么？", "旧答案。", tags=["测试"])
        engine.correct(item["id"], "新答案。", reason="测试纠正")
        result = engine.answer("测试知识点是什么？", use_llm=False)
        self.assertFalse(result["abstained"])
        self.assertIn("新答案", result["answer"])

    def test_state_persists_across_restarts(self):
        engine, root = self.make_engine()
        engine.learn("持久化测试问题是什么？", "持久化答案。", tags=["测试"])
        restarted = Engine(root=root)
        result = restarted.answer("持久化测试问题是什么？", use_llm=False)
        self.assertFalse(result["abstained"])
        self.assertIn("持久化答案", result["answer"])

    def test_queue_and_llm_distillation_approval(self):
        engine, _ = self.make_engine()
        question = "请问今天的汇率是多少？"
        with mock.patch("evomind.engine.ask_llm", return_value="通用模型给出的候选答案。"):
            with mock.patch("evomind.engine.llm_available", return_value=True):
                result = engine.answer(question, use_llm=True)
        self.assertTrue(result["needs_review"])
        self.assertTrue(result["from_llm"])
        self.assertIsNotNone(result["queue_id"])
        pending = [q for q in engine.list_queue("pending") if q["q"] == question]
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["candidate_answer"], "通用模型给出的候选答案。")
        item = engine.approve(pending[0]["id"])
        self.assertIn("候选答案", item["a"])
        self.assertEqual(engine.kb.find_by_question(question)["id"], item["id"])


if __name__ == "__main__":
    unittest.main()
