"""最小可运行示例：训练 → 提问 → 教学 → 再提问。

运行：python examples/quickstart.py
"""

from pathlib import Path

from evomind import Engine

ROOT = Path(__file__).resolve().parent.parent
engine = Engine(root=ROOT)

print("模型版本:", engine.stats()["version"])
print("知识条目:", engine.stats()["kb_size"])

for question in [
    "勾股定理是什么？",
    "直角三角形的两条直角边平方和",
    "请问今天的汇率是多少？",
]:
    result = engine.answer(question, use_llm=False)
    print(f"\n问：{question}")
    print(f"答：{result['answer']}")
    print(f"可信度：{result['confidence']:.1%}  拒答：{result['abstained']}")

question = "EvoMind 的独有能力叫什么？"
engine.learn(question, "自知力引擎：知道自己不知道什么，并把不确定变成训练数据。", tags=["EvoMind"])
print("\n教学后：", engine.answer("EvoMind 自知力引擎是什么？", use_llm=False)["answer"])
print("模型版本:", engine.stats()["version"])
