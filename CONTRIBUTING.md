# 贡献指南

## 最轻量的贡献：加数据

`data/seed.jsonl` 每行一条 JSON：

```jsonl
{"id":"q0046","q":"你的问题？","a":"准确、简洁的答案。","tags":["分类"],"source":"seed"}
```

要求：

- 答案必须能在不联网的情况下成立；实时信息放不进来。
- 医疗、法律、投资等高风险问题请直接写进 `data/unknown.jsonl`，让模型学会拒答。
- 提交前跑 `python -m evomind eval`，确认准确率和拒答召回没有退步。

## 改模型

`evomind/model.py` 里新增特征时，记得同步更新 `FEATURE_NAMES` 和 `features()` 的返回顺序，
否则旧 checkpoint 加载后权重会错位。测试里 `test_model_is_actually_trained` 会帮你兜底。

## 提交前

```bash
python -m unittest discover -s tests -v
python -m evomind eval
```

## 风格

- 零依赖是硬约束：只用 Python 标准库。
- 注释和文档用中文，变量名用英文。
- 不要在模型里硬编码具体问题的答案——知识属于数据层。

## Issue

如果你发现模型在某种问法上「盲目自信」或「过度拒答」，请附上问题文本、置信度和期望答案。
这类 case 比任何泛泛的 star 都更有价值。
