# EvoMind

**一个可训练、知道自己不知道什么的轻量 AI 助手。**

> 零依赖 · 纯 Python · 真训练 · 可增长 · 自带「自知力引擎」

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Dependencies](https://img.shields.io/badge/dependencies-zero-brightgreen)
![Tests](https://img.shields.io/badge/tests-8%20passed-success)

---

## 这是什么

EvoMind 不是又一个调用大模型 API 的壳。它是一个**从零实现、真的会用数据训练**的问答模型：

- 用梯度下降学习 8 维匹配特征的最优权重（与工业界 learning-to-rank 同源）；
- 用难负样本 + 释义增强训练，避免死背题目原文；
- 用 Platt Scaling 在「Top-1 领先幅度」上校准出一个**可以说得出口的可信度**；
- 内置**自知力引擎**：低于阈值就承认不知道，并把问题变成下一次训练的数据。

默认完全离线，不需要 GPU、不需要 API Key、`pip install` 都不用。也可以接一个 OpenAI 兼容的通用大模型作为兜底，把它的答案**审核后蒸馏成自己的知识**。

## 快速开始

```bash
git clone https://github.com/HowardQian0614/EvoMind.git
cd EvoMind
python -m evomind ask "勾股定理是什么？"
python -m evomind serve          # 打开 http://127.0.0.1:8000
```

首次运行会自动用 `data/seed.jsonl` 训练出一个 checkpoint，写到 `state/model.json`。

```text
问：勾股定理是什么？
答：直角三角形中，两条直角边的平方和等于斜边的平方：a² + b² = c²。它只适用于直角三角形。
来源：seed / q0001
可信度：████████████████████ 99.6%
模型版本：v1
```

## 让它持续进化

```bash
# 教它一个新知识（自动重新训练）
python -m evomind learn "EvoMind 的独有能力叫什么？" "自知力引擎。" --tags EvoMind

# 换个说法问，它也能认出来
python -m evomind ask "EvoMind 自知力引擎是什么？"

# 发现答案不对？纠正后自动重训
python -m evomind correct q2622cff9 "自知力引擎：校准置信度 + 主动拒答 + 学习闭环。"

# 查看它「不知道什么」以及模型状态
python -m evomind queue
python -m evomind stats
python -m evomind eval
```

所有命令支持 `--json`，方便接入你自己的系统。

## 独有能力：自知力引擎（Humility Engine）

普通聊天机器人「什么都敢答」。EvoMind 把「不确定性」当成一等公民：

1. **校准的可信度** — 不是模型自说自话的分数，而是对「第一名领先第二名多少」做 Platt 校准后的概率。
2. **主动拒答** — 低于阈值（默认 55%）就明确说不知道，不编造、不 hallucinate。
3. **学习队列** — 每次拒答都会记录问题；你可以在 Web 面板里「我来教」直接转正。
4. **蒸馏闭环** — 配置 `EVOMIND_API_KEY` 后，低置信问题会先问通用大模型；它的答案只是**待审核候选**，人工采纳后才进入知识库并重新训练。用得越久，对外部模型的依赖越少。

这套机制刻意模仿了市场通用做法（通用大模型兜底），但目标是把外部能力**逐步沉淀成自己的、可审计的模型**。

详细说明见 [docs/HUMILITY_ENGINE.md](docs/HUMILITY_ENGINE.md)。

## 它是怎么训练的

| 步骤 | 做法 |
| --- | --- |
| 分词 | 英文按词、中文按「单字 + 相邻二字」，零依赖 |
| 特征 | TF-IDF 余弦、词覆盖率、Jaccard、IDF 加权覆盖、标签覆盖、长度相似度（共 8 维） |
| 正样本 | 原问题 + 去除疑问词的问法 + 问题关键词 + 答案关键词 |
| 负样本 | 同批知识里字面最相似的条目（难负样本）+ 随机条目 |
| 优化 | 逻辑回归，批量梯度下降 + L2 正则 |
| 校准 | 在 Top-1 领先幅度上做 Platt Scaling |
| 评测 | 留出集 Top-1 准确率、拒答召回、ECE |
| 版本 | 每次训练生成新版本 checkpoint，状态全部落在 `state/` |

架构见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

### 诚实说明

内置评测集只有 29 题（26 道基础题的改写 + 3 道超纲题），当前结果为：

| 指标 | 数值 |
| --- | --- |
| Top-1 准确率 | 100% |
| 拒答召回 | 100% |
| ECE（校准误差） | 0.126 |

这是**项目自带的小规模留出集**，不是公开 benchmark。换个领域、换个问法完全可能更差——这正是 `python -m evomind eval` 存在的意义：你加数据、你重测、你决定它能不能用。

## 项目结构

```text
EvoMind/
├── evomind/
│   ├── tokenizer.py     混合语言分词
│   ├── dataset.py       JSONL 知识库
│   ├── model.py         可训练排序器 + Platt 校准
│   ├── engine.py        自知力引擎 / 学习闭环
│   ├── backends.py      可选通用大模型后端
│   ├── cli.py           命令行
│   └── server.py        零依赖 HTTP 服务
├── data/                seed / unknown / eval 数据集
├── state/               运行生成：checkpoint、队列、反馈
├── web/index.html       单页聊天 UI
├── tests/               8 个回归测试
├── docs/                架构与自知力引擎说明
└── examples/quickstart.py
```

## 数据格式

```jsonl
{"id":"q0001","q":"勾股定理是什么？","a":"a² + b² = c²。","tags":["数学","几何"],"source":"seed"}
```

直接编辑 `data/seed.jsonl` 或 `state/knowledge.jsonl`，然后 `python -m evomind train` 即可。

## Roadmap

- [ ] 真正的语义向量（可选 sentence-transformers 后端）
- [ ] 多轮对话与上下文记忆
- [ ] checkpoint 版本回滚与 A/B 对比
- [ ] 从浏览器书签/笔记批量导入知识
- [ ] 中文数学题的公式理解专用能力

## 贡献

欢迎加数据、加测试、加能力。见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## License

[MIT](LICENSE) — 随便用，但请诚实标注它的能力边界。
