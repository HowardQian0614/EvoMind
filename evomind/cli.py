"""命令行入口：python -m evomind <命令>。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .engine import Engine


def _bar(confidence: float, width: int = 20) -> str:
    filled = int(round(confidence * width))
    return "█" * filled + "░" * (width - filled)


def _print_answer(result: dict) -> None:
    print(f"\n问：{result['question']}")
    if result["abstained"]:
        print(f"答：{result['answer']}")
    else:
        tag = " [通用模型候选·待审核]" if result.get("from_llm") else ""
        print(f"答：{result['answer']}{tag}")
        if result.get("source"):
            print(f"来源：{result['source']} / {result.get('id')}")
    print(f"可信度：{_bar(result['confidence'])} {result['confidence']:.1%}")
    if result.get("alternatives"):
        other = "、".join(f"{a['question']}({a['confidence']:.0%})" for a in result["alternatives"])
        print(f"其他候选：{other}")
    print(f"模型版本：v{result.get('version')}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evomind",
        description="EvoMind — 可训练、知道自己不知道什么的轻量 AI 助手",
    )
    parser.add_argument("--root", help="数据与状态目录（默认项目根目录）")
    parser.add_argument("--version", action="version", version=f"EvoMind {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="提问")
    ask.add_argument("question", help="问题文本")
    ask.add_argument("--json", action="store_true", help="输出 JSON")
    ask.add_argument("--no-llm", action="store_true", help="禁用通用大模型兜底")

    learn = sub.add_parser("learn", help="教它一个新知识（会自动重训）")
    learn.add_argument("question")
    learn.add_argument("answer")
    learn.add_argument("--tags", default="", help="逗号分隔的标签")

    correct = sub.add_parser("correct", help="纠正已有知识（会自动重训）")
    correct.add_argument("id")
    correct.add_argument("answer")
    correct.add_argument("--reason", default="")

    sub.add_parser("train", help="用当前知识库重新训练模型")
    sub.add_parser("eval", help="在留出集上评测模型")
    sub.add_parser("stats", help="查看模型状态")

    queue = sub.add_parser("queue", help="查看学习队列")
    queue.add_argument("--status", choices=["pending", "approved", "rejected"])

    approve = sub.add_parser("approve", help="审核通过候选答案并转为自有知识")
    approve.add_argument("queue_id")

    reject = sub.add_parser("reject", help="拒绝候选答案")
    reject.add_argument("queue_id")

    sub.add_parser("chat", help="进入交互式对话")
    serve = sub.add_parser("serve", help="启动本地 Web 聊天界面")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--host", default="127.0.0.1")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    engine = Engine(root=Path(args.root) if args.root else None)

    if args.command == "ask":
        result = engine.answer(args.question, use_llm=not args.no_llm)
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            _print_answer(result)
        return 0

    if args.command == "learn":
        tags = [t.strip() for t in args.tags.split(",") if t.strip()]
        item = engine.learn(args.question, args.answer, tags=tags)
        print(f"已学习：{item['id']} — {item['q']}\n模型版本：v{engine.stats()['version']}")
        return 0

    if args.command == "correct":
        item = engine.correct(args.id, args.answer, args.reason)
        print(f"已纠正：{item['id']}\n新答案：{item['a']}\n模型版本：v{engine.stats()['version']}")
        return 0

    if args.command == "train":
        print(json.dumps(engine.train(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "eval":
        print(json.dumps(engine.evaluate(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "stats":
        print(json.dumps(engine.stats(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "queue":
        rows = engine.list_queue(args.status)
        if not rows:
            print("队列为空。")
        for row in rows:
            candidate = row.get("candidate_answer") or "（无候选答案）"
            print(f"[{row['status']}] {row['id']}  conf={row.get('confidence', 0):.0%}  {row['q']}")
            print(f"    候选：{candidate[:90]}")
        return 0

    if args.command == "approve":
        item = engine.approve(args.queue_id)
        print(f"已转正：{item['id']} — {item['q']}\n模型版本：v{engine.stats()['version']}")
        return 0

    if args.command == "reject":
        print("已拒绝" if engine.reject(args.queue_id) else "未找到该条目")
        return 0

    if args.command == "chat":
        print("EvoMind 交互模式。输入 exit 或 quit 退出。\n")
        while True:
            try:
                question = input("你> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n再见。")
                break
            if question.lower() in {"exit", "quit", "q"}:
                print("再见。")
                break
            _print_answer(engine.answer(question))
        return 0

    if args.command == "serve":
        from .server import serve

        serve(engine, host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
