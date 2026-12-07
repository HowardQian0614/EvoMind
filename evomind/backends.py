"""可选的通用大模型后端。

默认完全离线运行；若设置环境变量，则在本地模型低置信时调用 OpenAI 兼容接口兜底，
并把生成的答案写入「待审核学习队列」——人工确认后才成为自有模型的训练数据。
这就是「模仿通用方法 → 蒸馏为自有能力」的闭环。

环境变量：
    EVOMIND_API_KEY     API 密钥（未设置则完全离线）
    EVOMIND_BASE_URL    默认 https://api.openai.com/v1
    EVOMIND_MODEL       默认 gpt-4o-mini
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

SYSTEM_PROMPT = (
    "你是一个简洁准确的中文问答助手。"
    "用两三句话回答用户的基础问题，不确定就明确说不确定，不要编造。"
)


def llm_available() -> bool:
    return bool(os.getenv("EVOMIND_API_KEY"))


def ask_llm(question: str, timeout: float = 20.0) -> str | None:
    """调用 OpenAI 兼容 /chat/completions；失败返回 None，绝不破坏主流程。"""
    api_key = os.getenv("EVOMIND_API_KEY")
    if not api_key:
        return None
    base = os.getenv("EVOMIND_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.getenv("EVOMIND_MODEL", "gpt-4o-mini")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        "temperature": 0.3,
    }
    request = urllib.request.Request(
        base + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + api_key,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()
    except (urllib.error.URLError, KeyError, ValueError, TimeoutError, OSError):
        return None
