"""
OpenAI 兼容的 LLM 客户端。

为什么单独一层：
  1. Agent 循环只关心「发消息、拿工具调用」，不该关心是哪家服务商；
  2. base_url / api_key / model 全部走环境变量，换网关不用改代码；
  3. 把「返回体异常」在这里转成带原因的错误，避免上层看到一个
     `'NoneType' object is not subscriptable` 这种无法定位的异常。
"""

import json
import os
from functools import lru_cache

from openai import OpenAI


class LLMConfigError(RuntimeError):
    """配置缺失：启动阶段就报错，比调用时收到 401 更容易排查。"""


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    # 同时接受 DEEPSEEK_API_KEY：很多同学本地已经配过这一个，不必再配一份
    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise LLMConfigError(
            "未配置 API Key。请先设置环境变量 LLM_API_KEY（或 DEEPSEEK_API_KEY）。\n"
            'PowerShell 示例：$env:LLM_API_KEY = "sk-xxxx"'
        )

    base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")

    # 有些网关需要额外请求头，用 JSON 注入而不是硬编码，避免把私有配置带进代码
    extra_headers = {}
    raw = os.getenv("LLM_EXTRA_HEADERS", "").strip()
    if raw:
        try:
            extra_headers = json.loads(raw)
        except json.JSONDecodeError as e:
            raise LLMConfigError(f"LLM_EXTRA_HEADERS 不是合法 JSON：{e}") from e

    return OpenAI(api_key=api_key, base_url=base_url, default_headers=extra_headers or None)


def get_model() -> str:
    return os.getenv("LLM_MODEL", "deepseek-v4-flash")


def _extra_body() -> dict:
    # 推理模型会先输出大段思考 token，演示场景关掉更省时省钱
    if not _env_flag("LLM_DISABLE_THINKING"):
        return {}
    return {"chat_template_kwargs": {"enable_thinking": False}}


def chat(messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.0):
    """
    单次对话，返回 (message, usage)。

    temperature 默认 0：教学演示要的是「同一问题、同一条轨迹」，
    有随机性时结果每次不同，学生会误以为是程序 bug。
    """
    kwargs = {
        "model": get_model(),
        "messages": messages,
        "temperature": temperature,
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"

    extra = _extra_body()
    if extra:
        kwargs["extra_body"] = extra

    resp = get_client().chat.completions.create(**kwargs)

    # 网关偶发返回 200 但 choices 为空（限流/审核/上游抖动）。
    # 不在这一层拦住，上层拿到 None 再取下标，报错信息会完全看不出原因。
    if not getattr(resp, "choices", None):
        raise RuntimeError(f"模型返回异常：{getattr(resp, 'error', None) or 'choices 为空'}")

    usage = {
        "prompt": getattr(resp.usage, "prompt_tokens", 0) or 0,
        "completion": getattr(resp.usage, "completion_tokens", 0) or 0,
    }
    return resp.choices[0].message, usage
