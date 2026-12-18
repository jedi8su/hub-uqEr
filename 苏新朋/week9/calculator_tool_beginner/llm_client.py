"""大模型客户端配置。

这个文件只负责建立模型客户端和读取模型名称。
计算逻辑和工具调用循环分别放在其他文件中。
"""

import os

from openai import OpenAI


def create_client() -> OpenAI:
    """从环境变量读取连接信息，并创建 OpenAI 兼容客户端。"""
    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError(
            "没有配置 API Key。请设置 LLM_API_KEY 环境变量后重新运行。"
        )

    base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
    return OpenAI(api_key=api_key, base_url=base_url)


def get_model_name() -> str:
    """读取模型名；未设置时使用示例默认值。"""
    return os.getenv("LLM_MODEL", "deepseek-v4-flash")
