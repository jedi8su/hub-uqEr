"""程序入口：连接模型、接收问题、运行工具调用循环。"""

import json

from llm_client import create_client, get_model_name
from tools.calculator import calculate
from tools.tool_schema import TOOLS

MAX_TOOL_ROUNDS = 5

SYSTEM_PROMPT = """你是一个简单的四则运算助手。
只要用户明确提出加、减、乘、除计算，就必须调用 calculate 工具，不要自己心算。
如果题目缺少运算数字，先向用户提问，不要猜测。
拿到工具结果后，用简短中文说明运算式和结果。
如果工具返回错误，如实解释错误，不要改编结果。"""


def execute_tool(tool_name: str, raw_arguments: str) -> dict:
    """检查工具名和参数，再调用本地 Python 函数。"""
    if tool_name != "calculate":
        return {
            "ok": False,
            "error_type": "unknown_tool",
            "message": f"没有名为 {tool_name} 的工具。",
        }

    try:
        arguments = json.loads(raw_arguments)
    except json.JSONDecodeError:
        return {
            "ok": False,
            "error_type": "invalid_json",
            "message": "模型传来的工具参数不是合法 JSON。",
        }

    if not isinstance(arguments, dict):
        return {
            "ok": False,
            "error_type": "invalid_arguments",
            "message": "工具参数必须是 JSON 对象。",
        }

    try:
        return calculate(
            operation=arguments.get("operation"),
            a=arguments.get("a"),
            b=arguments.get("b"),
        )
    except Exception as exc:
        # 最后的保护：单次工具异常不应直接让整个程序崩溃。
        return {
            "ok": False,
            "error_type": "tool_error",
            "message": f"计算工具遇到未预期错误：{type(exc).__name__}",
        }


def ask_model(client, model_name: str, messages: list[dict], allow_tools: bool = True):
    """发起一次模型请求。收尾请求不传工具。"""
    request = {
        "model": model_name,
        "messages": messages,
        "temperature": 0,
    }
    if allow_tools:
        request["tools"] = TOOLS
        request["tool_choice"] = "auto"
    return client.chat.completions.create(**request).choices[0].message


def run_agent(question: str) -> str:
    """运行一个初学者版本的 ReAct 循环。"""
    client = create_client()
    model_name = get_model_name()

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    for round_number in range(1, MAX_TOOL_ROUNDS + 1):
        message = ask_model(client, model_name, messages, allow_tools=True)
        tool_calls = message.tool_calls

        # 模型没有提出工具调用，表示它可以直接回答或需要先向用户澄清。
        if not tool_calls:
            return message.content or "模型没有返回文字答案。"

        # 先把完整的 assistant 工具调用消息加入历史。
        # 一条 assistant 消息有时会同时包含多个 tool_calls。
        assistant_message = {
            "role": "assistant",
            "content": message.content or "",
            "tool_calls": [],
        }

        for tool_call in tool_calls:
            assistant_message["tool_calls"].append(
                {
                    "id": tool_call.id,
                    "type": "function",
                    "function": {
                        "name": tool_call.function.name,
                        "arguments": tool_call.function.arguments,
                    },
                }
            )

        messages.append(assistant_message)

        # 逐一执行工具，并用对应的 tool_call_id 把结果回填。
        for tool_call in tool_calls:
            print(
                f"\n[工具调用] 第 {round_number} 轮："
                f"{tool_call.function.name}({tool_call.function.arguments})"
            )

            result = execute_tool(
                tool_call.function.name,
                tool_call.function.arguments or "{}",
            )
            print("[工具结果] " + json.dumps(result, ensure_ascii=False))

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

    # 到达工具调用轮数上限后，让模型只总结已有结果，不再调用工具。
    messages.append(
        {
            "role": "user",
            "content": (
                f"工具调用轮数已达到上限 {MAX_TOOL_ROUNDS}。"
                "请只根据已经获得的工具结果回答；如果信息不足，请明确说明。"
                "不要再请求调用工具，也不要编造计算结果。"
            ),
        }
    )
    final_message = ask_model(client, model_name, messages, allow_tools=False)
    return final_message.content or "已达到工具调用上限，但模型没有返回总结。"


def main() -> int:
    print("四则运算工具调用演示")
    print("例如：18.6 乘以 4.2 等于多少？")
    question = input("\n请输入一道计算题：").strip()

    if not question:
        print("没有输入问题，程序结束。")
        return 1

    try:
        answer = run_agent(question)
    except Exception as exc:
        print(f"\n程序运行失败：{type(exc).__name__}: {exc}")
        print("请先查看 docs/05_安装运行与排错.md。")
        return 1

    print("\n[最终回答]")
    print(answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
