"""程序入口：接收问题，运行持仓盈亏工具调用循环。"""

import json

from llm_client import create_client, get_model_name
from tools.position_calculator import calculate_position_return
from tools.tool_schema import TOOLS

MAX_TOOL_ROUNDS = 5

SYSTEM_PROMPT = """你是一个简单的持仓盈亏计算助手。
用户询问持仓成本、当前市值、盈亏金额或收益率，并提供买入价格、当前价格和股数时，
必须调用 calculate_position_return 工具，不要自己计算。
如果缺少买入价格、当前价格或股数，先向用户询问，不要猜测或自行查询。
拿到工具结果后，用简短中文说明成本、市值、毛盈亏和毛收益率。
必须提醒用户结果未计手续费和税费，也不构成买卖建议。
如果工具返回错误，如实解释错误，不要编造结果。"""


def execute_tool(tool_name: str, raw_arguments: str) -> dict:
    """解析模型参数并调用对应的 Python 函数。"""
    if tool_name != "calculate_position_return":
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
        return calculate_position_return(
            buy_price=arguments.get("buy_price"),
            current_price=arguments.get("current_price"),
            shares=arguments.get("shares"),
        )
    except Exception as exc:
        # 单次工具异常不应直接让整个程序崩溃。
        return {
            "ok": False,
            "error_type": "tool_error",
            "message": (
                "持仓盈亏工具遇到未预期错误："
                f"{type(exc).__name__}"
            ),
        }


def ask_model(client, model_name: str, messages: list[dict], allow_tools: bool = True):
    """发起一次模型请求；收尾请求不再提供工具。"""
    request = {
        "model": model_name,
        "messages": messages,
        "temperature": 0,
    }
    if allow_tools:
        request["tools"] = TOOLS
        request["tool_choice"] = "auto"

    response = client.chat.completions.create(**request)
    return response.choices[0].message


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

        # 没有工具调用，模型可能已经回答，也可能正在向用户追问。
        if not tool_calls:
            return message.content or "模型没有返回文字答案。"

        # 先把完整的 assistant 工具调用消息放进对话历史。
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

        # 执行工具，并按 tool_call_id 把结果回填。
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

    # 到达上限后，只允许模型总结已有内容，不再提供工具。
    messages.append(
        {
            "role": "user",
            "content": (
                f"工具调用轮数已达到上限 {MAX_TOOL_ROUNDS}。"
                "请只根据已有信息回答；如果必要数据缺失，请明确说明。"
                "不要再请求工具，也不要编造盈亏结果。"
            ),
        }
    )
    final_message = ask_model(client, model_name, messages, allow_tools=False)
    return final_message.content or "已达到工具调用上限，但模型没有返回总结。"


def main() -> int:
    print("持仓盈亏工具调用演示")
    print("示例：我以 100 元买了 200 股，现在价格是 108 元，盈亏多少？")
    question = input("\n请输入持仓盈亏问题：").strip()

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
