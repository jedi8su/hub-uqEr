"""
工具层：schema 与实现放在同一个文件，避免「模型看到的描述」和「真正执行的函数」漂移。

三个工具覆盖三种动作：
  web_search   → 不知道去哪找，先搜
  fetch_url    → 已有链接，去读原文
  calculator   → 拿到数字后做精确计算，不让模型心算

description 不是写给人看的，是写给模型看的。模型完全靠它决定调哪个工具，
所以每条都写清三件事：什么时候用、什么时候**别**用（点名另一个工具）、返回什么。
"""

import ast
import math
import operator

from . import web

# ---------------------------------------------------------------- 计算器

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {
    "abs": abs, "round": round, "sqrt": math.sqrt, "log": math.log,
    "log10": math.log10, "exp": math.exp, "sin": math.sin, "cos": math.cos,
    "tan": math.tan, "floor": math.floor, "ceil": math.ceil,
}
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval_node(node):
    """
    白名单求值：只允许数字、四则运算、幂与少量数学函数。
    为什么不直接 eval：表达式来自模型，等于把任意代码执行权交出去。
    """
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        # 幂运算单独设限：9**9**9 这种表达式会让进程卡死
        if isinstance(node.op, ast.Pow) and (abs(right) > 1000 or abs(left) > 1e6):
            raise ValueError("幂运算超出安全范围")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _FUNCS.get(node.func.id)
        if fn is None or len(node.args) != 1 or node.keywords:
            raise ValueError(f"不支持的函数调用：{getattr(node.func, 'id', '?')}")
        return fn(_eval_node(node.args[0]))
    raise ValueError("表达式包含不允许的语法")


def calculate(expression: str) -> dict:
    expr = (expression or "").strip()
    if not expr:
        return {"ok": False, "error": "expression 为空"}
    if len(expr) > 200:
        return {"ok": False, "error": "表达式过长（上限 200 字符）"}
    try:
        value = _eval_node(ast.parse(expr, mode="eval"))
    except Exception as e:
        return {"ok": False, "expression": expr, "error": f"计算失败：{e}"}

    # 浮点结果去掉二进制尾差（0.30000000000000004 → 0.3）
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    elif isinstance(value, float):
        value = round(value, 10)
    return {"ok": True, "expression": expr, "value": value}


# ---------------------------------------------------------------- Schema

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "联网搜索公开网页，返回标题、链接与摘要。"
                "凡涉及近期新闻、政策、价格、版本号、人物职位、统计数据等**可能变化**的事实，"
                "必须先调用它，不能靠记忆回答。"
                "\n不要用于："
                "① 用户已经给了具体链接、需要读全文 → 用 fetch_url；"
                "② 纯算术 → 用 calculator；"
                "③ 用户问的是你自身能力或寒暄。"
                "\n返回为空或失败时，换关键词再搜一次，仍失败就如实说查不到。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "搜索词。用关键词而不是整句问话；中文查询效果最好，必要时可加英文关键词。",
                    },
                    "count": {
                        "type": "integer",
                        "description": "返回条数，默认 5，最多 8。够用即可，条数越多上下文越杂。",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": (
                "打开一个具体网页，返回正文纯文本（已去掉脚本、样式与大部分导航）。"
                "用于：搜索结果摘要不够、需要核对原文数字或上下文时。"
                "\n不要用于："
                "① 只知道关键词、还没有链接 → 先用 web_search；"
                "② PDF 链接（本工具不解析 PDF）；"
                "③ 需要登录或依赖 JavaScript 渲染的页面（可能抓不到正文）。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "完整的 http/https 链接，通常来自 web_search 的返回值。",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "正文最大字符数，默认 4000。只截取前 N 个字符。",
                    },
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": (
                "做精确的四则运算、百分比、幂与开方。"
                "凡是需要根据搜索结果里的数字做计算（同比、占比、差额、平均值），"
                "都应该用它算，不要心算，避免算错。"
                "\n返回 {表达式, 结果}。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "只含数字与运算符的表达式，例如 (120-100)/100*100 或 sqrt(2)。",
                    },
                },
                "required": ["expression"],
            },
        },
    },
]


# ---------------------------------------------------------------- 执行

def _format_search(result: dict) -> str:
    if not result.get("ok"):
        return f"搜索失败：{result.get('error', '未知原因')}"

    lines = [f"搜索词：{result['query']}（来源：{result['engine']}，共 {len(result['results'])} 条）"]
    for i, item in enumerate(result["results"], 1):
        lines.append(f"[{i}] {item['title']}")
        lines.append(f"    URL: {item['url']}")
        if item.get("snippet"):
            lines.append(f"    摘要: {item['snippet']}")
    lines.append("提示：摘要可能被截断；需要核对原文时，对具体链接调用 fetch_url。")
    return "\n".join(lines)


def _format_fetch(result: dict) -> str:
    if not result.get("ok"):
        return f"抓取失败：{result.get('error', '未知原因')}"

    head = [f"URL: {result['url']}"]
    if result.get("title"):
        head.append(f"标题: {result['title']}")
    return "\n".join(head) + "\n\n正文：\n" + (result.get("text") or "（没有提取到正文）")


def _format_calc(result: dict) -> str:
    if not result.get("ok"):
        return f"计算失败：{result.get('error', '未知原因')}"
    return f"{result['expression']} = {result['value']}"


def dispatch(name: str, args: dict) -> dict:
    """
    执行一个工具，**永远不抛异常**。

    原因：一次搜索超时或参数写错，不应该打断整条 Agent 循环。
    把失败变成结构化结果回填给模型，它才有机会换参数、换工具、或者如实说查不到。
    """
    args = args or {}

    try:
        if name == "web_search":
            raw = web.web_search(args.get("query", ""), args.get("count", 5))
            content = _format_search(raw)
        elif name == "fetch_url":
            raw = web.fetch_url(args.get("url", ""), args.get("max_chars", web.DEFAULT_FETCH_CHARS))
            content = _format_fetch(raw)
        elif name == "calculator":
            raw = calculate(args.get("expression", ""))
            content = _format_calc(raw)
        else:
            return {
                "ok": False,
                "content": f"没有名为 {name} 的工具",
                "error_type": "unknown_tool",
                "latency_ms": 0,
                "data": None,
            }
    except TypeError as e:
        # 多为模型把参数名写错（如 query 写成 q）
        return {
            "ok": False,
            "content": f"参数不匹配：{e}",
            "error_type": "bad_args",
            "latency_ms": 0,
            "data": None,
        }
    except Exception as e:  # 兜底：工具再野也不能把循环带崩
        return {
            "ok": False,
            "content": f"工具执行异常：{type(e).__name__}: {e}",
            "error_type": "exec_error",
            "latency_ms": 0,
            "data": None,
        }

    return {
        "ok": bool(raw.get("ok")),
        "content": content,
        "error_type": None if raw.get("ok") else "tool_failed",
        "latency_ms": int(raw.get("latency_ms") or 0),
        "data": raw,
    }
