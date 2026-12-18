"""本地四则运算工具。

这个文件只负责计算和输入检查，不负责连接大模型。
"""

import math


def _error(message: str, error_type: str = "invalid_input") -> dict:
    """用固定结构返回错误，方便主程序和大模型理解。"""
    return {
        "ok": False,
        "error_type": error_type,
        "message": message,
    }


def calculate(operation: str, a: float, b: float) -> dict:
    """执行一次四则运算。

    operation 支持 add、subtract、multiply、divide。
    a 和 b 必须是有限数字，divide 时 b 不能为 0。
    """
    operations = {
        "add": "+",
        "subtract": "-",
        "multiply": "×",
        "divide": "÷",
    }

    if operation not in operations:
        return _error(
            "不支持这个运算。请使用 add、subtract、multiply 或 divide。"
        )

    # bool 在 Python 中属于 int 的子类，这里显式拒绝 True / False。
    if isinstance(a, bool) or not isinstance(a, (int, float)):
        return _error("第一个数字 a 必须是数字。")
    if isinstance(b, bool) or not isinstance(b, (int, float)):
        return _error("第二个数字 b 必须是数字。")

    if not math.isfinite(a) or not math.isfinite(b):
        return _error("输入数字必须是有限值，不能是无穷大或非数字。")

    if operation == "divide" and b == 0:
        return _error("除数不能为 0。", error_type="division_by_zero")

    if operation == "add":
        result = a + b
    elif operation == "subtract":
        result = a - b
    elif operation == "multiply":
        result = a * b
    else:
        result = a / b

    if not math.isfinite(result):
        return _error("计算结果超出可表示范围。", error_type="result_out_of_range")

    # 以普通课堂计算精度展示，避免 0.1 + 0.2 显示成长串浮点尾数。
    result = round(result, 10)
    symbol = operations[operation]

    return {
        "ok": True,
        "operation": operation,
        "expression": f"{a} {symbol} {b}",
        "result": result,
    }
