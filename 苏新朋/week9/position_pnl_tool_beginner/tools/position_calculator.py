"""持仓盈亏计算工具。

只根据调用者提供的数字计算毛盈亏，不查询行情，也不提供买卖建议。
"""

import math


def _error(message: str, error_type: str = "invalid_input") -> dict:
    """以固定结构返回错误，方便主程序和大模型处理。"""
    return {
        "ok": False,
        "error_type": error_type,
        "message": message,
    }


def calculate_position_return(
    buy_price: float,
    current_price: float,
    shares: int,
) -> dict:
    """计算持仓成本、当前市值、毛盈亏和毛收益率。

    参数：
        buy_price: 买入时的每股价格，必须大于 0。
        current_price: 用户提供的当前每股价格，必须大于 0。
        shares: 持有股数，必须是正整数。

    结果暂不计手续费和税费。
    """
    if (
        isinstance(buy_price, bool)
        or not isinstance(buy_price, (int, float))
        or not math.isfinite(buy_price)
        or buy_price <= 0
    ):
        return _error("买入价格必须是大于 0 的有限数字。")

    if (
        isinstance(current_price, bool)
        or not isinstance(current_price, (int, float))
        or not math.isfinite(current_price)
        or current_price <= 0
    ):
        return _error("当前价格必须是大于 0 的有限数字。")

    if isinstance(shares, bool) or not isinstance(shares, int) or shares <= 0:
        return _error("持有股数必须是大于 0 的整数。")

    cost = buy_price * shares
    current_value = current_price * shares
    profit_loss = current_value - cost
    return_percent = profit_loss / cost * 100

    if not all(
        math.isfinite(value)
        for value in (cost, current_value, profit_loss, return_percent)
    ):
        return _error(
            "计算结果超出可表示范围。",
            error_type="result_out_of_range",
        )

    return {
        "ok": True,
        "buy_price": round(buy_price, 4),
        "current_price": round(current_price, 4),
        "shares": shares,
        "cost": round(cost, 2),
        "current_value": round(current_value, 2),
        "profit_loss": round(profit_loss, 2),
        "return_percent": round(return_percent, 2),
        "note": "这是毛盈亏，未计手续费和税费；不构成买卖建议。",
    }
