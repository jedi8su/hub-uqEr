"""提供给大模型看的持仓盈亏工具说明。"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculate_position_return",
            "description": (
                "根据用户提供的买入价格、当前价格和持有股数，"
                "计算买入成本、当前市值、毛盈亏金额和毛收益率。"
                "当用户询问这三项数据对应的持仓盈亏时调用。"
                "缺少任一输入时先向用户询问，不要猜价格或股数。"
                "结果不含手续费和税费，也不提供买卖建议。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "buy_price": {
                        "type": "number",
                        "description": "买入时每股价格，必须大于 0。",
                    },
                    "current_price": {
                        "type": "number",
                        "description": "用户提供的当前每股价格，必须大于 0。",
                    },
                    "shares": {
                        "type": "integer",
                        "description": "持有股数，必须是正整数。",
                    },
                },
                "required": ["buy_price", "current_price", "shares"],
                "additionalProperties": False,
            },
        },
    }
]
