"""交给大模型看的工具说明（JSON Schema 格式）。"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "执行一次准确的四则运算。用户提出加、减、乘、除问题，"
                "并且题目中的两个数字都明确时必须调用此工具，不要自己心算。"
                "operation 只能是 add、subtract、multiply、divide。"
                "除法的第二个数字 b 不能为 0。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": ["add", "subtract", "multiply", "divide"],
                        "description": (
                            "运算类型：加法 add，减法 subtract，"
                            "乘法 multiply，除法 divide。"
                        ),
                    },
                    "a": {
                        "type": "number",
                        "description": "运算中的第一个数字。",
                    },
                    "b": {
                        "type": "number",
                        "description": "运算中的第二个数字。",
                    },
                },
                "required": ["operation", "a", "b"],
                "additionalProperties": False,
            },
        },
    }
]
