# 大模型工具调用入门：持仓盈亏计算器

这是一个独立的小项目。用户用自然语言描述买入价格、当前价格和持有股数，大模型提取参数并调用本地 Python 工具计算毛盈亏和收益率。

本工具只做算术，不查询行情、不预测涨跌、不提供买卖建议。结果不计手续费和税费。

## 文件结构

    position_pnl_tool_beginner/
    ├── README.md
    ├── requirements.txt
    ├── main.py
    ├── llm_client.py
    ├── tools/
    │   ├── __init__.py
    │   ├── position_calculator.py
    │   └── tool_schema.py
    └── docs/
        ├── 01_项目流程.md
        ├── 02_编写持仓盈亏工具.md
        ├── 03_编写工具说明.md
        ├── 04_模型调用循环.md
        └── 05_安装运行与排错.md

每个文件负责一件事，建议按 docs 中的编号顺序学习。

## 计算例子

问题：

    我以 100 元买了 200 股，现在价格是 108 元，盈亏多少？

计算结果：

- 买入成本：100 × 200 = 20000 元
- 当前市值：108 × 200 = 21600 元
- 毛盈亏：21600 - 20000 = 1600 元
- 毛收益率：1600 ÷ 20000 × 100% = 8%

## 快速开始

在 PowerShell 中：

    cd .\position_pnl_tool_beginner
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt

配置兼容 OpenAI Chat Completions 的模型服务：

    $env:LLM_API_KEY = "你的 API Key"
    $env:LLM_BASE_URL = "https://api.deepseek.com"
    $env:LLM_MODEL = "deepseek-v4-flash"

运行程序：

    python main.py

输入上面的自然语言问题。程序会显示模型发出的工具调用、Python 工具返回的 JSON 结果和最终回答。

## 使用边界

- 买入价格、当前价格必须大于 0。
- 持有股数必须是正整数。
- 缺少任一输入时，大模型应先询问用户，不能猜股价或股数。
- 结果是毛盈亏，不计手续费和税费。
- 这不是行情查询工具，也不构成投资建议。
- API Key 只通过环境变量配置，不要写入代码或提交到版本库。

详细教学步骤见 docs/01_项目流程.md 至 docs/05_安装运行与排错.md。
