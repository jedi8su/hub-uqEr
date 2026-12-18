# 大模型工具调用入门：四则运算计算器

这是一个尽量小、文件分工清楚的 Python 项目。它演示大模型如何理解一道算术题、选择工具、传入参数，再把 Python 函数计算出的结果解释给用户。

## 项目目标

- 大模型负责读懂问题，例如“18.6 乘 4.2 是多少”。
- Python 计算器负责执行乘法，不让大模型自己心算。
- 工具说明文件告诉模型：何时调用、参数叫什么、参数是什么类型。
- 主程序负责把模型的调用交给计算器，并把结果放回对话。

## 文件结构

    calculator_tool_beginner/
    ├── README.md
    ├── requirements.txt
    ├── main.py
    ├── llm_client.py
    ├── tools/
    │   ├── __init__.py
    │   ├── calculator.py
    │   └── tool_schema.py
    └── docs/
        ├── 01_项目流程.md
        ├── 02_编写计算工具.md
        ├── 03_编写工具说明.md
        ├── 04_连接大模型并调用工具.md
        └── 05_安装运行与排错.md

每个 Python 文件只负责一件事。请按 docs 中的编号顺序学习。

## 快速开始

以下命令在 PowerShell 执行：

    cd .\calculator_tool_beginner
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt

配置模型服务。以下是 DeepSeek 兼容接口示例：

    $env:LLM_API_KEY = "你的 API Key"
    $env:LLM_BASE_URL = "https://api.deepseek.com"
    $env:LLM_MODEL = "deepseek-v4-flash"

然后运行：

    python main.py

输入：

    18.6 乘以 4.2 等于多少？

模型应调用 calculate 工具，计算结果为 78.12。

## 安全与限制

- 本地计算器只支持加、减、乘、除。
- 除法不能除以零；非法运算会返回清楚的错误信息。
- 代码不使用 eval 执行模型生成的字符串。
- 大模型服务需要支持 OpenAI 兼容 Chat Completions 和工具调用。
- API Key 只通过环境变量提供，不要写入代码或提交到版本库。

## 按步骤学习

1. 阅读 docs/01_项目流程.md，先理解一次工具调用的路线。
2. 阅读 docs/02_编写计算工具.md，再看 tools/calculator.py。
3. 阅读 docs/03_编写工具说明.md，再看 tools/tool_schema.py。
4. 阅读 docs/04_连接大模型并调用工具.md，再看 llm_client.py 和 main.py。
5. 阅读 docs/05_安装运行与排错.md，配置并运行项目。

详细步骤、文件职责和常见错误都按文件分开写，避免把工具、模型连接和调用循环混在同一段代码里。
