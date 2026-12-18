"""
week10 联网 Agent 的命令行入口。

用法：
  python run.py "最近一周 AI 领域有什么重要发布？"
  python run.py --check                  # 只自检工具（不耗 LLM 调用）
  python run.py "..." --max-steps 10
  python run.py "..." --json             # 输出完整轨迹 JSON，便于二次处理
"""

import argparse
import json
import sys

from agent import llm, tools
from agent.loop import run_agent, save_trajectory


def _preview(text: str, limit: int = 400) -> str:
    """观察结果预览：太长会淹没终端，但截断要显式标注。"""
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + f"\n...（已截断，完整内容 {len(text)} 字符）"


def _make_printer(quiet: bool):
    def emit(event: dict) -> None:
        kind = event.get("type")

        if kind == "start":
            if not quiet:
                print(f"问题：{event['question']}")
                print(f"可用工具：{', '.join(event['tools'])}\n")

        elif kind == "tool_start":
            if not quiet:
                args = json.dumps(event["args"], ensure_ascii=False)
                print(f"[第 {event['step']} 步] 调用 {event['tool']}  参数：{args}")

        elif kind == "step":
            step = event["step"]
            if not quiet:
                status = "成功" if step["ok"] else f"失败({step['error_type']})"
                print(f"          {status}，{step['latency_ms']} ms")
                body = _preview(step["observation"])
                for line in body.splitlines():
                    print(f"          | {line}")
                print()

        elif kind == "final":
            if not quiet:
                print("=" * 70)
            print(event["trajectory"]["final_answer"])

    return emit


def run_check() -> int:
    """工具层自检：不需要 API Key，用来快速判断「是网络问题还是模型问题」。"""
    print("1) calculator")
    calc = tools.dispatch("calculator", {"expression": "(120-100)/100*100"})
    print("   ", calc["content"].replace("\n", " "))
    calc_ok = calc["ok"] and calc["data"]["value"] == 20

    print("\n2) web_search")
    search = tools.dispatch("web_search", {"query": "DeepSeek 最新模型", "count": 3})
    print("   ", "\n    ".join(_preview(search["content"], 600).splitlines()))

    fetch_ok = None
    results = (search.get("data") or {}).get("results") or []
    if results:
        print("\n3) fetch_url")
        page = tools.dispatch("fetch_url", {"url": results[0]["url"], "max_chars": 600})
        print("   ", "\n    ".join(_preview(page["content"], 600).splitlines()))
        fetch_ok = page["ok"]

    print("\n结果：calculator", "PASS" if calc_ok else "FAIL",
          "| web_search", "PASS" if search["ok"] else "FAIL",
          "| fetch_url", "PASS" if fetch_ok else ("SKIP" if fetch_ok is None else "FAIL"))
    return 0 if calc_ok and search["ok"] else 1


def main() -> int:
    # Windows 控制台默认可能是 GBK，中文与符号混排会抛 UnicodeEncodeError
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    parser = argparse.ArgumentParser(description="week10 联网搜索 Agent")
    parser.add_argument("question", nargs="*", help="要研究的问题")
    parser.add_argument("--max-steps", type=int, default=8, help="最大工具调用步数，默认 8")
    parser.add_argument("--json", action="store_true", help="只输出轨迹 JSON")
    parser.add_argument("--quiet", action="store_true", help="只输出最终回答")
    parser.add_argument("--check", action="store_true", help="只自检工具，不调用 LLM")
    parser.add_argument("--no-save", action="store_true", help="不把轨迹写入 outputs/")
    args = parser.parse_args()

    if args.check:
        return run_check()

    question = " ".join(args.question).strip()
    if not question:
        parser.print_help()
        return 2

    try:
        traj = run_agent(
            question,
            max_steps=max(1, args.max_steps),
            emit=_make_printer(args.quiet or args.json),
        )
    except llm.LLMConfigError as e:
        print(f"\n配置错误：{e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\n已中断。", file=sys.stderr)
        return 130
    except Exception as e:
        # 常见原因：key 无效、网关不可达、模型不支持 function calling。
        # 直接打一行可读信息，比抛整段栈回溯更容易定位。
        print(f"\n运行失败：{type(e).__name__}: {e}", file=sys.stderr)
        return 1

    if not args.no_save:
        path = save_trajectory(traj)
        if not args.json:
            print(f"\n轨迹已保存：{path}")

    if args.json:
        print(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
