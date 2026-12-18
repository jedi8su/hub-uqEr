"""
Agent 主循环：问模型 → 执行工具 → 回填观察 → 再问，直到模型给出终答。

这个循环与工具的接入方式无关：工具换成「本地年报检索」「图数据库」
也只是换一份 schema 与 dispatch 实现，循环本身不用改。
"""

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from . import llm, tools

SYSTEM_PROMPT = """你是一名联网调研助手。今天是 {today}（{weekday}）。

你的训练数据有截止日期，所以凡是涉及**可能变化的事实**（新闻、政策、价格、
版本号、人物职位、统计数字、赛事结果等），必须先调用 web_search 查证，
绝不能凭记忆直接回答。

工具选择原则：
1. 只知道「要查什么」→ web_search；已有具体链接且要读细节 → fetch_url；
   拿到数字要做同比/占比/差额 → calculator。
2. 摘要不足以支撑结论时，打开原文核对；关键数字尽量用两个独立来源交叉验证。
3. 同一条搜索连续失败两次，就换关键词或换工具，不要原样重试。

回答要求：
1. 只写资料支持的结论；每个关键事实后面用「（来源：URL）」标注出处，
   没有来源的数字宁可不写。
2. 多个来源冲突时，优先官方/一手来源，并明确说明存在分歧。
3. 搜不到就直说「没有检索到可靠信息」，不要用记忆或推测补全。
4. 用户说「最近」「今年」时，按今天 {today} 换算成具体日期再搜索。
5. 不做投资建议、医疗诊断等超出能力边界的判断。
6. 最多 {max_steps} 步工具调用，优先用最少步骤解决。

输出结构：先给一句话结论，再给分点说明，最后列「参考来源」。"""


@dataclass
class Step:
    step: int
    thought: str
    tool: str
    args: dict
    observation: str
    ok: bool
    error_type: str | None
    latency_ms: int

    def to_dict(self) -> dict:
        return {
            "step": self.step,
            "thought": self.thought,
            "tool": self.tool,
            "args": self.args,
            "observation": self.observation,
            "ok": self.ok,
            "error_type": self.error_type,
            "latency_ms": self.latency_ms,
        }


@dataclass
class Trajectory:
    question: str
    steps: list[Step] = field(default_factory=list)
    final_answer: str = ""
    total_ms: int = 0
    usage: dict = field(default_factory=lambda: {"prompt": 0, "completion": 0})

    def add(self, step: Step) -> None:
        self.steps.append(step)

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "steps": [s.to_dict() for s in self.steps],
            "final_answer": self.final_answer,
            "total_ms": self.total_ms,
            "usage": self.usage,
        }


Emit = Callable[[dict], None]


def _noop(_event: dict) -> None:
    pass


def _chat_with_retry(messages: list[dict], tool_specs: list[dict] | None, retries: int = 2):
    """
    只对「网络/限流」这类瞬时错误重试。
    参数错误重试一万次也没用，所以这里不吞 LLMConfigError。
    """
    last = None
    for attempt in range(retries + 1):
        try:
            return llm.chat(messages, tools=tool_specs)
        except llm.LLMConfigError:
            raise
        except Exception as e:
            last = e
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
    raise last


def run_agent(
    question: str,
    *,
    max_steps: int = 8,
    emit: Emit | None = None,
) -> Trajectory:
    emit = emit or _noop
    traj = Trajectory(question=question)
    started = time.perf_counter()

    now = datetime.now()
    weekday = "星期" + "一二三四五六日"[now.weekday()]
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT.format(
            today=now.strftime("%Y-%m-%d"),
            weekday=weekday,
            max_steps=max_steps,
        )},
        {"role": "user", "content": question},
    ]

    emit({"type": "start", "question": question,
          "tools": [t["function"]["name"] for t in tools.TOOL_SPECS]})

    step_no = 0
    usage_total = {"prompt": 0, "completion": 0}
    # 记录「同一工具+同一参数」出现的次数：模型陷入循环时及时打断
    call_counts: dict[str, int] = {}

    while step_no < max_steps:
        msg, usage = _chat_with_retry(messages, tools.TOOL_SPECS)
        usage_total["prompt"] += usage["prompt"]
        usage_total["completion"] += usage["completion"]

        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            traj.final_answer = (msg.content or "").strip()
            break

        # 一条 assistant 消息可能带多个调用：必须整体回填一次，再逐条追加 tool 结果，
        # 否则消息序列不合法，下一次请求会被服务端拒绝。
        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in tool_calls
            ],
        })

        for tc in tool_calls:
            step_no += 1
            name = tc.function.name
            raw_args = tc.function.arguments or "{}"

            try:
                args = json.loads(raw_args)
                parse_error = ""
            except json.JSONDecodeError as e:
                # 模型偶尔会输出不合法 JSON，这属于「参数幻觉」，要让它看见错误
                args, parse_error = {}, f"参数不是合法 JSON：{e}"

            emit({"type": "tool_start", "step": step_no, "tool": name,
                  "args": args, "raw_args": raw_args})

            signature = f"{name}:{json.dumps(args, ensure_ascii=False, sort_keys=True)}"
            call_counts[signature] = call_counts.get(signature, 0) + 1

            if parse_error:
                res = {"ok": False, "content": parse_error,
                       "error_type": "bad_args", "latency_ms": 0, "data": None}
            elif call_counts[signature] > 2:
                # 第三次完全相同的调用直接拦下：继续执行只会烧钱，不会得到新信息
                res = {
                    "ok": False,
                    "content": "同一个工具与参数已经执行过两次，结果不会变化。"
                               "请换关键词、换工具，或基于已有信息作答。",
                    "error_type": "loop_guard",
                    "latency_ms": 0,
                    "data": None,
                }
            else:
                res = tools.dispatch(name, args)

            step = Step(
                step=step_no,
                thought=(msg.content or "").strip(),
                tool=name,
                args=args,
                observation=res.get("content", ""),
                ok=bool(res.get("ok")),
                error_type=res.get("error_type"),
                latency_ms=int(res.get("latency_ms") or 0),
            )
            traj.add(step)
            emit({"type": "step", "step": step.to_dict()})

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                # 观察结果原样回填；成功与失败都让模型看到，它才能决定下一步
                "content": res.get("content", ""),
            })

        if step_no >= max_steps:
            break

    if not traj.final_answer:
        # 步数用尽时不给收尾机会，这一题就白跑了：
        # 模型可能把步数全花在搜索上，最后只憋出一句「已达到最大步数」。
        # 所以再给一次「只准说话、不准调工具」的机会，把已查到的整理成答案。
        traj.final_answer = _forced_summary(messages, max_steps)

    traj.total_ms = int((time.perf_counter() - started) * 1000)
    traj.usage = usage_total
    emit({"type": "final", "trajectory": traj.to_dict()})
    return traj


def _forced_summary(messages: list[dict], max_steps: int) -> str:
    closing = messages + [{
        "role": "user",
        "content": (
            f"（系统提示）工具调用次数已用完（上限 {max_steps} 次）。"
            "请仅根据上面已经拿到的信息回答；拿不到的部分明确说拿不到，不要编造。"
            "不要再请求调用工具。"
        ),
    }]
    try:
        msg, _ = llm.chat(closing, tools=None)
        text = (msg.content or "").strip()
        if text:
            return text
    except Exception as e:
        return f"（已达到最大工具调用步数 {max_steps}，收尾回答失败：{type(e).__name__}: {e}）"
    return f"（已达到最大工具调用步数 {max_steps}，且未能生成回答。）"


def save_trajectory(traj: Trajectory, out_dir: Path | None = None) -> Path:
    """轨迹落盘：出了问题能复盘「模型当时看到了什么」，而不是只看最终一句话。"""
    out_dir = out_dir or Path(__file__).resolve().parent.parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"traj_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(
        json.dumps(traj.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path
