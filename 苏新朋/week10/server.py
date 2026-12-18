"""
week10 联网 Agent 的验证服务：一个页面 + 四个接口。

为什么不用纯静态 HTML：
  1. 浏览器直连模型服务会被 CORS 挡住；
  2. API Key 不能放进前端代码或 localStorage——任何人打开开发者工具都能拿走。

接口：
  GET  /                 验证页面
  GET  /api/health       模型与 Key 状态
  POST /api/run          启动一次问答，立即返回 job_id
  GET  /api/job/{id}     轮询轨迹（支持 since 增量拉取）
  GET  /api/check        工具自检（不消耗模型调用）

为什么用「启动 + 轮询」而不是 SSE：
  轮询的每一步都能在浏览器网络面板里看到，出问题时最容易定位；
  对本地演示来说，600ms 的延迟换来的是可调试性。
"""

import argparse
import os
import threading
import time
import uuid
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from agent import llm, tools
from agent.loop import run_agent, save_trajectory

BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML = BASE_DIR / "web" / "index.html"

app = FastAPI(title="week10 联网 Agent 验证台", docs_url="/api/docs")

# 内存里的任务表：重启即清空，够本地验证用；不引入数据库
JOBS: dict[str, dict] = {}
LOCK = threading.RLock()
MAX_JOBS = 20


class RunRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    max_steps: int = Field(default=8, ge=1, le=15)


def _has_key() -> bool:
    return bool(os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY"))


def _cleanup() -> None:
    """只保留最近 MAX_JOBS 个任务，避免长时间开着页面把内存占满。"""
    if len(JOBS) <= MAX_JOBS:
        return
    for job_id in sorted(JOBS, key=lambda k: JOBS[k]["created"])[: len(JOBS) - MAX_JOBS]:
        if JOBS[job_id]["status"] != "running":
            JOBS.pop(job_id, None)


def _run_job(job_id: str, question: str, max_steps: int) -> None:
    job = JOBS[job_id]

    def emit(event: dict) -> None:
        # final 事件里带完整轨迹，和 job["trajectory"] 重复；这里只留信号，减小轮询体积
        if event.get("type") == "final":
            event = {"type": "final"}
        with LOCK:
            job["events"].append(event)

    try:
        traj = run_agent(question, max_steps=max_steps, emit=emit)
        path = save_trajectory(traj)
        with LOCK:
            job["trajectory"] = traj.to_dict()
            job["trace_file"] = str(path)
            job["status"] = "done"
    except llm.LLMConfigError as e:
        with LOCK:
            job["status"] = "error"
            job["error"] = str(e)
    except Exception as e:
        with LOCK:
            job["status"] = "error"
            job["error"] = f"{type(e).__name__}: {e}"


@app.get("/")
def index():
    if not INDEX_HTML.exists():
        raise HTTPException(500, "web/index.html 不存在")
    return FileResponse(INDEX_HTML)


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "llm_configured": _has_key(),
        # get_model 只读环境变量，不会触发网络请求
        "model": llm.get_model(),
        "tools": [t["function"]["name"] for t in tools.TOOL_SPECS],
    }


@app.post("/api/run")
def start_run(req: RunRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(400, "问题不能为空")
    if not _has_key():
        raise HTTPException(
            400,
            "服务端未配置 API Key。请先设置环境变量 LLM_API_KEY（或 DEEPSEEK_API_KEY）再重启服务。",
        )

    job_id = uuid.uuid4().hex[:12]
    with LOCK:
        JOBS[job_id] = {
            "created": time.time(),
            "started": time.time(),
            "status": "running",
            "question": question,
            "events": [],
            "trajectory": None,
            "error": None,
        }
        _cleanup()

    threading.Thread(
        target=_run_job, args=(job_id, question, req.max_steps), daemon=True
    ).start()
    return {"job_id": job_id}


@app.get("/api/job/{job_id}")
def get_job(job_id: str, since: int = 0):
    with LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(404, "任务不存在或已过期")
        events = job["events"][max(0, since):]
        total = len(job["events"])
        payload = {
            "job_id": job_id,
            "status": job["status"],
            "events": events,
            "total": total,
            "elapsed_ms": int((time.time() - job["started"]) * 1000),
            "trajectory": job["trajectory"],
            "trace_file": job.get("trace_file"),
            "error": job["error"],
        }
    return payload


@app.get("/api/check")
def check_tools():
    """
    工具自检：不调用 LLM，用来回答「是网络问题还是模型问题」。
    同步函数会被 FastAPI 放进线程池，不会堵住事件循环。
    """
    started = time.perf_counter()
    checks = []

    calc = tools.dispatch("calculator", {"expression": "(120-100)/100*100"})
    checks.append({
        "name": "calculator",
        "ok": calc["ok"],
        "latency_ms": calc["latency_ms"],
        "content": calc["content"],
    })

    search = tools.dispatch("web_search", {"query": "DeepSeek 最新模型", "count": 3})
    checks.append({
        "name": "web_search",
        "ok": search["ok"],
        "latency_ms": search["latency_ms"],
        "content": search["content"][:1200],
    })

    results = (search.get("data") or {}).get("results") or []
    if results:
        page = tools.dispatch("fetch_url", {"url": results[0]["url"], "max_chars": 600})
        checks.append({
            "name": "fetch_url",
            "ok": page["ok"],
            "latency_ms": page["latency_ms"],
            "content": page["content"][:1200],
        })
    else:
        checks.append({
            "name": "fetch_url",
            "ok": None,
            "latency_ms": 0,
            "content": "跳过：web_search 没有返回可抓取的链接",
        })

    return {
        "checks": checks,
        "elapsed_ms": int((time.perf_counter() - started) * 1000),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="week10 联网 Agent 验证服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()

    if not _has_key():
        print("提示：未检测到 LLM_API_KEY，页面能打开、工具自检可用，但无法运行 Agent。")

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
