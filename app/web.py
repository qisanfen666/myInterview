"""Web 入口：uvicorn app.web:app  然后访问 http://127.0.0.1:8000

与 CLI 共用 InterviewSession。会话保存在内存 dict 并同步落盘；
进程重启后内存会话丢失，需重新开始（demo 约束）。
"""
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import storage
from app.config import ROOT_DIR, estimate_cost
from app.interviewer import InterviewSession

app = FastAPI(title="AI 面试陪练")

_sessions: dict[str, InterviewSession] = {}

PRESET_JOBS = [
    {"job": "产品经理", "jd": "负责核心业务线的产品规划与迭代，擅长数据分析，3年以上经验"},
    {"job": "后端工程师", "jd": "负责高并发服务端系统设计与稳定性建设，熟悉分布式系统"},
    {"job": "数据分析师", "jd": "负责业务指标体系搭建与增长归因分析，熟练使用 SQL"},
]


class StartReq(BaseModel):
    job: str
    jd: str = ""
    level: str = ""    # 候选人档位：实习 / 校招应届 / 社招1-3年 / 资深，空 = 默认
    project: str = ""


class AnswerReq(BaseModel):
    session_id: str
    answer: str


class FinishReq(BaseModel):
    session_id: str


@app.get("/api/jobs")
def list_jobs():
    return PRESET_JOBS


@app.post("/api/start")
def start(req: StartReq):
    coach = InterviewSession()
    question = coach.start(req.job, req.jd, req.project, req.level)
    _sessions[coach.session.id] = coach
    storage.save_session(coach.session)
    return {"session_id": coach.session.id, "question": question}


@app.post("/api/answer")
def answer(req: AnswerReq):
    coach = _sessions.get(req.session_id)
    if coach is None:
        raise HTTPException(404, "会话不存在或已过期，请重新开始")
    reply = coach.submit_answer(req.answer)
    storage.save_session(coach.session)
    return {"reply": reply, "status": coach.status}


@app.post("/api/finish")
def finish(req: FinishReq):
    coach = _sessions.get(req.session_id)
    if coach is None:
        raise HTTPException(404, "会话不存在或已过期，请重新开始")
    if not any(t.answer for t in coach.session.turns):
        raise HTTPException(400, "还没有任何回答，至少回答一轮后才能生成报告")
    report = coach.finish()
    storage.save_session(coach.session)
    storage.save_report(coach.session)
    u = coach.llm.usage
    return {
        "report": report.model_dump(),
        "usage": {
            "total_tokens": u.total_tokens,
            "prompt_tokens": u.prompt_tokens,
            "completion_tokens": u.completion_tokens,
        },
        "cost_usd": round(estimate_cost(coach.settings.model, u.prompt_tokens, u.completion_tokens), 4),
    }


app.mount("/", StaticFiles(directory=ROOT_DIR / "static", html=True), name="static")
