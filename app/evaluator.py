"""面试评分：四维度结构化打分 + 证据引用 + 改进建议。"""
from app import prompts
from app.config import Settings
from app.llm import LLM
from app.models import DimensionScore, Report, Session

DIMENSIONS = ["逻辑结构", "具体性", "真实性", "岗位匹配度"]


def evaluate(session: Session, llm: LLM, settings: Settings) -> Report:
    """收全量 transcript（与追问上下文解耦），一次性结构化评分。"""
    transcript = "\n\n".join(
        f"[第{t.round}轮]\n面试官：{t.question}\n候选人：{t.answer}"
        for t in session.turns
        if t.answer
    )
    data = llm.chat_json(
        prompts.build_scoring_messages(session.job, session.jd, transcript, session.level),
        temperature=settings.temperature_eval,
    )
    dims: dict[str, DimensionScore] = {}
    for name in DIMENSIONS:
        raw = data.get(name) or {}
        dims[name] = DimensionScore(
            score=min(max(float(raw.get("score", 0)), 0), 10),
            evidence_quote=str(raw.get("evidence_quote", "")),
            suggestion=str(raw.get("suggestion", "")),
        )
    total = round(sum(d.score for d in dims.values()) / len(dims), 1)
    return Report(dimensions=dims, total=total, summary=str(data.get("summary", "")))
