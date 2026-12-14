"""面试官行为评审（LLM-as-judge）：按 rubric 维度 + 用例断言评估面试官表现。"""
from app import prompts
from app.config import Settings
from app.llm import LLM
from app.models import DimensionScore, ExpectationCheck, InterviewerReport, Session


def judge_interviewer(
    case: dict, session: Session, rubric: dict, llm: LLM, settings: Settings
) -> InterviewerReport:
    """面试结束后调用：只看面试官的问题与追问（不看候选人评分），输出行为评审。"""
    transcript = "\n\n".join(
        f"[第{t.round}轮]\n面试官：{t.question}\n候选人：{t.answer}"
        for t in session.turns
        if t.answer
    )
    if session.closing_remark:
        transcript += f"\n\n[收尾]\n面试官：{session.closing_remark}"
    return judge_transcript(case, rubric, transcript, llm, settings)


def judge_transcript(
    case: dict, rubric: dict, transcript: str, llm: LLM, settings: Settings
) -> InterviewerReport:
    """对任意 transcript 文本做评审（judge 稳定性测试 / 历史结果回溯用）。"""
    data = llm.chat_json(
        prompts.build_interviewer_judge_messages(case, rubric, transcript),
        temperature=settings.temperature_eval,
    )
    dims: dict[str, DimensionScore] = {}
    for d in rubric["dimensions"]:
        raw = data.get(d["name"]) or {}
        dims[d["name"]] = DimensionScore(
            score=min(max(float(raw.get("score", 0)), 0), 10),
            evidence_quote=str(raw.get("evidence_quote", "")),
            suggestion=str(raw.get("suggestion", "")),
        )
    checks = [
        ExpectationCheck(
            detail=str(c.get("detail", "")),
            verdict=str(c.get("verdict", "unknown")),
            evidence=str(c.get("evidence", "")),
        )
        for c in data.get("expectation_checks", [])
        if isinstance(c, dict)
    ]
    total = round(sum(v.score for v in dims.values()) / len(dims), 1) if dims else 0.0
    return InterviewerReport(
        dimensions=dims, total=total, expectation_checks=checks, summary=str(data.get("summary", ""))
    )
