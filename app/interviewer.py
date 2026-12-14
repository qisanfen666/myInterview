"""面试流程编排：开场 -> 逐轮追问 -> 结束评分。CLI 与 Web 共用同一套流程。"""
import uuid

from app import prompts
from app.config import Settings
from app.evaluator import evaluate
from app.llm import LLM
from app.models import DigPoint, Report, Session, Turn

CLOSE_MESSAGE = "好，今天的面试就到这里，感谢你的时间。可以生成反馈报告了。"


class InterviewSession:
    """一次面试的编排器。持有 Session 状态与 LLM 实例（usage 即本次面试成本）。"""

    def __init__(self, settings: Settings | None = None, llm: LLM | None = None):
        self.settings = settings or Settings.from_env()
        self.llm = llm or LLM(self.settings)
        self.session: Session | None = None

    @property
    def status(self) -> str:
        return self.session.status

    def start(self, job: str, jd: str = "", candidate_project: str = "", level: str = "") -> str:
        """生成开场问题，返回问题文本。level 为候选人档位（空 = 默认档）。"""
        level = level or prompts.DEFAULT_LEVEL
        self.session = Session(
            id=uuid.uuid4().hex[:12], job=job, jd=jd, level=level, candidate_project=candidate_project
        )
        messages = prompts.build_opening_messages(job, jd, candidate_project, level)
        question = self.llm.chat(
            messages, temperature=self.settings.temperature_interview
        ).strip()
        self.session.turns.append(Turn(round=1, question=question))
        return question

    def submit_answer(self, answer: str) -> str:
        """记录回答并生成下一问。模型在 [min_rounds, max_rounds] 区间自主决定收尾。"""
        s = self.session
        s.turns[-1].answer = answer
        if len(s.turns) >= self.settings.max_rounds:
            s.status = "ended"
            s.closing_remark = CLOSE_MESSAGE
            return CLOSE_MESSAGE

        result = self.llm.chat_json(
            prompts.build_followup_messages(self._context_for_followup(), s.level),
            temperature=self.settings.temperature_interview,
        )
        # ready_to_close 兼容布尔与字符串输出，避免 "false" 被 bool() 误判为 True
        raw_close = result.get("ready_to_close", False)
        want_close = raw_close is True or str(raw_close).strip().lower() == "true"
        remark = str(result.get("follow_up_question", "")).strip()
        if want_close and len(s.turns) >= self.settings.min_rounds:
            s.status = "ended"
            s.closing_remark = remark or CLOSE_MESSAGE
            return s.closing_remark

        next_turn = Turn(
            round=len(s.turns) + 1,
            question=str(result.get("follow_up_question", "")).strip(),
            chosen_point=str(result.get("chosen_point", "")),
            weakness_reason=str(result.get("weakness_reason", "")),
            dig_points=[
                DigPoint(**p)
                for p in result.get("diggable_points", [])
                if isinstance(p, dict) and str(p.get("point", "")).strip()
            ],
        )
        s.turns.append(next_turn)
        self._maybe_summarize()
        return next_turn.question

    def finish(self) -> Report:
        """面试结束，基于全量 transcript 生成评分报告。"""
        s = self.session
        if s.report is None:
            s.report = evaluate(s, self.llm, self.settings)
            s.status = "done"
            u = self.llm.usage
            s.usage = {
                "calls": u.calls,
                "prompt_tokens": u.prompt_tokens,
                "completion_tokens": u.completion_tokens,
            }
        return s.report

    # ---- 内部方法 ----

    def _context_for_followup(self) -> str:
        """追问上下文：滚动摘要 + 原文保留的最近轮次（摘要关闭时为全量历史）。"""
        s = self.session
        lines = []
        if s.summary:
            lines.append(f"[历史摘要] {s.summary}")
        for t in s.turns[s.summarized_rounds :]:
            lines.append(f"[第{t.round}轮]\n面试官：{t.question}\n候选人：{t.answer}")
        return "\n\n".join(lines)

    def _maybe_summarize(self):
        """摘要开关开启时，超出原文保留轮数的旧轮次增量滚动压缩。"""
        limit = self.settings.max_verbatim_rounds
        if limit <= 0:
            return
        s = self.session
        while s.summarized_rounds < len(s.turns) - limit:
            t = s.turns[s.summarized_rounds]
            s.summarized_rounds += 1
            s.summary = self.llm.chat(
                prompts.build_summary_messages(s.summary, t), temperature=0.2
            ).strip()
