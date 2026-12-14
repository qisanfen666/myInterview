"""数据模型：面试会话、逐轮记录、评分报告。"""
from pydantic import BaseModel, Field


class DigPoint(BaseModel):
    """从候选人回答中提取的可深挖点。"""

    point: str = Field(description="可深挖的具体点")
    weakness: str = Field(default="", description="为什么值得追问：空话/缺数据/缺归因/前后矛盾等")


class Turn(BaseModel):
    """一轮问答。"""

    round: int
    question: str
    answer: str = ""
    dig_points: list[DigPoint] = Field(default_factory=list)
    chosen_point: str = ""    # 选中最弱、被追问的点
    weakness_reason: str = ""  # 追问理由


class DimensionScore(BaseModel):
    """单维度评分。"""

    score: float = Field(ge=0, le=10)
    evidence_quote: str = Field(description="该维度最典型的回答原句")
    suggestion: str = Field(description="针对该引用句的具体改进建议")


class Report(BaseModel):
    """面试反馈报告。"""

    dimensions: dict[str, DimensionScore]
    total: float
    summary: str = Field(default="", description="三句话以内的总评")


class ExpectationCheck(BaseModel):
    """单条面试官行为断言的判定结果。"""

    detail: str = Field(description="期望原文")
    verdict: str = Field(description="pass / partial / fail")
    evidence: str = Field(default="", description="面试官对应原句或未命中说明")


class InterviewerReport(BaseModel):
    """面试官行为评审报告（LLM-as-judge，按 rubric 维度）。"""

    dimensions: dict[str, DimensionScore]
    total: float
    expectation_checks: list[ExpectationCheck] = Field(default_factory=list)
    summary: str = ""


class Session(BaseModel):
    """一次面试会话的完整状态（含逐轮记录，供评分与存档）。"""

    id: str
    job: str
    jd: str = ""
    level: str = ""              # 候选人档位（空 = 默认档，见 prompts.DEFAULT_LEVEL）
    candidate_project: str = ""
    status: str = "questioning"  # questioning / ended / done
    closing_remark: str = ""     # 面试官收尾致辞（自主收尾或强制结束时生成，供评审与展示）
    turns: list[Turn] = Field(default_factory=list)
    summary: str = ""            # 历史滚动摘要（max_verbatim_rounds > 0 时启用）
    summarized_rounds: int = 0   # 已压缩进摘要的轮数
    report: Report | None = None
    usage: dict = Field(default_factory=dict)  # {calls, prompt_tokens, completion_tokens}
