"""LLM 模拟候选人：按用例画像与缺陷风格自动回答面试问题。"""
from app import prompts
from app.llm import LLM


class SimulatedCandidate:
    """一个候选人实例对应一条评测用例，history 保证跨轮回答的前后一致性。"""

    def __init__(self, llm: LLM, case: dict):
        self.llm = llm
        self.case = case
        self.history: list[tuple[str, str]] = []

    def answer(self, question: str) -> str:
        messages = prompts.build_candidate_messages(self.case, self.history, question)
        text = self.llm.chat(messages, temperature=0.8).strip()
        self.history.append((question, text))
        return text
