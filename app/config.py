"""配置加载：.env 读取、模型定价、费用估算、控制台编码。"""
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

# 模型定价（美元 / 1M tokens）：(输入价, 输出价)。未列出的模型费用按 0 估算，可自行补充。
MODEL_PRICING: dict[str, tuple[float, float]] = {
    "deepseek-chat": (0.27, 1.10),
    "deepseek-reasoner": (0.55, 2.19),
    "gpt-4o-mini": (0.15, 0.60),
}


@dataclass
class Settings:
    base_url: str
    api_key: str
    model: str
    min_rounds: int = 5           # 面试最少提问轮数（开场问题算第 1 轮；此前模型不可收尾）
    max_rounds: int = 8           # 面试最多提问轮数（到达后强制结束）
    max_verbatim_rounds: int = 0  # 原文保留轮数，超出部分滚动为摘要；0 = 关闭摘要（全量注入历史）
    temperature_interview: float = 0.7
    temperature_eval: float = 0.2
    timeout: int = 120            # 单次 LLM 请求读超时（秒）

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(ROOT_DIR / ".env")
        return cls(
            base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1"),
            api_key=os.getenv("LLM_API_KEY", ""),
            model=os.getenv("LLM_MODEL", "deepseek-chat"),
            min_rounds=int(os.getenv("MIN_ROUNDS", "5")),
            max_rounds=int(os.getenv("MAX_ROUNDS", "8")),
            max_verbatim_rounds=int(os.getenv("MAX_VERBATIM_ROUNDS", "0")),
            timeout=int(os.getenv("LLM_TIMEOUT", "120")),
        )


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """按定价表估算一次调用的美元费用。"""
    price = MODEL_PRICING.get(model)
    if not price:
        return 0.0
    return prompt_tokens / 1e6 * price[0] + completion_tokens / 1e6 * price[1]


def setup_console_encoding() -> None:
    """Windows 控制台中文输出兜底：本地 GBK 可正常显示时不强行切换。"""
    for stream in (sys.stdout, sys.stderr):
        enc = (getattr(stream, "encoding", "") or "").lower()
        if enc not in ("utf-8", "utf8", "gbk", "gb2312", "cp936"):
            stream.reconfigure(encoding="utf-8", errors="replace")
