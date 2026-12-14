"""OpenAI 兼容 LLM 封装：普通对话 / JSON 输出 / token 用量统计 / 传输层重试。"""
import json
import re
import time
from dataclasses import dataclass

from openai import APIConnectionError, APITimeoutError, BadRequestError, OpenAI, RateLimitError

from app.config import Settings

# 传输层瞬时错误（超时/断连/限流）的重试参数
_RETRY_DELAYS = (2, 5, 10)
_TRANSIENT_ERRORS = (APITimeoutError, APIConnectionError, RateLimitError)


@dataclass
class Usage:
    """一次面试累计的 token 用量。"""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def add(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.calls += 1
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLM:
    """一个 LLM 实例对应一次面试，usage 即该次面试的成本。"""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.usage = Usage()
        self._client = OpenAI(base_url=settings.base_url, api_key=settings.api_key, timeout=settings.timeout)

    def chat(self, messages: list[dict], temperature: float = 0.7, json_mode: bool = False) -> str:
        kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
        last_err: Exception | None = None
        for attempt, delay in enumerate((None,) + _RETRY_DELAYS):
            if delay is not None:
                time.sleep(delay)
            try:
                resp = self._client.chat.completions.create(
                    model=self.settings.model, messages=messages, temperature=temperature, **kwargs
                )
                break
            except _TRANSIENT_ERRORS as e:
                last_err = e
                print(f"    [重试 {attempt + 1}/{len(_RETRY_DELAYS)}] {type(e).__name__}，{delay}s 后重试")
        else:
            raise last_err
        if resp.usage:
            self.usage.add(resp.usage.prompt_tokens, resp.usage.completion_tokens)
        return resp.choices[0].message.content or ""

    def chat_json(self, messages: list[dict], temperature: float = 0.7) -> dict:
        """要求模型输出 JSON 对象。两次尝试：先开 json mode，失败（400 不支持 / 解析失败）则去掉参数重试。"""
        for use_json_mode in (True, False):
            try:
                text = self.chat(messages, temperature=temperature, json_mode=use_json_mode)
            except BadRequestError:
                continue  # 该模型不支持 response_format，降级重试
            data = _extract_json_object(text)
            if data is not None:
                return data
        raise ValueError(f"模型未能返回合法 JSON，模型={self.settings.model}")


def _extract_json_object(text: str) -> dict | None:
    """从模型输出中提取第一个完整的 JSON 对象，容忍 markdown code fence。"""
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        data = json.loads(text[start : i + 1])
                        return data if isinstance(data, dict) else None
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None
