"""命令行入口：python -m app.cli"""
import sys

from app import storage
from app.config import Settings, estimate_cost, setup_console_encoding
from app.interviewer import CLOSE_MESSAGE, InterviewSession


def main():
    setup_console_encoding()
    settings = Settings.from_env()
    if not settings.api_key:
        print("未配置 LLM_API_KEY：请复制 .env.example 为 .env 并填写 API key。")
        return

    print(f"模型：{settings.model}  |  轮数：{settings.min_rounds}-{settings.max_rounds}  |  摘要：{'开' if settings.max_verbatim_rounds > 0 else '关'}\n")
    job = input("目标岗位（回车默认 产品经理）: ").strip() or "产品经理"
    jd = input("岗位 JD（可空回车跳过）: ").strip()
    level = input("候选人档位（实习/校招应届/社招1-3年/资深，回车默认 社招1-3年）: ").strip()
    project = input("你准备讲的项目背景（可空回车跳过）: ").strip()

    coach = InterviewSession(settings)
    print("\n=== 面试开始：输入回答后回车发送，输入 q 提前结束 ===\n")
    print(f"面试官：{coach.start(job, jd, project, level)}\n")

    while coach.status == "questioning":
        try:
            answer = input("你：").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n(手动中断)")
            break
        if not answer:
            continue
        if answer.lower() == "q":
            break
        reply = coach.submit_answer(answer)
        if reply:
            print(f"\n面试官：{reply}\n")

    if coach.status == "questioning":  # 手动退出时补一句收尾语
        print(f"\n{CLOSE_MESSAGE}")
    print("\n=== 面试结束，正在生成评分报告 ===\n")
    report = coach.finish()

    for name, d in report.dimensions.items():
        print(f"【{name}】{d.score}/10")
        if d.evidence_quote:
            print(f"  引用：「{d.evidence_quote}」")
        print(f"  建议：{d.suggestion}\n")
    print(f"总评：{report.summary}")

    u = coach.llm.usage
    cost = estimate_cost(settings.model, u.prompt_tokens, u.completion_tokens)
    print(
        f"\nToken 用量：{u.total_tokens}（输入 {u.prompt_tokens} / 输出 {u.completion_tokens}，"
        f"{u.calls} 次调用），估算费用 ${cost:.4f}"
    )

    storage.save_session(coach.session)
    path = storage.save_report(coach.session)
    print(f"会话与报告已存档：{path}")


if __name__ == "__main__":
    main()
