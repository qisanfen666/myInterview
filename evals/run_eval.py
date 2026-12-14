"""批量评测入口：python -m evals.run_eval [--cases 路径] [--rubric 路径] [--limit N]

每条用例自动进行一轮完整模拟面试（LLM 扮演候选人），随后双路评分：
- 候选人四维度评分（app/evaluator.py）
- 面试官行为评审：LLM-as-judge 按 rubric 维度 + 用例断言逐条判定（evals/interviewer_judge.py）

结果落盘 data/eval_results/{时间戳}/（逐条 + eval_summary.json），打印汇总表与未通过断言明细。

这是后续离线测评模型、测评闭环与回归迭代的挂载点：
- 新增用例：往 evals/cases/standard_set_v1.json 加 JSON（schema 同现有条目）
- 回归对比：prompt 或模型变更后重跑，对比 eval_summary.json 候选人/面试官两组维度均分
"""
import argparse
import json
import sys
import time
from pathlib import Path

from app.config import ROOT_DIR, Settings, estimate_cost, setup_console_encoding
from app.interviewer import InterviewSession
from app import storage
from evals.candidate import SimulatedCandidate
from evals.interviewer_judge import judge_interviewer

DEFAULT_CASES = ROOT_DIR / "evals" / "cases" / "standard_set_v1.json"
DEFAULT_RUBRIC = ROOT_DIR / "evals" / "cases" / "interviewer_rubric.json"
DIMENSIONS = ["逻辑结构", "具体性", "真实性", "岗位匹配度"]


def load_cases(path, limit: int) -> list[dict]:
    cases = json.loads(path.read_text(encoding="utf-8"))
    return cases[:limit] if limit else cases


def run_case(case: dict, settings: Settings, rubric: dict) -> dict:
    """自动跑完一条用例：完整模拟面试 -> 候选人评分 -> 面试官行为评审。"""
    candidate_cfg = case.get("candidate", {})
    coach = InterviewSession(settings)
    question = coach.start(
        case["job"], case.get("jd", ""), candidate_cfg.get("project", ""), case.get("level", "")
    )
    candidate = SimulatedCandidate(coach.llm, case)

    while coach.status == "questioning":
        answer = candidate.answer(question)
        question = coach.submit_answer(answer)

    report = coach.finish()
    i_report = judge_interviewer(case, coach.session, rubric, coach.llm, settings)
    if len(i_report.expectation_checks) != len(case["expectations"]):
        print(
            f"    [警告] judge 断言数({len(i_report.expectation_checks)})与用例期望数"
            f"({len(case['expectations'])})不一致，本条对比口径可能有偏差"
        )
    u = coach.llm.usage
    return {
        "case_id": case["case_id"],
        "job": case["job"],
        "session_id": coach.session.id,
        "candidate": {
            "total": report.total,
            "dimensions": {name: report.dimensions[name].score for name in DIMENSIONS},
            "summary": report.summary,
        },
        "interviewer": {
            "total": i_report.total,
            "dimensions": {name: d.score for name, d in i_report.dimensions.items()},
            "expectation_checks": [c.model_dump() for c in i_report.expectation_checks],
            "summary": i_report.summary,
        },
        "usage": {"calls": u.calls, "prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens},
        "cost_usd": round(estimate_cost(settings.model, u.prompt_tokens, u.completion_tokens), 4),
        "closing_remark": coach.session.closing_remark,
        "transcript": [
            {"round": t.round, "question": t.question, "answer": t.answer,
             "chosen_point": t.chosen_point, "weakness_reason": t.weakness_reason}
            for t in coach.session.turns
        ],
    }


def _avg(values: list[float]) -> float:
    return round(sum(values) / len(values), 1) if values else 0.0


def _std(values: list[float]) -> float:
    """总体标准差；样本数 < 2 时为 0。"""
    if len(values) < 2:
        return 0.0
    m = sum(values) / len(values)
    return round((sum((v - m) ** 2 for v in values) / len(values)) ** 0.5, 2)


def _stability_block(ok: list[dict], i_dims: list[str], repeat: int) -> dict:
    """按用例聚合多次运行结果，输出稳定性统计。"""
    groups: dict[str, list[dict]] = {}
    for r in ok:
        groups.setdefault(r["case_id"], []).append(r)
    per_case = []
    for cid, runs in groups.items():
        c_tot = [r["candidate"]["total"] for r in runs]
        i_tot = [r["interviewer"]["total"] for r in runs]
        passed = [sum(1 for c in r["interviewer"]["expectation_checks"] if c["verdict"] == "pass")
                  for r in runs]
        dim_std = {n: _std([r["interviewer"]["dimensions"].get(n, 0) for r in runs]) for n in i_dims}
        per_case.append({
            "case_id": cid,
            "runs": len(runs),
            "candidate_total": {"mean": _avg(c_tot), "std": _std(c_tot)},
            "interviewer_total": {"mean": _avg(i_tot), "std": _std(i_tot)},
            "assertion_passed": {"mean": round(sum(passed) / len(passed), 1),
                                 "std": _std(passed), "values": passed},
            "interviewer_dim_std": dim_std,
        })
    all_dim_stds = [s for pc in per_case for s in pc["interviewer_dim_std"].values()]
    return {
        "repeat": repeat,
        "per_case": per_case,
        "avg_interviewer_dim_std": round(sum(all_dim_stds) / len(all_dim_stds), 2) if all_dim_stds else 0.0,
        "avg_candidate_total_std": round(
            sum(pc["candidate_total"]["std"] for pc in per_case) / len(per_case), 2
        ) if per_case else 0.0,
    }


def main():
    setup_console_encoding()
    parser = argparse.ArgumentParser(description="AI 面试陪练批量评测")
    parser.add_argument("--cases", type=str, default=str(DEFAULT_CASES), help="评测用例 JSON 路径")
    parser.add_argument("--rubric", type=str, default=str(DEFAULT_RUBRIC), help="面试官评分 rubric 路径")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条用例，0 = 全部")
    parser.add_argument("--repeat", type=int, default=1,
                        help="每条用例重复跑 K 次，输出稳定性统计（mean±std），默认 1")
    args = parser.parse_args()

    settings = Settings.from_env()
    if not settings.api_key:
        print("未配置 LLM_API_KEY：请复制 .env.example 为 .env 并填写 API key。")
        return
    rubric = json.loads(Path(args.rubric).read_text(encoding="utf-8"))
    i_dims = [d["name"] for d in rubric["dimensions"]]
    cases = load_cases(Path(args.cases), args.limit)
    repeat_note = f" | 每条重复 {args.repeat} 次" if args.repeat > 1 else ""
    print(f"模型：{settings.model} | 用例数：{len(cases)} | 轮数：{settings.min_rounds}-{settings.max_rounds}（动态）{repeat_note}\n")

    results = []
    for i, case in enumerate(cases, 1):
        print(f"[{i}/{len(cases)}] 正在跑 {case['case_id']} ...")
        for rep in range(args.repeat):
            if args.repeat > 1:
                print(f"    第 {rep + 1}/{args.repeat} 次 ...")
            try:
                r = run_case(case, settings, rubric)
                r["repeat"] = rep
                results.append(r)
            except Exception as e:  # 单条失败不中断整批，错误记录进 summary
                print(f"    失败，跳过：{type(e).__name__}: {str(e)[:120]}")
                results.append({"case_id": case["case_id"], "repeat": rep,
                                "error": f"{type(e).__name__}: {e}"})

    ok = [r for r in results if "error" not in r]
    if not ok:
        print("\n全部用例失败，未生成结果。")
        return

    # 逐条落盘（repeat > 1 时按 次序 后缀区分）
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = storage.EVAL_RESULTS_DIR / ts
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in ok:
        suffix = "" if args.repeat == 1 else f"_r{r.get('repeat', 0)}"
        (out_dir / f"{r['case_id']}{suffix}.json").write_text(
            json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # 汇总表
    header = f"{'case_id':<24}{'候选总分':>8}" + "".join(f"{n:>10}" for n in i_dims) \
        + f"{'面试官分':>8}{'断言':>7}{'tokens':>10}{'费用$':>9}"
    print("\n" + header)
    print("-" * len(header))
    for r in ok:
        iv = r["interviewer"]
        passed = sum(1 for c in iv["expectation_checks"] if c["verdict"] == "pass")
        total_checks = len(iv["expectation_checks"])
        row = f"{r['case_id']:<24}{r['candidate']['total']:>8}" \
            + "".join(f"{iv['dimensions'].get(n, 0):>10}" for n in i_dims) \
            + f"{iv['total']:>8}{f'{passed}/{total_checks}':>7}" \
            + f"{r['usage']['prompt_tokens'] + r['usage']['completion_tokens']:>10}{r['cost_usd']:>9}"
        print(row)

    # 未通过断言明细
    failed = [(r["case_id"], c) for r in ok
              for c in r["interviewer"]["expectation_checks"] if c["verdict"] != "pass"]
    all_checks = sum(len(r["interviewer"]["expectation_checks"]) for r in ok)
    print("-" * len(header))
    print(f"断言通过 {all_checks - len(failed)}/{all_checks}")
    for cid, c in failed:
        print(f"  [{c['verdict']}] {cid}: {c['detail']}")
        if c["evidence"]:
            print(f"      证据：{c['evidence'][:80]}")
    for r in results:
        if "error" in r:
            print(f"  [用例失败] {r['case_id']}: {r['error'][:120]}")

    # 稳定性统计（repeat > 1 时）
    stability = None
    if args.repeat > 1:
        stability = _stability_block(ok, i_dims, args.repeat)
        print(f"\n稳定性（mean±std，std 越小越稳 | 共 {args.repeat} 次/条）")
        for pc in stability["per_case"]:
            dim_max = max(pc["interviewer_dim_std"].values())
            print(f"  {pc['case_id']:<24}"
                  f"候选 {pc['candidate_total']['mean']}±{pc['candidate_total']['std']}  "
                  f"面试官 {pc['interviewer_total']['mean']}±{pc['interviewer_total']['std']}  "
                  f"断言均值 {pc['assertion_passed']['mean']}±{pc['assertion_passed']['std']}  "
                  f"维度std最大 {dim_max}")
        print(f"  整体：面试官维度std均值 {stability['avg_interviewer_dim_std']}"
              f" | 候选总分std均值 {stability['avg_candidate_total_std']}")

    # 汇总落盘（回归迭代对比的基准文件）
    summary = {
        "timestamp": ts,
        "model": settings.model,
        "case_count": len(cases),
        "repeat": args.repeat,
        "failed_cases": [r["case_id"] for r in results if "error" in r],
        "candidate": {
            "dimension_avg": {n: _avg([r["candidate"]["dimensions"][n] for r in ok]) for n in DIMENSIONS},
            "total_avg": _avg([r["candidate"]["total"] for r in ok]),
        },
        "interviewer": {
            "dimension_avg": {n: _avg([r["interviewer"]["dimensions"].get(n, 0) for r in ok]) for n in i_dims},
            "total_avg": _avg([r["interviewer"]["total"] for r in ok]),
            "expectation_pass_rate": f"{all_checks - len(failed)}/{all_checks}",
        },
        "total_tokens": sum(r["usage"]["prompt_tokens"] + r["usage"]["completion_tokens"] for r in ok),
        "total_cost_usd": round(sum(r["cost_usd"] for r in ok), 4),
        "stability": stability,
        "cases": [
            {k: r[k] for k in ("case_id", "candidate", "interviewer", "usage", "cost_usd")}
            for r in ok
        ],
    }
    summary_path = out_dir / "eval_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果目录：{out_dir}  |  汇总：{summary_path}")


if __name__ == "__main__":
    main()
