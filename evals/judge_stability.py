"""judge 稳定性测试：对已存档结果里的 transcript 重复评审 N 次，量化 judge 自身的波动。

用法：python -m evals.judge_stability --result-dir data/eval_results/20261203_220125 [--times 5]

零面试成本：transcript 直接读存档，只花 judge 调用的 token。输出两个指标：
- 维度分波动：同一 transcript 各维度分的 std（越小越稳）
- 断言判定一致率：同一期望 N 次判定中与多数派一致的比例；pass/非 pass 之间摇摆的期望数单独计数
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

from app.config import ROOT_DIR, Settings, setup_console_encoding
from app.llm import LLM
from evals.interviewer_judge import judge_transcript

DEFAULT_RUBRIC = ROOT_DIR / "evals" / "cases" / "interviewer_rubric.json"
CASE_FILES = [
    ROOT_DIR / "evals" / "cases" / "standard_set_v1.json",
    ROOT_DIR / "evals" / "cases" / "blind_set_v1.json",
    ROOT_DIR / "evals" / "cases" / "standard_set_v2.json",
    ROOT_DIR / "evals" / "cases" / "blind_set_v2.json",
]


def _load_case_lookup() -> dict:
    lookup = {}
    for p in CASE_FILES:
        if p.exists():
            for c in json.loads(p.read_text(encoding="utf-8")):
                lookup[c["case_id"]] = c
    return lookup


def _std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = sum(values) / len(values)
    return round((sum((v - m) ** 2 for v in values) / len(values)) ** 0.5, 2)


def main():
    setup_console_encoding()
    parser = argparse.ArgumentParser(description="judge 稳定性测试")
    parser.add_argument("--result-dir", required=True, help="已存档的评测结果目录")
    parser.add_argument("--times", type=int, default=5, help="每条 transcript 重复评审次数")
    parser.add_argument("--rubric", default=str(DEFAULT_RUBRIC))
    args = parser.parse_args()

    settings = Settings.from_env()
    if not settings.api_key:
        print("未配置 LLM_API_KEY：请复制 .env.example 为 .env 并填写 API key。")
        return
    rubric = json.loads(Path(args.rubric).read_text(encoding="utf-8"))
    dim_names = [d["name"] for d in rubric["dimensions"]]
    lookup = _load_case_lookup()
    result_dir = Path(args.result_dir)
    files = [f for f in sorted(result_dir.glob("*.json")) if f.name != "eval_summary.json"]
    if not files:
        print(f"目录里没有逐条结果文件：{result_dir}")
        return

    print(f"judge 稳定性：{result_dir.name} | 每条评审 {args.times} 次 | 共 {len(files)} 条 | 模型：{settings.model}\n")
    llm = LLM(settings)
    rows = []
    for f in files:
        result = json.loads(f.read_text(encoding="utf-8"))
        cid = result["case_id"]
        case = lookup.get(cid)
        if case is None:
            print(f"[跳过] {cid}：在用例集中找不到定义")
            continue
        transcript = "\n\n".join(
            f"[第{t['round']}轮]\n面试官：{t['question']}\n候选人：{t['answer']}"
            for t in result["transcript"] if t.get("answer")
        )
        if result.get("closing_remark"):  # 与正式评审口径一致：收尾致辞纳入上下文
            transcript += f"\n\n[收尾]\n面试官：{result['closing_remark']}"
        verdicts_by_exp: list[list[str]] = []
        dim_scores: dict[str, list[float]] = {n: [] for n in dim_names}
        try:
            for k in range(args.times):
                print(f"  {cid} 第 {k + 1}/{args.times} 次评审 ...")
                rep = judge_transcript(case, rubric, transcript, llm, settings)
                for n in dim_names:
                    dim_scores[n].append(rep.dimensions[n].score)
                for i, c in enumerate(rep.expectation_checks):
                    if i >= len(verdicts_by_exp):
                        verdicts_by_exp.append([])
                    verdicts_by_exp[i].append(c.verdict)
        except Exception as e:
            print(f"  失败，跳过该条：{type(e).__name__}: {str(e)[:120]}")
            continue
        agree_rates, pass_flips = [], 0
        for vs in verdicts_by_exp:
            if not vs:
                continue
            majority, cnt = Counter(vs).most_common(1)[0]
            agree_rates.append(cnt / len(vs))
            if len({(v == "pass") for v in vs}) > 1:  # pass 与非 pass 之间摇摆
                pass_flips += 1
        dim_std = {n: _std(dim_scores[n]) for n in dim_names}
        rows.append({
            "case_id": cid,
            "dim_std": dim_std,
            "max_dim_std": max(dim_std.values()) if dim_std else 0.0,
            "verdict_agreement": round(sum(agree_rates) / len(agree_rates), 2) if agree_rates else 0.0,
            "pass_flip_exps": pass_flips,
            "exp_count": len(case["expectations"]),
        })

    if not rows:
        print("没有可统计的结果。")
        return
    header = f"{'case_id':<24}" + "".join(f"{n:>10}" for n in dim_names) \
        + f"{'一致率':>8}{'摇摆期望':>9}"
    print("\n" + header)
    print("-" * len(header))
    for r in rows:
        flips = f"{r['pass_flip_exps']}/{r['exp_count']}"
        print(f"{r['case_id']:<24}"
              + "".join(f"{r['dim_std'].get(n, 0):>10}" for n in dim_names)
              + f"{r['verdict_agreement']:>8}{flips:>9}")

    avg_std = round(sum(r["max_dim_std"] for r in rows) / len(rows), 2)
    avg_agree = round(sum(r["verdict_agreement"] for r in rows) / len(rows), 2)
    total_flips = sum(r["pass_flip_exps"] for r in rows)
    print("-" * len(header))
    print(f"维度分std均值 {avg_std} | 断言判定一致率均值 {avg_agree} | pass摇摆期望总数 {total_flips}")

    report = {
        "result_dir": result_dir.name,
        "times": args.times,
        "model": settings.model,
        "timestamp": time.strftime("%Y%m%d_%H%M%S"),
        "rows": rows,
        "avg_dim_std": avg_std,
        "avg_verdict_agreement": avg_agree,
        "pass_flip_total": total_flips,
        "usage": {"calls": llm.usage.calls, "prompt_tokens": llm.usage.prompt_tokens,
                  "completion_tokens": llm.usage.completion_tokens},
    }
    out = result_dir / "judge_stability.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告：{out}")


if __name__ == "__main__":
    main()
