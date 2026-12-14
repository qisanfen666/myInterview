"""幻觉率检查（纯代码校验，零 LLM 成本）：验证评测证据与埋点的真实性。

用法：
    python -m evals.hallucination_check --all                  # 回溯全部结果目录
    python -m evals.hallucination_check --result-dir data/eval_results/xxx

三项检查：
1. judge 引文校验：expectation_checks[].evidence 与 summary 中的引号片段
   必须能在 transcript 里找到（精确子串，失败降级模糊匹配），找不到 = 可疑幻觉
2. 埋点命中校验：用例 probe_targets 必须真的出现在候选人回答里，
   否则该场面试对该用例无效（judge 可能枉判面试官）
3. 输出汇总：每目录可疑幻觉数 / 埋点缺失数，报告落盘 hallucination_report.json
"""
import argparse
import difflib
import json
import re
import time
from pathlib import Path

from app import storage
from app.config import ROOT_DIR, setup_console_encoding

EVAL_RESULTS_DIR = storage.EVAL_RESULTS_DIR

CASE_FILES = [
    ROOT_DIR / "evals" / "cases" / "standard_set_v1.json",
    ROOT_DIR / "evals" / "cases" / "blind_set_v1.json",
]
QUOTE_CHARS = "「」『』“”‘’'\""
MIN_SPAN_LEN = 6      # 短于此的引号片段视为术语引用，不校验
FUZZY_PASS = 0.75     # 片段模糊匹配通过阈值
PROBE_FUZZY = 0.60    # 埋点模糊匹配通过阈值


def _norm(text: str) -> str:
    """去空白与常见标点，消除排版差异后做精确匹配。"""
    return re.sub(r"[\s，。、；：？！,.;:?!\"'「」『』（）()《》\u3000]+", "", text or "")


def _best_ratio(span: str, texts: list[str]) -> float:
    return max(
        (difflib.SequenceMatcher(None, span, t).ratio() for t in texts if t),
        default=0.0,
    )


def _containment(span: str, texts: list[str]) -> float:
    """片段在文本中的包含率：匹配字符数 / 片段长度。适合短片段 vs 长文本。"""
    best = 0.0
    for t in texts:
        if not t:
            continue
        sm = difflib.SequenceMatcher(None, span, t)
        matched = sum(b.size for b in sm.get_matching_blocks())
        best = max(best, matched / max(len(span), 1))
    return best


def _is_analytic_shorthand(span: str) -> bool:
    """判断引号片段是否为 judge 的分析速记（概念链/对比式短语），非原句引用。"""
    return ("→" in span) or ("vs" in span.lower()) or ("/" in span)


def _extract_quoted_spans(text: str) -> list[str]:
    """提取引号内的片段（长度 >= MIN_SPAN_LEN 才算校验对象）。"""
    parts = re.split(f"[{re.escape(QUOTE_CHARS)}]", text or "")
    return [p.strip() for p in parts[1::2] if len(p.strip()) >= MIN_SPAN_LEN]


def _load_case_lookup() -> dict:
    lookup = {}
    for p in CASE_FILES:
        if p.exists():
            for c in json.loads(p.read_text(encoding="utf-8")):
                lookup[c["case_id"]] = c
    return lookup


def check_result_file(path: Path, lookup: dict) -> dict:
    """对单份存档结果执行幻觉检查，返回检查报告。"""
    r = json.loads(path.read_text(encoding="utf-8"))
    cid = r["case_id"]
    rep_idx = r.get("repeat", 0)
    questions = [t.get("question", "") for t in r["transcript"]]
    answers = [t.get("answer", "") for t in r["transcript"]]
    if r.get("closing_remark"):  # 收尾致辞也是 judge 可引用的原文（[收尾] 段）
        questions.append(r["closing_remark"])
    pool_texts = [_norm(q) for q in questions] + [_norm(a) for a in answers]
    pool_concat = "".join(pool_texts)
    answers_norm = [_norm(a) for a in answers]

    iv = r.get("interviewer", {})
    judge_texts = [c.get("evidence", "") for c in iv.get("expectation_checks", [])]
    if iv.get("summary"):
        judge_texts.append(iv["summary"])

    # —— 检查 1：judge 引文必须能在 transcript 中找到 ——
    suspects, checked, skipped = [], 0, 0
    for ti, text in enumerate(judge_texts):
        for span in _extract_quoted_spans(text):
            if _is_analytic_shorthand(span):
                skipped += 1
                continue
            checked += 1
            span_n = _norm(span)
            if span_n and span_n in pool_concat:
                continue
            ratio = _containment(span_n, pool_texts)
            if ratio < FUZZY_PASS:
                suspects.append({
                    "case_id": cid, "repeat": rep_idx,
                    "source": f"judge_texts[{ti}]",
                    "span": span[:60], "containment": round(ratio, 2),
                })

    # —— 检查 2：埋点必须真的出现在候选人回答里 ——
    case = lookup.get(cid)
    probe_report = {"total": 0, "hit": 0, "missing": []}
    if case:
        answers_concat = "".join(answers_norm)
        for probe in case.get("probe_targets", []):
            hint = probe["hint"] if isinstance(probe, dict) else str(probe)
            probe_report["total"] += 1
            # 矛盾类埋点是描述（"A 与 B 矛盾"）而非原文，拆片段任一命中即算命中
            fragments = [_norm(f) for f in re.split(r"[，,；;]|\s+vs\s+|\s+与\s+", hint)]
            fragments = [f for f in fragments if len(f) >= 2]
            hit = any(f in answers_concat or _containment(f, answers_norm) >= PROBE_FUZZY
                      for f in fragments) if fragments else True
            if hit:
                probe_report["hit"] += 1
            else:
                probe_report["missing"].append(hint[:40])

    return {
        "case_id": cid, "repeat": rep_idx, "file": path.name,
        "quotes_checked": checked, "spans_skipped_as_shorthand": skipped,
        "suspects": suspects,
        "probe": probe_report,
    }


def check_dir(d: Path, lookup: dict) -> dict | None:
    files = [f for f in sorted(d.glob("*.json"))
             if f.name not in ("eval_summary.json", "judge_stability.json",
                               "hallucination_report.json")]
    if not files:
        return None
    results = [check_result_file(f, lookup) for f in files]
    total_q = sum(r["quotes_checked"] for r in results)
    total_s = sum(len(r["suspects"]) for r in results)
    p_total = sum(r["probe"]["total"] for r in results)
    p_hit = sum(r["probe"]["hit"] for r in results)
    return {
        "dir": d.name, "files": len(files),
        "quotes_checked": total_q, "suspect_hallucinations": total_s,
        "hallucination_rate": round(total_s / total_q, 3) if total_q else 0.0,
        "probes_total": p_total, "probes_hit": p_hit,
        "detail": results,
    }


def main():
    setup_console_encoding()
    parser = argparse.ArgumentParser(description="幻觉率检查（纯代码，零 LLM 成本）")
    parser.add_argument("--result-dir", help="指定结果目录；不传且带 --all 时回溯全部")
    parser.add_argument("--all", action="store_true", help="回溯 data/eval_results 下全部目录")
    args = parser.parse_args()
    if not args.all and not args.result_dir:
        parser.error("请指定 --result-dir 或使用 --all")

    lookup = _load_case_lookup()
    dirs = ([EVAL_RESULTS_DIR] if args.result_dir is None
            else [Path(args.result_dir)])
    if args.all:
        dirs = sorted(p for p in EVAL_RESULTS_DIR.glob("*") if p.is_dir())

    reports = []
    for d in dirs:
        rep = check_dir(d, lookup)
        if rep is None:
            continue
        reports.append(rep)
        flag = "OK" if rep["suspect_hallucinations"] == 0 else "SUSPECT"
        print(f"[{flag}] {rep['dir']}: 引文 {rep['quotes_checked']} 处 | "
              f"可疑幻觉 {rep['suspect_hallucinations']} ({rep['hallucination_rate']:.1%}) | "
              f"埋点命中 {rep['probes_hit']}/{rep['probes_total']}")
        for r in rep["detail"]:
            for s in r["suspects"]:
                print(f"    [可疑] {s['case_id']} r{s['repeat']} {s['source']} "
                      f"contain={s['containment']} 「{s['span']}」")
            for m in r["probe"]["missing"]:
                print(f"    [埋点缺失] {r['case_id']} r{r['repeat']} 「{m}」")

    print(f"\n共检查 {len(reports)} 个目录 | 可疑幻觉总数 "
          f"{sum(r['suspect_hallucinations'] for r in reports)} | "
          f"埋点缺失总数 {sum(r['probes_total'] - r['probes_hit'] for r in reports)}")
    out = EVAL_RESULTS_DIR / f"hallucination_report_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps({"generated_at": out.stem, "reports": reports},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"报告：{out}")


if __name__ == "__main__":
    main()
