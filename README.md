# AI 面试陪练

有人设、会追问、能自主收尾的 AI 面试官：5-8 轮动态模拟面试，逐轮从回答中提取可深挖点追击最弱处，结束后输出附原文引证的四维评分。核心亮点是**自建离线测评闭环**——把"改 Prompt 靠感觉"变成"数据驱动迭代、量化验收采纳"。

> 完整迭代过程与全部实测数据见 **[EVAL_REPORT.md](evals/EVAL_REPORT.md)**（15 轮回归、29 用例 90 断言、judge 重判 130 次、幻觉率回溯 14 目录）

## 核心亮点

- **动态轮次**：面试轮次不固定，模型自主判断收尾时机（`ready_to_close` 信号 + 中性收尾致辞，5 轮下限 / 8 轮上限兜底）——断言通过率单轮 +21pp
- **测评闭环**：标准集（20 用例 61 断言）回归 + 盲测集（9 用例 29 断言）正交防过拟合；断言通过率主线 65%→89%、扩展集峰值 82%
- **管线可信度**：judge 同文重判一致率 94%（130 次）、引文回溯 0 例真实幻觉、断言漂移治理到 0
- **守护指标**：迭代面试官时锁定候选人体验分带（5.2-5.9 硬门），防止 prompt 迭代误伤被练者

## 快速开始

```bash
pip install -r requirements.txt
copy .env.example .env      # 填入 LLM_API_KEY（DeepSeek / Qwen / 豆包 / GLM / OpenAI 均可）
```

- CLI 面试：`python -m app.cli`
- Web 界面：`uvicorn app.web:app`，浏览器访问 http://127.0.0.1:8000

## 评测闭环

```bash
python -m evals.run_eval --cases evals/cases/standard_set_v2.json   # 标准集回归
python -m evals.run_eval --cases evals/cases/blind_set_v2.json      # 盲测集（泛化验收）
python -m evals.judge_stability --result-dir data/eval_results/xxx  # judge 重判一致率
python -m evals.hallucination_check --all                           # 引文幻觉回溯
```

每轮回归落档 `data/eval_results/<时间戳>/`（完整对话 + 双方评分 + token 账目，不可变），报告中的所有数字均可回溯到对应存档。

## 目录结构

```
app/
  config.py       配置（.env）、轮次上下限、模型定价
  llm.py          OpenAI 兼容 client：chat / chat_json（JSON mode + 降级重试）/ usage 统计
  prompts.py      面试官人设（9 条行为规则 + 弱点优先级追问）、评分、候选人模拟
  models.py       Session / Turn / Report 数据模型（含收尾致辞）
  interviewer.py  面试流程编排：动态轮次状态机、自主收尾判定
  evaluator.py    四维度评分（逻辑结构 / 具体性 / 真实性 / 岗位匹配度）
  storage.py      会话与报告 JSON 落盘
  cli.py / web.py 两个入口
static/index.html 原生 JS 聊天页
evals/
  EVAL_REPORT.md  测评总结报告（主文档）
  cases/          评测用例（候选人画像 + 缺陷风格 + probe_targets 埋点 + expectations 断言）
  run_eval.py     批量评测入口
  interviewer_judge.py  LLM-as-judge（rubric + 断言逐条三态判定）
  judge_stability.py    judge 重判一致率
  hallucination_check.py 引文幻觉回溯校验
data/eval_results/ 15 轮回归全量存档（29 用例、judge 重判、幻觉校验输出）
```

## 迭代方式

Prompt 变更 → 标准集回归（断言逐条对比 + 守护分带内校验）→ 盲测集确认泛化 → 对照验收标准（80%±5pp 分层）决定采纳/回退。完整版本时间线与每轮改动依据见 [EVAL_REPORT.md](evals/EVAL_REPORT.md) 第 3 节。
