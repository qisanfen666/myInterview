"""会话与报告持久化：JSON 落盘到 data/sessions/、data/reports/、data/eval_results/。"""
import json
from pathlib import Path

from app.config import DATA_DIR
from app.models import Session

SESSIONS_DIR = DATA_DIR / "sessions"
REPORTS_DIR = DATA_DIR / "reports"
EVAL_RESULTS_DIR = DATA_DIR / "eval_results"


def _write(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def save_session(session: Session) -> Path:
    return _write(SESSIONS_DIR / f"{session.id}.json", session.model_dump())


def save_report(session: Session) -> Path:
    """单独归档报告，方便后续检索与测评闭环。"""
    data = session.model_dump(include={"id", "job", "status", "report", "usage"})
    return _write(REPORTS_DIR / f"{session.id}.json", data)


def load_session(session_id: str) -> Session:
    path = SESSIONS_DIR / f"{session_id}.json"
    return Session.model_validate_json(path.read_text(encoding="utf-8"))
