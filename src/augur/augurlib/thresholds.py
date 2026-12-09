"""Measured thresholds, each bound to what earned it: the backend, the model and the question
as written. `calibrate --write` records one; `ask` attaches the record that matches its own
backend, model and question to its reply, so a caller reading a threshold from the reply
gets none after a backend, model or wording change instead of one measured on something
else. Reading informs and never blocks: a missing or unreadable file reads as no record.
"""
import hashlib
import json
import time
from typing import Dict, List

import _fsio

from . import errors
from . import fsio
from . import paths

LOCK_WAIT = 10


def path():
    return paths.home() / "thresholds.json"


def question_print(question: dict) -> str:
    """The question as written: type, instructions and criteria, so a reworded question no
    longer matches the threshold its old wording earned, and any other key a caller adds
    (a name, a note) leaves the match alone."""
    asked = {k: question.get(k) for k in ("type", "instructions", "criteria")}
    return hashlib.sha256(json.dumps(asked, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _load() -> List[dict]:
    try:
        data = json.loads(path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    rows = data.get("thresholds") if isinstance(data, dict) else None
    return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []


def record(backend: str, model: str, questions: Dict[str, dict], found: Dict[str, dict], items: str) -> List[str]:
    """Store each question's measured cut in `found` for this backend and model, replacing an
    earlier record of the same question as written. -> the questions recorded."""
    lock = path().with_name("thresholds.json.lock")
    with _fsio.lock_file(lock, LOCK_WAIT, lambda: errors.AugurUnavailable(
            f"{lock} is held by another augur for over {LOCK_WAIT}s; if none is running, remove it")):
        rows = _load()
        done = []
        for q, rec in found.items():
            fp = question_print(questions[q])
            rows = [r for r in rows if (r.get("backend"), r.get("model"), r.get("fingerprint")) != (backend, model, fp)]
            rows.append({"backend": backend, "model": model, "question": q, "fingerprint": fp, "items": items,
                         "measured": time.strftime("%Y-%m-%d"), **rec})
            done.append(q)
        fsio.write_json(path(), {"thresholds": rows})
    return done


def lookup(backend: str, model: str, questions: Dict[str, dict]) -> Dict[str, dict]:
    """{question: its record} for each question asked whose backend, model and wording match one."""
    rows = {r.get("fingerprint"): r for r in _load() if (r.get("backend"), r.get("model")) == (backend, model)}
    if not rows:
        return {}
    out = {}
    for q, spec in questions.items():
        r = rows.get(question_print(spec))
        if r is not None:
            out[q] = {k: v for k, v in r.items() if k not in ("backend", "model", "question", "fingerprint")}
    return out
