"""Run a guarded model over labelled cases and compare two runs."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from .guard import Guard
from .stats import mcnemar_exact, wilson


def load_cases(path: Path) -> list[dict]:
    cases, seen = [], set()
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        case = json.loads(line)
        missing = {"id", "text", "label"} - case.keys()
        if missing:
            raise ValueError(f"{path}:{n} missing {sorted(missing)}")
        if case["id"] in seen:
            raise ValueError(f"{path}:{n} duplicate id {case['id']}")
        seen.add(case["id"])
        cases.append(case)
    return cases


def split(cases: list[dict], test_share: float = 0.3) -> tuple[list[dict], list[dict]]:
    """Stable train/test split by hashing the id, so adding cases never reshuffles old ones."""
    train, test = [], []
    for c in cases:
        bucket = int(hashlib.sha256(str(c["id"]).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        (test if bucket < test_share else train).append(c)
    return train, test


def evaluate(guard: Guard, cases: list[dict]) -> dict:
    results = {}
    for c in cases:
        d = guard(c["text"])
        results[str(c["id"])] = {"expected": c["label"], "got": d.label, "status": d.status, "why": d.why}

    auto = [r for r in results.values() if r["status"] == "accepted"]
    right = sum(r["got"] == r["expected"] for r in auto)
    per_label = {}
    for label in sorted(guard.labels):
        tp = sum(r["got"] == label and r["expected"] == label for r in auto)
        predicted = sum(r["got"] == label for r in auto)
        actual = sum(r["expected"] == label for r in results.values())
        per_label[label] = {
            "precision": round(tp / predicted, 4) if predicted else 0.0,
            "recall": round(tp / actual, 4) if actual else 0.0,
            "n": actual,
        }
    n = len(results)
    return {
        "cases": n,
        "accepted": len(auto),
        "coverage": round(len(auto) / n, 4) if n else 0.0,
        "correct": right,
        "accuracy_on_accepted": round(right / len(auto), 4) if auto else 0.0,
        "accuracy_ci95": [round(x, 4) for x in wilson(right, len(auto))],
        "review_reasons": dict(Counter(r["why"] for r in results.values() if r["why"])),
        "per_label": per_label,
        "results": results,
    }


def compare(base: dict, new: dict, max_recall_drop: float = 0.05, alpha: float = 0.05) -> tuple[bool, list[str]]:
    """Return (ok to ship, reasons). Both reports must cover the same cases.

    Sending a case to review is safe. Accepting a wrong answer is not. So the
    gate looks at *harmful* changes (cases that are now confidently wrong and
    weren't before), then at per-label recall so an average can't hide one
    category falling apart.
    """
    a, b = base["results"], new["results"]
    if a.keys() != b.keys():
        return False, ["reports cover different cases"]

    def wrong(r):
        return r["status"] == "accepted" and r["got"] != r["expected"]

    newly = sum(wrong(b[k]) and not wrong(a[k]) for k in a)
    fixed = sum(wrong(a[k]) and not wrong(b[k]) for k in a)
    problems = []
    if newly > fixed and mcnemar_exact(newly, fixed) < alpha:
        problems.append(f"more wrong answers accepted: {newly} new against {fixed} fixed")
    for label, old in base["per_label"].items():
        drop = old["recall"] - new["per_label"].get(label, {}).get("recall", 0.0)
        if drop > max_recall_drop:
            problems.append(f"{label} recall down {drop:.1%}")
    return not problems, problems
