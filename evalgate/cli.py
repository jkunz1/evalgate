from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from . import models, runner
from .guard import Guard
from .killswitch import Halted, KillSwitch, file_source, url_source
from .logs import get_logger

ROOT = Path(__file__).resolve().parent.parent


def build(args, train):
    labels = sorted({c["label"] for c in train})
    if args.model == "keywords":
        return models.keyword_model, labels
    if args.model == "nb":
        return models.NaiveBayes().fit(train), labels
    return models.anthropic_model(labels, args.model), labels


def cmd_run(args) -> int:
    train, test = runner.split(runner.load_cases(args.cases))
    model, labels = build(args, train)
    source = url_source(args.switch) if args.switch.startswith("http") else file_source(args.switch)
    log = get_logger()
    log.setLevel(logging.INFO if args.verbose else logging.ERROR)
    guard = Guard(model, labels, KillSwitch(source), min_confidence=args.min_confidence, logger=log)
    report = runner.evaluate(guard, test[: args.limit])
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + "\n")
    lo, hi = report["accuracy_ci95"]
    print(f"{args.model}: {report['cases']} cases, {report['coverage']:.1%} accepted, "
          f"{report['accuracy_on_accepted']:.1%} of those right (95% CI {lo:.1%} to {hi:.1%})")
    return 0


def cmd_compare(args) -> int:
    ok, problems = runner.compare(
        json.loads(args.base.read_text()),
        json.loads(args.new.read_text()),
        args.max_recall_drop,
        min_coverage=args.min_coverage,
    )
    print("PASS" if ok else "FAIL")
    for p in problems:
        print(f"  {p}")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="evalgate", description="Evaluate and gate a classifier.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", default="nb", help="nb, keywords, or an Anthropic model id")
    r.add_argument("--cases", type=Path, default=ROOT / "data/rulemakings.jsonl")
    r.add_argument("--switch", default=str(ROOT / "switch.json"), help="file path or URL")
    r.add_argument("--min-confidence", type=float, default=0.0)
    r.add_argument("--limit", type=int, help="only the first N test cases (API cost)")
    r.add_argument("--out", type=Path)
    r.add_argument("-v", "--verbose", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("base", type=Path)
    c.add_argument("new", type=Path)
    c.add_argument("--max-recall-drop", type=float, default=0.05)
    c.add_argument("--min-coverage", type=float, default=0.5, help="share of each label that must be answered")
    args = ap.parse_args(argv)
    try:
        return cmd_run(args) if args.cmd == "run" else cmd_compare(args)
    except Halted as exc:
        print(f"evalgate: halted: {exc}", file=sys.stderr)
        return 3
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"evalgate: {exc}", file=sys.stderr)
        return 2
