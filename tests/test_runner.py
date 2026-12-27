import json
from pathlib import Path

import pytest

from evalgate import runner
from evalgate.cli import main
from evalgate.stats import mcnemar_exact, wilson

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/rulemakings.jsonl"


def test_wilson_interval():
    lo, hi = wilson(90, 100)
    assert (round(lo, 3), round(hi, 3)) == (0.826, 0.945)
    assert wilson(0, 0) == (0.0, 1.0)
    assert wilson(10, 10)[1] == 1.0


def test_mcnemar():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 10) == pytest.approx(2 / 1024)


def test_split_is_stable_when_cases_are_added():
    cases = runner.load_cases(DATA)
    _, before = runner.split(cases[:500])
    _, after = runner.split(cases)
    assert {c["id"] for c in before} <= {c["id"] for c in after}
    assert 0.25 < len(after) / len(cases) < 0.35


def test_committed_data_does_not_name_the_agency():
    for c in runner.load_cases(DATA):
        assert "Securities and Exchange Commission" not in c["text"]
        assert "FDIC" not in c["text"].split()


def test_no_train_test_overlap_of_identical_text():
    train, test = runner.split(runner.load_cases(DATA))
    assert not {c["text"] for c in train} & {c["text"] for c in test}


@pytest.mark.parametrize(
    "body,msg",
    [
        ('{"id": 1, "text": "x"}', "missing"),
        ('{"id":1,"text":"x","label":"a"}\n{"id":1,"text":"y","label":"a"}', "duplicate"),
    ],
)
def test_bad_case_files(tmp_path, body, msg):
    p = tmp_path / "c.jsonl"
    p.write_text(body)
    with pytest.raises(ValueError, match=msg):
        runner.load_cases(p)


def _report(rows):
    results = {str(i): {"expected": "a", "got": got, "status": status} for i, (got, status) in enumerate(rows)}
    return {"results": results}


RIGHT, WRONG, HELD = ("a", "accepted"), ("b", "accepted"), (None, "needs_review")


def test_gate_fails_on_new_wrong_answers():
    ok, why = runner.compare(_report([RIGHT] * 20), _report([WRONG] * 8 + [RIGHT] * 12))
    assert not ok
    assert any("wrong answers" in w for w in why) and any("recall" in w for w in why)


def test_gate_tolerates_noise():
    base = _report([RIGHT] * 99 + [WRONG])
    new = _report([WRONG] * 2 + [RIGHT] * 98)
    assert runner.compare(base, new) == (True, [])


def test_holding_cases_for_review_is_not_counted_as_a_miss():
    assert runner.compare(_report([RIGHT] * 20), _report([HELD] * 8 + [RIGHT] * 12)) == (True, [])


def test_answering_almost_nothing_does_not_pass():
    ok, why = runner.compare(_report([RIGHT] * 20), _report([HELD] * 19 + [RIGHT]))
    assert not ok and why == ["a: only 5% answered, the rest sent to review"]
    assert runner.compare(_report([RIGHT] * 20), _report([HELD] * 20))[0] is False


def test_readme_example_passes(tmp_path):
    kw, nb = str(tmp_path / "kw.json"), str(tmp_path / "nb.json")
    assert main(["run", "--model", "keywords", "--out", kw]) == 0
    assert main(["run", "--model", "nb", "--min-confidence", "0.7", "--out", nb]) == 0
    assert main(["compare", kw, nb]) == 0


def test_gate_rejects_mismatched_cases():
    assert runner.compare(_report([RIGHT]), _report([RIGHT] * 2))[0] is False


def test_committed_baseline_reproduces(tmp_path):
    out = tmp_path / "nb.json"
    assert main(["run", "--model", "nb", "--out", str(out)]) == 0
    assert json.loads(out.read_text()) == json.loads((ROOT / "baselines/nb.json").read_text())


def test_cli_gate_exit_codes(capsys):
    nb, kw = str(ROOT / "baselines/nb.json"), str(ROOT / "baselines/keywords.json")
    assert main(["compare", kw, nb]) == 0
    assert main(["compare", nb, kw]) == 1
    assert "recall down" in capsys.readouterr().out


def test_cli_halts_with_its_own_exit_code(tmp_path):
    sw = tmp_path / "s.json"
    sw.write_text('{"enabled": false}')
    assert main(["run", "--switch", str(sw)]) == 3
