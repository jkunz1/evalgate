import pytest

from evalgate.guard import REVIEW
from evalgate.killswitch import Halted, KillSwitch


def says(label, conf=0.9):
    return lambda text: (label, conf)


def test_accepts_a_good_answer(make_guard):
    d = make_guard(says("a"))("hello")
    assert (d.status, d.label) == ("accepted", "a")


def test_model_never_sees_identifiers(make_guard):
    seen = []
    guard = make_guard(lambda t: (seen.append(t), ("a", 1.0))[1])
    guard("my ssn is 219-09-9999")
    assert seen == ["my ssn is [SSN]"]
    assert "219-09" not in guard.buffer.getvalue()


@pytest.mark.parametrize(
    "model,why",
    [
        (says("zzz"), "label outside allowed set"),
        (says("a", 1.5), "confidence out of range"),
        (says("a", float("nan")), "confidence out of range"),
    ],
)
def test_bad_output_goes_to_review(make_guard, model, why):
    d = make_guard(model)("x")
    assert (d.status, d.why) == (REVIEW, why)


def test_low_confidence_keeps_the_suggestion_for_the_reviewer(make_guard):
    d = make_guard(says("b", 0.4), min_confidence=0.6)("x")
    assert (d.status, d.label, d.confidence) == (REVIEW, "b", 0.4)


def test_model_errors_do_not_echo_the_input(make_guard):
    def boom(text):
        raise ValueError(f"could not parse: {text}")

    guard = make_guard(boom)
    d = guard("secret words")
    assert d.why == "model error: ValueError"
    assert "secret words" not in guard.buffer.getvalue()


@pytest.mark.parametrize("text,why", [("   ", "empty input"), ("y" * 20, "input too long")])
def test_input_checks_skip_the_model(make_guard, text, why):
    called = []
    guard = make_guard(lambda t: called.append(t), max_chars=10)
    assert guard(text).why == why
    assert not called


def test_halted_means_no_model_call(make_guard):
    called = []
    off = KillSwitch(lambda: '{"enabled": false}')
    with pytest.raises(Halted):
        make_guard(lambda t: called.append(t), switch=off)("x")
    assert not called
