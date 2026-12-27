import io
import logging

import pytest

from evalgate.killswitch import Halted, KillSwitch, file_source
from evalgate.logs import get_logger

SSN = "219-09-9999"


def _capture():
    buf = io.StringIO()
    return buf, get_logger("t", stream=buf)


def test_message_and_lazy_args_are_scrubbed():
    buf, log = _capture()
    log.info("customer %s wrote %s", SSN, {"email": "a@b.com"})
    assert SSN not in buf.getvalue() and "a@b.com" not in buf.getvalue()
    assert "[SSN]" in buf.getvalue()


def test_tracebacks_are_scrubbed():
    buf, log = _capture()
    try:
        raise KeyError(SSN)
    except KeyError:
        log.exception("lookup failed")
    assert "Traceback" in buf.getvalue()
    assert SSN not in buf.getvalue()


def test_does_not_propagate_to_root(caplog):
    _, log = _capture()
    with caplog.at_level(logging.INFO):
        log.info(SSN)
    assert SSN not in caplog.text


def _switch(tmp_path, body):
    p = tmp_path / "switch.json"
    if body is not None:
        p.write_text(body)
    return KillSwitch(file_source(str(p)))


def test_enabled_passes(tmp_path):
    _switch(tmp_path, '{"enabled": true}').check()


@pytest.mark.parametrize(
    "body",
    [None, "", "not json", "{}", '{"enabled": false}', '{"enabled": "true"}', '{"enabled": 1}', "[true]"],
)
def test_anything_else_halts(tmp_path, body):
    with pytest.raises(Halted):
        _switch(tmp_path, body).check()


def test_env_var_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("EVALGATE_HALT", "1")
    with pytest.raises(Halted, match="EVALGATE_HALT"):
        _switch(tmp_path, '{"enabled": true}').check()


def test_flipping_takes_effect_on_next_call(tmp_path):
    sw = _switch(tmp_path, '{"enabled": true}')
    sw.check()
    (tmp_path / "switch.json").write_text('{"enabled": false, "reason": "bad answers"}')
    assert sw.reason() == "bad answers"
