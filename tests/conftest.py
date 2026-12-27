import io

import pytest

from evalgate.guard import Guard
from evalgate.killswitch import KillSwitch
from evalgate.logs import get_logger

ON = KillSwitch(lambda: '{"enabled": true}')


@pytest.fixture
def make_guard():
    def make(model, labels=("a", "b"), switch=ON, **kw):
        buf = io.StringIO()
        guard = Guard(model, labels, switch, logger=get_logger("guard-test", stream=buf), **kw)
        guard.buffer = buf
        return guard

    return make
