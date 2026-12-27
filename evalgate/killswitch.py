"""Stop all model calls without a deploy.

The switch is read before *every* call, not once at startup, and it fails
closed: if we can't tell whether it's on, it's on.
"""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Callable


class Halted(RuntimeError):
    pass


def file_source(path: str) -> Callable[[], str]:
    def read() -> str:
        with open(path) as fh:
            return fh.read()

    return read


def url_source(url: str, timeout: float = 2.0) -> Callable[[], str]:
    """For a remote switch: any static JSON file someone can edit in a hurry."""

    def read() -> str:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.read().decode()

    return read


class KillSwitch:
    def __init__(self, read: Callable[[], str], env: str = "EVALGATE_HALT"):
        self._read, self._env = read, env

    def reason(self) -> str | None:
        """Why we're halted, or None if it is fine to proceed."""
        if os.environ.get(self._env):
            return f"{self._env} is set"
        try:
            state = json.loads(self._read())
            enabled = state["enabled"]
        except Exception as exc:  # anything at all: unreadable, bad JSON, timeout
            return f"switch unreadable ({type(exc).__name__})"
        if enabled is not True:  # "false", 1, null and friends all halt
            return str(state.get("reason") or "disabled")
        return None

    def check(self) -> None:
        why = self.reason()
        if why:
            raise Halted(why)
