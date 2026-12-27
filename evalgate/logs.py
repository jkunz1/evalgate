"""Logging that can't leak what the redactor can see."""

from __future__ import annotations

import logging
import traceback

from .pii import redact


class RedactingFormatter(logging.Formatter):
    """Redact the *finished* line.

    A logging.Filter on record.msg is the usual approach and it misses the two
    places data actually leaks from: lazy %-args and exception tracebacks.
    Formatting first and scrubbing the result covers both.
    """

    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record)).text

    def formatException(self, ei) -> str:
        return redact("".join(traceback.format_exception(*ei))).text


def get_logger(name: str = "evalgate", stream=None) -> logging.Logger:
    log = logging.getLogger(name)
    log.handlers.clear()
    handler = logging.StreamHandler(stream)
    # no timestamp digits in the message body for the redactor to chew on
    handler.setFormatter(RedactingFormatter("%(levelname)s %(name)s %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False  # a root handler would print the unredacted record
    return log
