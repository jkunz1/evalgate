"""The wrapper that sits between a caller and whatever model is being used.

    halted?  ->  redact  ->  model  ->  validate  ->  accept or send to a person

Models are just callables: text in, (label, confidence) out.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from .killswitch import KillSwitch
from .logs import get_logger
from .pii import redact

Model = Callable[[str], tuple[str, float]]

REVIEW = "needs_review"


@dataclass(frozen=True)
class Decision:
    status: str  # "accepted" or "needs_review"
    label: str | None
    confidence: float
    why: str = ""


class Guard:
    def __init__(
        self,
        model: Model,
        labels: Iterable[str],
        switch: KillSwitch,
        min_confidence: float = 0.0,
        max_chars: int = 8000,
        logger=None,
    ):
        self.model, self.labels, self.switch = model, frozenset(labels), switch
        self.min_confidence, self.max_chars = min_confidence, max_chars
        self.log = logger or get_logger()

    def __call__(self, text: str) -> Decision:
        self.switch.check()  # Halted propagates; a stopped system should be loud
        ref = hashlib.sha256(text.encode()).hexdigest()[:12]  # identify without quoting
        clean = redact(text)
        if not clean.text.strip():
            return self._review(ref, "empty input")
        if len(clean.text) > self.max_chars:
            # truncating would silently change what the model was asked
            return self._review(ref, "input too long")
        try:
            label, confidence = self.model(clean.text)
        except Exception as exc:
            # type only: client libraries love to echo the request in the message
            return self._review(ref, f"model error: {type(exc).__name__}")
        if label not in self.labels:
            return self._review(ref, "label outside allowed set")
        if not 0.0 <= confidence <= 1.0:  # also catches NaN
            return self._review(ref, "confidence out of range")
        if confidence < self.min_confidence:
            return self._review(ref, "low confidence", label, confidence)
        self.log.info("ref=%s accepted label=%s redactions=%s", ref, label, sum(clean.counts.values()))
        return Decision("accepted", label, confidence)

    def _review(self, ref: str, why: str, label: str | None = None, confidence: float = 0.0) -> Decision:
        self.log.warning("ref=%s needs_review reason=%s", ref, why)
        return Decision(REVIEW, label, confidence, why)
