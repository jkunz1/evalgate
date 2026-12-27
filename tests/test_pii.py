# Identifiers below are format-valid test values (the 4111 and 5555 cards are
# the payment networks' published test numbers), not anyone's real data.
import pytest

from evalgate.pii import aba_ok, luhn_ok, redact


@pytest.mark.parametrize(
    "raw,kind",
    [
        ("SSN 219-09-9999 on file", "SSN"),
        ("ssn: 219 09 9999", "SSN"),
        ("card 4111 1111 1111 1111 declined", "CARD"),
        ("5555-5555-5555-4444", "CARD"),
        ("mail jane.doe+x@example.co.uk today", "EMAIL"),
        ("call (212) 555-0147", "PHONE"),
        ("call +1 212-555-0147 now", "PHONE"),
        ("routing 021000021", "ROUTING"),
        ("acct 00123456789", "ACCOUNT"),
        ("unformatted ssn 219099999", "ACCOUNT"),
    ],
)
def test_masks(raw, kind):
    out = redact(raw)
    assert f"[{kind}]" in out.text
    assert out.counts == {kind: 1}


@pytest.mark.parametrize(
    "safe",
    [
        "amount was $12500.00",
        "balance 1,234,567.89",
        "see 12 CFR 1026.13",
        "release 34-99281 dated 2024-01-05",
        "SSN 000-12-3456 is never issued",
        "666-12-3456",
        "ref 12345",
        "document 2026-26206",
    ],
)
def test_leaves_alone(safe):
    assert redact(safe).text == safe


def test_counts_repeats():
    assert redact("219-09-9999 and 219-09-9999").counts == {"SSN": 2}


def test_checksums():
    assert luhn_ok("4111111111111111") and not luhn_ok("4111111111111112")
    assert aba_ok("011000015") and not aba_ok("011000016")
