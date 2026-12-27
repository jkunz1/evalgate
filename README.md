# evalgate

Two questions come up every time someone wants to change a model or a prompt:
*is it safe to ship*, and *how do we turn it off if it isn't*. This is a small,
dependency-free harness that answers both for a text classifier.

```
input -> kill switch -> redact PII -> model -> validate output -> accept
                                                     \-> send to a person
```

Built with help from Instinct, an AI assistant.

## Run it

Python 3.10+.

```
python -m evalgate run --model keywords --out /tmp/kw.json
python -m evalgate run --model nb --min-confidence 0.7 --out /tmp/nb.json
python -m evalgate compare /tmp/kw.json /tmp/nb.json     # PASS; exit 1 means don't ship
```

To test an LLM, set `ANTHROPIC_API_KEY` and pass a model id as `--model`
(`--limit 50` keeps the bill small). No LLM scores are quoted here; the client is
tested against a fake transport only.

## The eval set

1,131 real Federal Register rulemaking abstracts from six financial regulators
(SEC, CFTC, FDIC, Federal Reserve, OCC, FinCEN). The task is "who published
this?", with the agency's name blanked out. Labels come from the Federal
Register's own metadata. `scripts/fetch_federal_register.py` rebuilds it.

327 held-out cases, split by hashing the document number:

| model | accepted | right, of accepted | 95% CI |
|---|---|---|---|
| keyword rules | 100% | 62.4% | 57.0 to 67.5 |
| naive Bayes | 100% | 88.4% | 84.5 to 91.4 |
| naive Bayes, confidence >= 0.5 | 95.1% | 91.6% | 88.0 to 94.2 |
| naive Bayes, confidence >= 0.7 | 87.2% | 96.1% | 93.2 to 97.8 |
| naive Bayes, confidence >= 0.9 | 79.8% | 96.9% | 94.1 to 98.4 |

The threshold is the real product decision: how much goes to a person, and what
error rate you accept on the rest.

## Design choices

**The kill switch fails closed.** It is read before every call. Missing file,
timeout, bad JSON, `"enabled": "true"` as a string: all of those halt. It can be
a local file or a URL, and `EVALGATE_HALT=1` overrides both.

**Redaction happens on the formatted log line**, not on `record.msg`, so lazy
`%s` arguments and tracebacks are covered. Model exceptions are logged by type
only, because HTTP libraries like to quote the request body.

**The model sees redacted text.** Identifiers have no bearing on the label, so
there is no reason to send them.

**The gate cares about wrong answers that get accepted.** It runs McNemar's exact
test on cases that changed between confidently wrong and not, so a one-case wobble
does not block a release, and checks recall per label so an average cannot hide one
category collapsing. Recall here is over the cases a run answered: sending one to a
person is not a miss. So that a model cannot pass by answering nothing, each label
also needs at least half its cases answered (`--min-coverage`).

## Limits

- The redactor is pattern based. It does not find names or street addresses, and
  it will miss identifiers written in words. It is one layer, not a privacy program.
- Agency names are masked but topic words are not, which is what a router would
  have to work with anyway. Agencies also reuse boilerplate between related
  rules, so the naive Bayes score is flattering compared with truly unseen topics.
- Single-label classification only.

## Tests

```
pip install pytest && pytest
```

Test identifiers are format-valid dummies (published test card numbers and the
like), not real people's data.
