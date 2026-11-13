# Promotion rejected

## Symptom

Active or canary promotion returns `promoted: false`.

## Reasons

| Reason | Meaning |
| --- | --- |
| `below_floor` | In-domain macro-F1 is under 0.5 |
| `regression` | In-domain macro-F1 is below the active model |

Shadow does not use those reasons. A weak model can be recorded as shadow and still must not serve.

## Action

Read `benchmarks/latest.json` before changing the floor. The measured LoRA in-domain F1 is below the classical model, so an active promotion of `numpy-lora` after `tfidf-logreg` is a regression and should stay rejected.
