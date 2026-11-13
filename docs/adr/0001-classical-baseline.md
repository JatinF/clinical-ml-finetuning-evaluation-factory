# ADR 0001 — Keep the classical model unless the rule clears a fine-tune

## Status

Accepted. The measured run did not clear the rule.

## Context

A fine-tune is a real cost in data, review, and operations even when the GPU library is absent. The primary task is routing notes that use the original phrases. Drift is a second slice, not a reason to ignore the primary slice.

## Decision

Recommend `numpy-lora` only if its in-domain macro-F1 beats `tfidf-logreg` by at least 0.02 and its drift macro-F1 is not worse by more than 0.02. Otherwise recommend `tfidf-logreg`.

The measured in-domain gain is negative. Drift improved. The rule still selects `tfidf-logreg`. The adapter can be shadowed later for the synonym slice. It is not promoted over the baseline in this study.

## Consequences

The README reports both the drift win and the rejection. A reader who wants the fine-tune has to change the rule in the open, not the narrative.
