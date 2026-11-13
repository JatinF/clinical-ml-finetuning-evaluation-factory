# ADR 0002 — NumPy LoRA, not PEFT

## Status

Accepted.

## Context

The experience to demonstrate is the low-rank update: a frozen map, a product `A @ B`, a scale `alpha / r`, and gradients that do not write the frozen weights. Hugging Face and PEFT would download stacks this study does not need, and they were not run.

## Decision

Implement the update in NumPy on a seed-generated linear classifier. Assert after training that the frozen weight and bias are unchanged and that the factors moved. Use scikit-learn for the classical baseline so the comparison has a serious simple model, not a strawman.

The learning rate 0.5 and 400 steps are documented because a smaller schedule did not fit the 40 adaptation notes.

## Consequences

This is not a claim that PEFT was executed. It is a claim that the linear algebra of LoRA was executed and compared.
