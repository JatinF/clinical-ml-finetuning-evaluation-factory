# How this repository was written

This repository was written in a Grok Build session. It was not written in Claude Code.

The adoption rule in `decision.py` was written before the training scores were read. The first LoRA schedule, learning rate 0.1 for 60 steps, moved the adapter weights and did not change a predicted label. The schedule in the source, learning rate 0.5 for 400 steps, is the one that fits the 40 adaptation notes. It was not tuned to beat the classical model. The README quotes `benchmarks/latest.json` from the run that used that schedule.

PyTorch, PEFT, and Hugging Face were not part of the session. The deployment decision remains NO-GO.
