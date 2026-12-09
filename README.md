# Clinical ML Training, Fine-Tuning, and Evaluation Factory

Self-directed comparison of four ways to route a synthetic administrative note: a scikit-learn baseline, a phrase lexicon, a frozen linear classifier, and a NumPy LoRA adapter on that frozen classifier. The labels are clerk-routing buckets. They are not diagnoses, coverage decisions, or treatment choices.

The question the code answers is whether the fine-tune should replace the simpler model. The rule was fixed before the scores were read. The scores then failed that rule, so the classical model stays.

![Four approaches and the adoption rule](docs/diagrams/comparison-flow.svg)

## Task

Dataset `SYN-DS-ADMIN-001`, seed 11, tenant `SYN-TENANT-LEDGERADMIN`, task `SYN-TASK-ADMIN-ROUTE`.

| Split | Notes | Wording |
| --- | ---: | --- |
| Train | 600 | Original phrases, 4% label noise |
| In-domain | 200 | Original phrases, clean labels |
| Drift | 200 | Synonym phrases that do not appear in train |
| Adapt | 40 | The same synonym phrases, used only to fit LoRA |

Labels: `missing_attachment`, `inactive_coverage`, `duplicate_submission`, `ready_for_review`.

The in-domain notes reuse the training phrases, so a linear text model can separate them. That is a property of this synthetic set. It is not a clinical benchmark. The drift notes share some words with the original phrases (`form`, `claim`, `ended`, `review`) and replace the rest. The 40 adaptation notes use the drift phrases, so a model that memorizes those phrases will look strong on drift and weak on the original wording.

## Models

| Name | What it is | Cost units |
| --- | --- | ---: |
| `tfidf-logreg` | `TfidfVectorizer` plus `LogisticRegression`, fit on the 600 notes | 1 |
| `prompt-lexicon` | Counts of the original phrases. No parameters move | 1 |
| `frozen-linear` | Hash bag-of-words, width 64, weights drawn from seed 11 and then frozen | 2 |
| `numpy-lora` | `scale * A @ B` added to the frozen map. Rank 4, alpha 8, scale 2. Full-batch SGD, learning rate 0.5, 400 steps, on the 40 adaptation notes | 4 |

`A` is 64 by 4 and starts random. `B` is 4 by 4 and starts at zero, so the adapter adds nothing on step 0. The frozen matrix and bias are copied and checked after training. PyTorch, PEFT, and Hugging Face are not installed and are not imported. The LoRA product is NumPy.

A smaller step (learning rate 0.1, 60 steps) left the predicted labels unchanged. The schedule above is the one that fits the 40-example adaptation set. It was not searched to beat the baseline.

## Adoption rule

Adopt `numpy-lora` only when its in-domain macro-F1 exceeds `tfidf-logreg` by at least 0.02 and its drift macro-F1 is not worse by more than 0.02. Otherwise recommend `tfidf-logreg`.

## Measured comparison

From `benchmarks/latest.json`, produced by `scripts/benchmark.py` on this workstation. Hardware in that file: 11th Gen Intel(R) Core(TM) i7-1185G7 @ 3.00GHz, 4 cores, 8 logical processors, Python 3.12.10, NumPy 2.5.4, scikit-learn 1.9.1. Free physical memory at that read was 9525100 KB of 32916868 KB.

| Model | In-domain F1 | Drift F1 | In-domain ECE | Drift ECE |
| --- | ---: | ---: | ---: | ---: |
| tfidf-logreg | 1.0 | 0.5827425387941951 | 0.022852537331255807 | 0.1861107719958032 |
| prompt-lexicon | 1.0 | 0.1 | 0.0 | 0.0 |
| frozen-linear | 0.2033908908908909 | 0.1491725768321513 | 0.025391381534254413 | 0.023637561819715634 |
| numpy-lora | 0.4260505197216705 | 0.9900475341651813 | 0.35185551292939055 | 0.021589235881717336 |

In-domain gain of LoRA versus the classical model: `-0.5739494802783295`. Drift delta: `0.4073049953709862`. Margin: `0.02`. `adopt_finetune` is false. Recommended model: `tfidf-logreg`.

What that means: the classical model is perfect on the original wording and falls to about 0.58 macro-F1 when the phrases change. The lexicon is perfect on the original phrases and collapses on drift because it requires the whole phrase. The frozen map is near the weak end of the four-class range. LoRA, trained only on the synonym notes, reaches about 0.99 on drift and about 0.43 on the original wording. It learns the new slice. It does not replace the model that already solves the primary slice. A later experiment could shadow the adapter on drifted traffic. This one does not promote it over the baseline.

Latency is the median of 20 in-process calls on the 200-note in-domain batch:

| Model | Median seconds |
| --- | ---: |
| tfidf-logreg | 0.0018602499985718168 |
| prompt-lexicon | 0.0007802499967510812 |
| frozen-linear | 0.0013776999985566363 |
| numpy-lora | 0.0012426499961293302 |

`price` is `none`. Cost units in the table above are configuration, not dollars.

## Registry

`SYN-USER-VET` (`lab-vet`) can promote. `SYN-USER-KEL` (`lab-kel`) can train and cannot promote. Shadow is allowed for a weak model. Canary and active require in-domain F1 of at least 0.5 and no regression against the current active model. Rollback restores the retired active model. Canary traffic is `zlib.crc32(case_id) % 10 == 0`.

`POST /api/v1/infer` returns a label, a notice `ADMINISTRATIVE_ROUTE_DRAFT`, and `coverage_decision: false`. It does not call an EHR.

## Run it

```text
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m admin_factory demo
.venv\Scripts\python.exe -m admin_factory train
```

`train` rewrites `benchmarks/comparison.json` with the study body. The hardware sample and the repeated latency live in `benchmarks/latest.json`.

## Layout

| Path | Role |
| --- | --- |
| `src/admin_factory` | Data, models, adoption rule, registry, API |
| `tests/test_factory.py` | The rule on constructed scores, frozen weights, and the HTTP path |
| `benchmarks/latest.json` | The measurement quoted above |
| `docs/adr` | Why the classical model stays, and why LoRA is NumPy |

## Limitations

Deployment decision: **NO-GO**.

The in-domain F1 of 1.0 is the synthetic phrase design, not a claim about clinical text. Drift F1 for LoRA is high because the adaptation notes and the drift notes share phrases. The adoption rule still refuses the swap, because the primary slice gets worse.

Docker and kubectl were not used here. The image proof is the GitHub Actions `docker-build` job, which builds the image and runs `docker compose config` without starting the stack. PyTorch was not installed. No hosted training job ran. MLflow uses a SQLite URI when a test or caller passes one. The database file is gitignored.

On commit `ae50190`, GitHub Actions run [43381220366](https://github.com/JatinF/clinical-ml-finetuning-evaluation-factory/actions/runs/43381220366) succeeded. The jobs were test (check run 131739176384) and docker-build (check run 131739175985). Security run [43381220215](https://github.com/JatinF/clinical-ml-finetuning-evaluation-factory/actions/runs/43381220215) succeeded. The scan job was check run 131739175574. Annotation lists for those three check runs returned `[]`.

This repository was written in a Grok Build session. See [docs/ai-sdlc.md](docs/ai-sdlc.md).

### To reach GO

Each item is a gate this repository has not passed yet. Tick it only with a recorded run.

- [ ] Evaluate on text that does not share phrases with the training notes.
- [ ] Install PyTorch and run the LoRA comparison on a real training job.
- [ ] Start the stack with docker compose and on a Kubernetes cluster, not just a config check.
- [ ] Keep the adoption rule: the swap only happens when the primary slice does not get worse.

## License

MIT. Copyright 2026 Jatinder Singh.
