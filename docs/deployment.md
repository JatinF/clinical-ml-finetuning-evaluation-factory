# Deployment

![What ran on this workstation](diagrams/deployment.svg)

## Decision

NO-GO. Inference returns an administrative draft. It is not a coverage system and it is not cleared for a shared environment.

## Workstation path

- OS: Windows. Processor: 11th Gen Intel(R) Core(TM) i7-1185G7 @ 3.00GHz. 4 cores. 8 logical processors.
- At the benchmark CIM read, free physical memory was 9525100 KB and total visible memory was 32916868 KB.
- Python 3.12.10, NumPy 2.5.4, scikit-learn 1.9.1, all in `.venv`.
- Training is in-process. No GPU library is installed.
- Commands that ran: `python -m pytest`, `ruff check`, `mypy`, `scripts/benchmark.py`, `scripts/export_openapi.py`.

Docker and kubectl were not used. `deploy/k8s/factory.yaml` is marked `applied: false`. The Dockerfile uses `python:3.12-slim`, user id 10001, and `python -m admin_factory serve`. `docker-compose.yml` was not started.

## GitHub Actions

`.github/workflows/ci.yml` on `ubuntu-24.04` runs ruff, mypy, pytest, then a `docker-build` job that builds the image and runs `docker compose config` without starting it.

`.github/workflows/security.yml` runs `scripts/reject_private_keys.py`.

Actions run ids are not in the first commit. They are recorded after the jobs finish.
