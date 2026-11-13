"""Record the study scores and a repeated latency sample. Does not contact a network."""

import json
import platform
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import sklearn

from admin_factory import __version__
from admin_factory.study import run_study


def _cim(query: str) -> dict[str, object]:
    completed = subprocess.run(
        ["powershell", "-NoProfile", "-Command", query],
        check=True,
        capture_output=True,
        text=True,
    )
    loaded = json.loads(completed.stdout)
    if not isinstance(loaded, dict):
        raise RuntimeError("CIM query did not return an object")
    return loaded


def hardware() -> dict[str, object]:
    cpu = _cim(
        "Get-CimInstance Win32_Processor | Select-Object -First 1 "
        "Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json -Compress"
    )
    memory = _cim(
        "Get-CimInstance Win32_OperatingSystem | Select-Object "
        "FreePhysicalMemory,TotalVisibleMemorySize | ConvertTo-Json -Compress"
    )
    return {
        "processor": cpu.get("Name"),
        "cores": cpu.get("NumberOfCores"),
        "logical_processors": cpu.get("NumberOfLogicalProcessors"),
        "free_physical_memory_kb": memory.get("FreePhysicalMemory"),
        "total_visible_memory_kb": memory.get("TotalVisibleMemorySize"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "system": platform.system(),
    }


def main() -> None:
    study = run_study()
    latency: dict[str, float] = {}
    for name, model in study.models.items():
        samples: list[float] = []
        texts = study.bundle.indomain.texts
        for _repeat in range(20):
            started = time.perf_counter()
            model.predict_proba(texts)
            samples.append(time.perf_counter() - started)
        samples.sort()
        latency[name] = statistics.median(samples)
    body = study.as_dict()
    body["version"] = __version__
    body["hardware"] = hardware()
    body["latency_seconds_p50_indomain_batch"] = latency
    body["latency_note"] = (
        "Median of 20 in-process calls on the 200-note in-domain batch. "
        "Not a network round trip. price is none."
    )
    body["docker"] = "not-run"
    body["kubectl"] = "not-run"
    body["hosted_training"] = "not-run"
    target = Path("benchmarks") / "latest.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
