"""Shadow, canary, and active stages. A lower F1 cannot replace the active model."""

import zlib
from typing import Any

CANARY_BUCKETS = 10
F1_FLOOR = 0.5


class RegistryError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class Registry:
    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}
        self.events: list[dict[str, Any]] = []

    def active(self) -> dict[str, Any] | None:
        for row in self.rows.values():
            if row.get("stage") == "active":
                return row
        return None

    def promote(self, name: str, f1: float, *, stage: str, actor: str) -> dict[str, Any]:
        if stage not in {"shadow", "canary", "active"}:
            raise RegistryError("bad_stage", "stage must be shadow, canary, or active")
        reasons: list[str] = []
        if stage in {"canary", "active"}:
            if f1 < F1_FLOOR:
                reasons.append("below_floor")
            current = self.active()
            if (
                current is not None
                and current.get("name") != name
                and f1 + 1e-9 < float(current["f1"])
            ):
                reasons.append("regression")
        if reasons:
            self.events.append(
                {"action": "promotion_rejected", "name": name, "actor": actor, "reasons": reasons}
            )
            current_stage = self.rows.get(name, {}).get("stage")
            return {"promoted": False, "reasons": reasons, "stage": current_stage}
        if stage == "active":
            current = self.active()
            if current is not None and current.get("name") != name:
                previous = dict(current)
                previous["stage"] = "retired"
                self.rows[str(previous["name"])] = previous
        payload = {"name": name, "stage": stage, "f1": f1, "actor": actor, "eligible": True}
        self.rows[name] = payload
        self.events.append({"action": "promoted", "name": name, "stage": stage, "actor": actor})
        return {"promoted": True, "reasons": [], "stage": stage}

    def rollback(self, actor: str) -> dict[str, Any]:
        active = self.active()
        retired = [row for row in self.rows.values() if row.get("stage") == "retired"]
        if active is None or not retired:
            raise RegistryError("nothing_to_roll_back", "no retired release to restore", 409)
        previous = retired[-1]
        current = dict(active)
        current["stage"] = "retired"
        restored = dict(previous)
        restored["stage"] = "active"
        self.rows[str(current["name"])] = current
        self.rows[str(restored["name"])] = restored
        self.events.append({"action": "rollback", "name": restored["name"], "actor": actor})
        return {"active": restored["name"]}

    def serve(self, case_id: str) -> str:
        active = self.active()
        if active is None:
            raise RegistryError("no_active_model", "no active model", 409)
        canaries = [row for row in self.rows.values() if row.get("stage") == "canary"]
        if canaries and zlib.crc32(case_id.encode("utf-8")) % CANARY_BUCKETS == 0:
            return str(canaries[-1]["name"])
        return str(active["name"])
