"""Adoption rule for the fine-tune versus the classical baseline.

A fine-tune is adopted only when its in-domain macro-F1 exceeds the classical
model by at least MARGIN and its drift macro-F1 is not worse by more than
MARGIN. Otherwise the classical model stays the recommendation. The rule does
not name a winner before the scores exist.
"""

from dataclasses import dataclass

from admin_factory.models import ScoreRow

MARGIN = 0.02
CLASSICAL = "tfidf-logreg"
ADAPTED = "numpy-lora"


@dataclass(frozen=True)
class Decision:
    recommended: str
    adopt_finetune: bool
    indomain_gain: float
    drift_delta: float
    margin: float
    reason: str

    def as_dict(self) -> dict[str, float | str | bool]:
        return {
            "recommended": self.recommended,
            "adopt_finetune": self.adopt_finetune,
            "indomain_gain": self.indomain_gain,
            "drift_delta": self.drift_delta,
            "margin": self.margin,
            "reason": self.reason,
        }


def choose(rows: dict[str, ScoreRow]) -> Decision:
    classical = rows[CLASSICAL]
    adapted = rows[ADAPTED]
    gain = adapted.indomain_f1 - classical.indomain_f1
    drift_delta = adapted.drift_f1 - classical.drift_f1
    adopt = gain >= MARGIN and drift_delta >= -MARGIN
    recommended = ADAPTED if adopt else CLASSICAL
    reason = (
        f"in-domain gain {gain:.4f} and drift delta {drift_delta:.4f} "
        f"against margin {MARGIN:.2f}"
    )
    return Decision(
        recommended=recommended,
        adopt_finetune=adopt,
        indomain_gain=gain,
        drift_delta=drift_delta,
        margin=MARGIN,
        reason=reason,
    )
