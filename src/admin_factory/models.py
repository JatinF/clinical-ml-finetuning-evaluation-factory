"""Four scorers: classical, lexicon, frozen linear, and NumPy LoRA.

Hugging Face, PEFT, and PyTorch are not imported. The LoRA update is the
standard low-rank product scale * A @ B added to a frozen linear map.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from admin_factory.data import LABELS, ORIGINAL, Bundle, as_index
from admin_factory.features import WIDTH, hash_matrix

RANK = 4
ALPHA = 8.0
# 0.5 for 400 steps fits the 40-example adaptation set. A smaller step did not.
LORA_EPOCHS = 400
LORA_LR = 0.5


def _softmax(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


@dataclass
class ScoreRow:
    name: str
    indomain_precision: float
    indomain_recall: float
    indomain_f1: float
    indomain_ece: float
    drift_precision: float
    drift_recall: float
    drift_f1: float
    drift_ece: float
    latency_seconds: float
    cost_units: int

    def as_dict(self) -> dict[str, float | int | str]:
        return {
            "name": self.name,
            "indomain_precision": self.indomain_precision,
            "indomain_recall": self.indomain_recall,
            "indomain_f1": self.indomain_f1,
            "indomain_ece": self.indomain_ece,
            "drift_precision": self.drift_precision,
            "drift_recall": self.drift_recall,
            "drift_f1": self.drift_f1,
            "drift_ece": self.drift_ece,
            "latency_seconds": self.latency_seconds,
            "cost_units": self.cost_units,
            "price": "none",
        }


class ClassicalModel:
    name = "tfidf-logreg"
    cost_units = 1

    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        self.classifier = LogisticRegression(max_iter=500, random_state=11)

    def fit(self, texts: tuple[str, ...], labels: tuple[str, ...]) -> None:
        self.classifier.fit(self.vectorizer.fit_transform(list(texts)), list(labels))

    def predict_proba(self, texts: tuple[str, ...] | list[str]) -> NDArray[np.float64]:
        raw = self.classifier.predict_proba(self.vectorizer.transform(list(texts)))
        ordered = np.zeros((len(texts), len(LABELS)), dtype=np.float64)
        for column, label in enumerate(self.classifier.classes_):
            ordered[:, LABELS.index(str(label))] = raw[:, column]
        return ordered


class LexiconModel:
    name = "prompt-lexicon"
    cost_units = 1

    def fit(self, texts: tuple[str, ...], labels: tuple[str, ...]) -> None:
        del texts, labels

    def predict_proba(self, texts: tuple[str, ...] | list[str]) -> NDArray[np.float64]:
        scores = np.zeros((len(texts), len(LABELS)), dtype=np.float64)
        for row, text in enumerate(texts):
            for index, label in enumerate(LABELS):
                scores[row, index] = sum(phrase in text for phrase in ORIGINAL[label])
            if float(scores[row].sum()) == 0.0:
                scores[row] = 1.0
        totals = scores.sum(axis=1, keepdims=True)
        return scores / totals


class FrozenLinear:
    """Seed-generated linear classifier. fit() does not change W or b."""

    name = "frozen-linear"
    cost_units = 2

    def __init__(self, seed: int = 11) -> None:
        rng = np.random.default_rng(seed)
        self.weight = rng.normal(0.0, 0.1, size=(WIDTH, len(LABELS))).astype(np.float64)
        self.bias = rng.normal(0.0, 0.1, size=(len(LABELS),)).astype(np.float64)
        self.frozen_weight = self.weight.copy()
        self.frozen_bias = self.bias.copy()

    def fit(self, texts: tuple[str, ...], labels: tuple[str, ...]) -> None:
        del texts, labels

    def logits(self, texts: tuple[str, ...] | list[str]) -> NDArray[np.float64]:
        return hash_matrix(texts) @ self.weight + self.bias

    def predict_proba(self, texts: tuple[str, ...] | list[str]) -> NDArray[np.float64]:
        return _softmax(self.logits(texts))

    def still_frozen(self) -> bool:
        return bool(np.array_equal(self.weight, self.frozen_weight)) and bool(
            np.array_equal(self.bias, self.frozen_bias)
        )


class LoraAdapter:
    """Low-rank update on a frozen linear map. W and b stay fixed."""

    name = "numpy-lora"
    cost_units = 4

    def __init__(self, base: FrozenLinear, seed: int = 11) -> None:
        rng = np.random.default_rng(seed + 1)
        self.base = base
        self.scale = ALPHA / RANK
        self.factor_a = rng.normal(0.0, 0.02, size=(WIDTH, RANK)).astype(np.float64)
        self.factor_b = np.zeros((RANK, len(LABELS)), dtype=np.float64)
        self.initial_a = self.factor_a.copy()
        self.initial_b = self.factor_b.copy()

    def fit(self, texts: tuple[str, ...], labels: tuple[str, ...]) -> None:
        features = hash_matrix(texts)
        truth = as_index(labels)
        target = np.zeros((len(texts), len(LABELS)), dtype=np.float64)
        target[np.arange(len(texts)), truth] = 1.0
        for _epoch in range(LORA_EPOCHS):
            hidden = features @ self.factor_a
            logits = (
                features @ self.base.weight
                + self.scale * (hidden @ self.factor_b)
                + self.base.bias
            )
            probs = _softmax(logits)
            grad = (probs - target) / len(texts)
            grad_b = self.scale * (hidden.T @ grad)
            grad_hidden = self.scale * (grad @ self.factor_b.T)
            grad_a = features.T @ grad_hidden
            self.factor_b -= LORA_LR * grad_b
            self.factor_a -= LORA_LR * grad_a
        if not self.base.still_frozen():
            raise RuntimeError("LoRA updated a frozen weight")

    def predict_proba(self, texts: tuple[str, ...] | list[str]) -> NDArray[np.float64]:
        features = hash_matrix(texts)
        logits = (
            features @ self.base.weight
            + self.scale * (features @ self.factor_a @ self.factor_b)
            + self.base.bias
        )
        return _softmax(logits)

    def adapter_moved(self) -> bool:
        return (not np.allclose(self.factor_a, self.initial_a)) or (
            not np.allclose(self.factor_b, self.initial_b)
        )


def fit_all(bundle: Bundle) -> tuple[ClassicalModel, LexiconModel, FrozenLinear, LoraAdapter]:
    classical = ClassicalModel()
    classical.fit(bundle.train.texts, bundle.train.labels)
    lexicon = LexiconModel()
    lexicon.fit(bundle.train.texts, bundle.train.labels)
    frozen = FrozenLinear(bundle.seed)
    frozen.fit(bundle.train.texts, bundle.train.labels)
    adapter = LoraAdapter(frozen, bundle.seed)
    adapter.fit(bundle.adapt.texts, bundle.adapt.labels)
    return classical, lexicon, frozen, adapter
