"""Precision, recall, F1, and expected calibration error."""

import numpy as np
from numpy.typing import NDArray


def macro_scores(
    truth: NDArray[np.int64], predicted: NDArray[np.int64], n_classes: int
) -> tuple[float, float, float]:
    precisions: list[float] = []
    recalls: list[float] = []
    f1_scores: list[float] = []
    for label in range(n_classes):
        true_pos = int(np.sum((predicted == label) & (truth == label)))
        false_pos = int(np.sum((predicted == label) & (truth != label)))
        false_neg = int(np.sum((predicted != label) & (truth == label)))
        precision = true_pos / (true_pos + false_pos) if true_pos + false_pos else 0.0
        recall = true_pos / (true_pos + false_neg) if true_pos + false_neg else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
    return (
        float(np.mean(precisions)),
        float(np.mean(recalls)),
        float(np.mean(f1_scores)),
    )


def expected_calibration_error(
    probabilities: NDArray[np.float64], truth: NDArray[np.int64], bins: int = 10
) -> float:
    confidence = probabilities.max(axis=1)
    predicted = probabilities.argmax(axis=1)
    correct = (predicted == truth).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(truth)
    error = 0.0
    for index in range(bins):
        lower = edges[index]
        upper = edges[index + 1]
        if index == bins - 1:
            mask = (confidence >= lower) & (confidence <= upper)
        else:
            mask = (confidence >= lower) & (confidence < upper)
        count = int(np.sum(mask))
        if count == 0:
            continue
        accuracy = float(correct[mask].mean())
        average = float(confidence[mask].mean())
        error += (count / total) * abs(accuracy - average)
    return float(error)
