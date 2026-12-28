"""Metrics for language-guided segmentation.

Implements the mask metrics from Section 10.1 and the complementary reasoning
indicators from Appendix B of "From Words to Pixels: A Comprehensive Survey on
Large Language Models in Visual Segmentation" (ACL 2026).

Masks are 2D arrays; any non-zero value counts as foreground. The only
dependency is NumPy.
"""

from __future__ import annotations

from typing import Callable, Dict, Sequence, Tuple

import numpy as np

__all__ = [
    "iou",
    "giou",
    "ciou",
    "answer_guided_iou",
    "step_consistency",
    "constraint_satisfaction_rate",
    "CONSTRAINTS",
]


def _as_mask(mask) -> np.ndarray:
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError(f"expected a 2D mask, got shape {array.shape}")
    return array.astype(bool)


def _areas(pred, target) -> Tuple[int, int]:
    pred, target = _as_mask(pred), _as_mask(target)
    if pred.shape != target.shape:
        raise ValueError(f"mask shapes differ: {pred.shape} and {target.shape}")
    return int((pred & target).sum()), int((pred | target).sum())


def _check_lengths(*sequences: Sequence) -> None:
    lengths = {len(s) for s in sequences}
    if len(lengths) != 1:
        raise ValueError(f"inputs have different lengths: {sorted(lengths)}")
    if lengths == {0}:
        raise ValueError("inputs are empty")


def iou(pred, target) -> float:
    """Intersection over union. Two empty masks agree, so they score 1."""
    intersection, union = _areas(pred, target)
    return 1.0 if union == 0 else intersection / union


def giou(preds: Sequence, targets: Sequence) -> float:
    """gIoU as used on ReasonSeg: the mean of the per-sample IoUs.

    This is not the "generalized IoU" loss for bounding boxes.
    """
    _check_lengths(preds, targets)
    return float(np.mean([iou(p, t) for p, t in zip(preds, targets)]))


def ciou(preds: Sequence, targets: Sequence) -> float:
    """cIoU (also oIoU): total intersection over total union.

    Large objects dominate this score, so report it together with gIoU.
    """
    _check_lengths(preds, targets)
    pairs = [_areas(p, t) for p, t in zip(preds, targets)]
    union = sum(u for _, u in pairs)
    return 1.0 if union == 0 else sum(i for i, _ in pairs) / union


def answer_guided_iou(
    preds: Sequence, targets: Sequence, answer_correct: Sequence[bool]
) -> Dict[str, float]:
    """Split gIoU by whether the intermediate textual answer was correct.

    A low ``correct`` score points to mask decoding errors, and a low
    ``answer_accuracy`` points to language reasoning errors. A group with no
    samples is reported as NaN.
    """
    _check_lengths(preds, targets, answer_correct)
    scores = np.array([iou(p, t) for p, t in zip(preds, targets)])
    correct = np.asarray(answer_correct, dtype=bool)
    return {
        "answer_accuracy": float(correct.mean()),
        "correct": float(scores[correct].mean()) if correct.any() else float("nan"),
        "incorrect": float(scores[~correct].mean()) if (~correct).any() else float("nan"),
    }


def step_consistency(claimed: Sequence, measured: Sequence) -> float:
    """Share of reasoning statements that match what is measured on the masks.

    Each entry is one statement, for example a claimed relation ("left_of") and
    the relation measured from the predicted masks.
    """
    _check_lengths(claimed, measured)
    return sum(c == m for c, m in zip(claimed, measured)) / len(claimed)


def _centroid_x(mask: np.ndarray) -> float:
    return float(np.nonzero(mask)[1].mean())


def _left_of(pred: np.ndarray, others: Sequence[np.ndarray]) -> bool:
    return all(_centroid_x(pred) < _centroid_x(o) for o in others)


def _right_of(pred: np.ndarray, others: Sequence[np.ndarray]) -> bool:
    return all(_centroid_x(pred) > _centroid_x(o) for o in others)


def _largest(pred: np.ndarray, others: Sequence[np.ndarray]) -> bool:
    return all(pred.sum() > o.sum() for o in others)


def _not_touching(pred: np.ndarray, others: Sequence[np.ndarray]) -> bool:
    # Grow the prediction by one pixel in all eight directions.
    padded = np.pad(pred, 1)
    grown = np.zeros_like(pred)
    height, width = pred.shape
    for dy in range(3):
        for dx in range(3):
            grown |= padded[dy : dy + height, dx : dx + width]
    return not any((grown & o).any() for o in others)


CONSTRAINTS: Dict[str, Callable[[np.ndarray, Sequence[np.ndarray]], bool]] = {
    "left_of": _left_of,
    "right_of": _right_of,
    "largest": _largest,
    "not_touching": _not_touching,
}


def constraint_satisfaction_rate(
    samples: Sequence[Tuple[object, str, Sequence]]
) -> float:
    """Share of prompts whose boolean constraint holds for the predicted mask.

    Each sample is ``(pred, constraint, others)``: ``constraint`` is a key of
    ``CONSTRAINTS`` and ``others`` holds the masks the prediction is compared
    with. An empty prediction never satisfies a constraint.
    """
    _check_lengths(samples)
    satisfied = 0
    for pred, name, others in samples:
        if name not in CONSTRAINTS:
            raise ValueError(f"unknown constraint {name!r}; choose from {sorted(CONSTRAINTS)}")
        pred = _as_mask(pred)
        others = [_as_mask(o) for o in others]
        if not others:
            raise ValueError("a constraint needs at least one mask to compare with")
        if any(o.shape != pred.shape for o in others):
            raise ValueError("all masks in a sample must have the same shape")
        if not all(o.any() for o in others):
            raise ValueError("comparison masks must not be empty")
        satisfied += bool(pred.any()) and bool(CONSTRAINTS[name](pred, others))
    return satisfied / len(samples)
