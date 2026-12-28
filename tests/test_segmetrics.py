import math

import numpy as np
import pytest

import segmetrics as sm


def box(x0, x1, y0=0, y1=10, shape=(10, 20)):
    mask = np.zeros(shape, dtype=np.uint8)
    mask[y0:y1, x0:x1] = 1
    return mask


def test_iou():
    assert sm.iou(box(0, 10), box(0, 10)) == 1
    assert sm.iou(box(0, 10), box(10, 20)) == 0
    assert sm.iou(box(0, 10), box(5, 15)) == pytest.approx(50 / 150)
    assert sm.iou(box(0, 0), box(0, 0)) == 1


def test_non_binary_masks_are_foreground():
    assert sm.iou(box(0, 10) * 255, box(0, 10)) == 1


def test_ciou_weights_large_objects_more_than_giou():
    preds = [box(0, 20), box(0, 1, 0, 1)]
    targets = [box(0, 20), box(5, 6, 0, 1)]
    assert sm.giou(preds, targets) == pytest.approx(0.5)
    assert sm.ciou(preds, targets) == pytest.approx(200 / 202)


def test_answer_guided_iou():
    preds = [box(0, 10), box(0, 10)]
    targets = [box(0, 10), box(10, 20)]
    assert sm.answer_guided_iou(preds, targets, [True, False]) == {
        "answer_accuracy": 0.5,
        "correct": 1.0,
        "incorrect": 0.0,
    }
    assert math.isnan(sm.answer_guided_iou(preds, targets, [True, True])["incorrect"])


def test_step_consistency():
    assert sm.step_consistency(["left_of", "largest"], ["left_of", "smallest"]) == 0.5


@pytest.mark.parametrize(
    "pred, name, other, expected",
    [
        (box(0, 5), "left_of", box(10, 15), 1),
        (box(10, 15), "left_of", box(0, 5), 0),
        (box(10, 15), "right_of", box(0, 5), 1),
        (box(0, 10), "largest", box(12, 15), 1),
        (box(12, 15), "largest", box(0, 10), 0),
        (box(0, 5), "not_touching", box(6, 10), 1),
        (box(0, 5), "not_touching", box(5, 10), 0),
        (box(0, 5, 0, 5), "not_touching", box(5, 10, 5, 10), 0),
        (box(0, 0), "not_touching", box(5, 10), 0),
    ],
)
def test_constraints(pred, name, other, expected):
    assert sm.constraint_satisfaction_rate([(pred, name, [other])]) == expected


def test_invalid_input():
    with pytest.raises(ValueError, match="shapes differ"):
        sm.iou(np.ones((2, 2)), np.ones((3, 3)))
    with pytest.raises(ValueError, match="2D"):
        sm.iou(np.ones(4), np.ones(4))
    with pytest.raises(ValueError, match="different lengths"):
        sm.giou([box(0, 1)], [])
    with pytest.raises(ValueError, match="empty"):
        sm.ciou([], [])
    with pytest.raises(ValueError, match="unknown constraint"):
        sm.constraint_satisfaction_rate([(box(0, 1), "above", [box(2, 3)])])
