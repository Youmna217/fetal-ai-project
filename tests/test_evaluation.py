"""Tests for the tensor metrics. Authors: Youmna Chalak, Miryam Harajly"""
import math

import torch

from prenatal_ai.evaluation import Evaluator


def test_confusion_matrix_by_hand():
    y_true = torch.tensor([0, 0, 1, 1, 1])
    y_pred = torch.tensor([0, 1, 1, 1, 0])
    cm = Evaluator.confusion_matrix(y_true, y_pred, n_classes=2)
    assert cm.tolist() == [[1, 1], [1, 2]]


def test_balanced_accuracy_always_negative_is_half():
    # 95 negatives, 5 positives, the model always says "negative"
    y_true = torch.tensor([0] * 95 + [1] * 5)
    y_pred = torch.zeros(100, dtype=torch.long)
    cm = Evaluator.confusion_matrix(y_true, y_pred, n_classes=2)
    assert math.isclose(Evaluator.balanced_accuracy(cm), 0.5)


def test_auc_perfect_reversed_and_ties():
    y = torch.tensor([0, 0, 1, 1])
    assert Evaluator.auc(y, torch.tensor([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert Evaluator.auc(y, torch.tensor([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert Evaluator.auc(y, torch.tensor([0.5, 0.5, 0.5, 0.5])) == 0.5


def test_evaluate_returns_all_metrics():
    y = torch.tensor([0, 1, 0, 1])
    p = torch.tensor([0.2, 0.7, 0.6, 0.9])
    result = Evaluator().evaluate(y, p)
    assert set(result) == {"balanced_accuracy", "auc", "confidence", "confusion_matrix"}
    assert math.isclose(result["balanced_accuracy"], 0.75)
