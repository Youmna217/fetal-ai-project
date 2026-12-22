"""
Authors: Youmna Chalak, Miryam Harajly

Unit tests for our tensor-based evaluation metrics.

We use simple examples with known expected results to verify
the correctness of our evaluation methods before applying
them to our real classification experiments.

We test the confusion matrix, balanced accuracy, AUC and
the completeness of our evaluation results.
"""

import math

import torch

from prenatal_ai.evaluation import Evaluator


# We verify our confusion matrix implementation by comparing
# its output with a result that we can calculate manually.

def test_confusion_matrix_by_hand():
    y_true = torch.tensor([0, 0, 1, 1, 1])
    y_pred = torch.tensor([0, 1, 1, 1, 0])
    cm = Evaluator.confusion_matrix(y_true, y_pred, n_classes=2)
    assert cm.tolist() == [[1, 1], [1, 2]]


# We test balanced accuracy on a highly imbalanced dataset.

def test_balanced_accuracy_always_negative_is_half():
    # We create 95 negative and 5 positive samples.
    # Our simulated model always predicts the negative class.
    # Despite having an ordinary accuracy of 95%, its balanced
    # accuracy should be 0.5 because it fails to identify
    # any positive samples.
    y_true = torch.tensor([0] * 95 + [1] * 5)
    y_pred = torch.zeros(100, dtype=torch.long)
    cm = Evaluator.confusion_matrix(y_true, y_pred, n_classes=2)
    assert math.isclose(Evaluator.balanced_accuracy(cm), 0.5)


# We verify our AUC implementation using three different cases:
# perfect ranking, completely reversed ranking and tied probabilities.

def test_auc_perfect_reversed_and_ties():
    y = torch.tensor([0, 0, 1, 1])

    # We expect an AUC of 1.0 when all positive samples
    # receive higher probabilities than all negative samples.
    assert Evaluator.auc(y, torch.tensor([0.1, 0.2, 0.8, 0.9])) == 1.0

    # We expect an AUC of 0.0 when the ranking is completely reversed.
    assert Evaluator.auc(y, torch.tensor([0.9, 0.8, 0.2, 0.1])) == 0.0

    # We expect an AUC of 0.5 when all predicted probabilities
    # are identical and the model cannot distinguish the two classes.
    assert Evaluator.auc(y, torch.tensor([0.5, 0.5, 0.5, 0.5])) == 0.5


# We verify that our Evaluator returns all the metrics required
# for our classification and robustness experiments.

def test_evaluate_returns_all_metrics():
    y = torch.tensor([0, 1, 0, 1])
    p = torch.tensor([0.2, 0.7, 0.6, 0.9])
    result = Evaluator().evaluate(y, p)

    # We check that all four expected evaluation metrics are returned.
    assert set(result) == {"balanced_accuracy", "auc", "confidence", "confusion_matrix"}

    # We compare the computed balanced accuracy with our
    # manually calculated expected value of 0.75.
    assert math.isclose(result["balanced_accuracy"], 0.75)
    

def test_sensitivity_specificity_by_hand():
    #2 non-standard: 1 right, 1 wrong / 2 standard: both right
    y_true = torch.tensor([0, 0, 1, 1])
    y_pred = torch.tensor([0, 1, 1, 1])
    cm = Evaluator.confusion_matrix(y_true, y_pred, n_classes=2)
    sensitivity, specificity = Evaluator.sensitivity_specificity(cm)

    assert sensitivity == 1.0
    assert specificity == 0.5