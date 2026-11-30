"""
Evaluation with tensor operations only (no Python loops over samples).

Authors: Youmna Chalak, Miryam Harajly
Written with the help of a generative AI assistant (declared in the README).

Metrics used in the project (fixed before training, see the proposal):
- balanced accuracy, for both tasks
- AUC, for the trisomy task
- confidence: mean probability of the predicted class (clean vs degraded data)
"""
import torch


class Evaluator:
    """Computes the project metrics for a binary classifier from tensors."""

    def __init__(self, threshold=0.5):
        self.__threshold = threshold

    def evaluate(self, y_true, prob_positive):
        """y_true:        (N,) int64, 0 or 1
        prob_positive: (N,) float32, predicted probability of class 1
        Returns a dict of Python numbers (easy to store in a results list / JSON)."""
        assert y_true.ndim == 1 and prob_positive.shape == y_true.shape, (y_true.shape, prob_positive.shape)
        y_pred = (prob_positive >= self.__threshold).long()                      # (N,)
        cm = self.confusion_matrix(y_true, y_pred, n_classes=2)                  # (2, 2)
        return {
            "balanced_accuracy": self.balanced_accuracy(cm),
            "auc": self.auc(y_true, prob_positive),
            "confidence": self.confidence(prob_positive),
            "confusion_matrix": cm.tolist(),
        }

    def get_threshold(self):
        return self.__threshold

    # The three methods below do not use self: they are static so the tests
    # (and the experiment code) can call them directly.
    @staticmethod
    def confusion_matrix(y_true, y_pred, n_classes):
        """Row = true class, column = predicted class.
        Trick: the pair (true, pred) becomes one number true * K + pred,
        and bincount counts how often each number appears."""
        idx = y_true * n_classes + y_pred                                         # (N,)
        counts = torch.bincount(idx, minlength=n_classes * n_classes)             # (K*K,)
        return counts.view(n_classes, n_classes)                                  # (K, K)

    @staticmethod
    def balanced_accuracy(cm):
        """Mean of the recall of each class. Classes with no sample are ignored.
        With 95% negatives, 'always negative' gets 95% accuracy but only 50%
        balanced accuracy: that is why we use it."""
        cm = cm.float()
        per_class_total = cm.sum(dim=1)                                           # (K,) samples per true class
        recall = cm.diagonal() / per_class_total.clamp(min=1)                     # (K,)
        present = per_class_total > 0                                             # (K,) bool mask
        return recall[present].mean().item()

    @staticmethod
    def auc(y_true, score):
        """AUC = probability that a random positive gets a higher score than a
        random negative (ties count one half). Computed with broadcasting:
        (P, 1) compared with (1, Q) gives a (P, Q) table of all pairs."""
        pos = score[y_true == 1]                                                  # (P,)
        neg = score[y_true == 0]                                                  # (Q,)
        if pos.numel() == 0 or neg.numel() == 0:
            return float("nan")                                                   # AUC undefined with one class
        higher = (pos[:, None] > neg[None, :]).float()                            # (P, Q)
        equal = (pos[:, None] == neg[None, :]).float()                            # (P, Q)
        return (higher + 0.5 * equal).mean().item()

    @staticmethod
    def confidence(prob_positive):
        """Mean probability of the class the model chose."""
        chosen = torch.where(prob_positive >= 0.5, prob_positive, 1 - prob_positive)   # (N,)
        return chosen.mean().item()
