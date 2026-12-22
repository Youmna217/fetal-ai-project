"""
Evaluation of our models using tensor operations only, without Python
loops over individual samples.

We selected the following evaluation metrics before training,
as specified in our project proposal:
- Balanced accuracy for both classification tasks.
- AUC for the trisomy screening task.
- Confidence, measured as the mean probability of the predicted class,
  to compare the behaviour of our models on clean and degraded data.
"""
import torch


class Evaluator:
    """
    We use this class to compute the evaluation metrics of our binary
    classification models directly from tensors.
    """

    def __init__(self, threshold=0.5):
        self.__threshold = threshold

    def evaluate(self, y_true, prob_positive):
        """
        We evaluate the model using two input tensors:
        - y_true: (N,) int64, containing the actual labels (0 or 1).
        - prob_positive: (N,) float32, containing the predicted
          probabilities of class 1.

        We return the computed metrics in a dictionary containing Python
        values so that we can easily store them in our JSON results files.
        """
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

    # We define the following methods as static methods because they
    # do not depend on the instance attributes. This also allows us
    # to call them directly in our experiments and unit tests.

    @staticmethod
    def confusion_matrix(y_true, y_pred, n_classes):
        """
        We construct the confusion matrix, where each row represents
        the actual class and each column represents the predicted class.

        To avoid using loops, we represent each pair of actual and predicted
        labels by a single index using true * K + pred.

        We then use torch.bincount to count the occurrences of each pair
        and reshape the result into a K x K matrix.
        """
        idx = y_true * n_classes + y_pred                                         # (N,)
        counts = torch.bincount(idx, minlength=n_classes * n_classes)             # (K*K,)
        return counts.view(n_classes, n_classes)                                  # (K, K)

    @staticmethod
    def balanced_accuracy(cm):
        """
        We calculate balanced accuracy as the average recall across
        the classes, excluding classes that contain no samples.

        We chose this metric because our datasets are imbalanced.
        For example, if 95% of the samples are negative, a model that
        always predicts the negative class achieves 95% accuracy,
        but only 50% balanced accuracy.

        This metric therefore allows us to evaluate the performance
        of our models on both classes more fairly.
        """
        cm = cm.float()
        per_class_total = cm.sum(dim=1)                                           # (K,) samples per true class
        recall = cm.diagonal() / per_class_total.clamp(min=1)                     # (K,)
        present = per_class_total > 0                                             # (K,) bool mask
        return recall[present].mean().item()
    
    @staticmethod
    def sensitivity_specificity(cm):
        """
        we compute the sensitivity (recall of class 1) and the 
        specificity(recall or class 0) from the 2x2 confusion matrix 
        
        """
        cm=cm.float()
        tn, fp = cm[0, 0], cm[0, 1]
        fn, tp = cm[1, 0], cm[1, 1]
        sensitivity = (tp / (tp + fn).clamp(min=1)).item()
        specificity = (tn / (tn + fp).clamp(min=1)).item()
        return sensitivity, specificity

    @staticmethod
    def auc(y_true, score):
        """
        We compute the AUC as the probability that a randomly selected
        positive sample receives a higher score than a randomly selected
        negative sample. When both scores are equal, we count half a point.

        To perform this calculation without loops, we use broadcasting
        to compare the positive scores of shape (P, 1) with the negative
        scores of shape (1, Q).

        This gives us a matrix of shape (P, Q) containing all possible
        comparisons between positive and negative samples.
        """
        pos = score[y_true == 1]                                                  # (P,)
        neg = score[y_true == 0]                                                  # (Q,)
        if pos.numel() == 0 or neg.numel() == 0:
            return float("nan")                                                   # AUC is undefined when only one class is present
        higher = (pos[:, None] > neg[None, :]).float()                            # (P, Q)
        equal = (pos[:, None] == neg[None, :]).float()                            # (P, Q)
        return (higher + 0.5 * equal).mean().item()

    @staticmethod
    def confidence(prob_positive):
        """
        We measure confidence as the mean probability assigned to
        the predicted class, using a threshold of 0.5.

        We use this metric to investigate how confident our models
        remain when the quality of the input data decreases.
        """
        chosen = torch.where(prob_positive >= 0.5, prob_positive, 1 - prob_positive)   # (N,)
        return chosen.mean().item()
