"""
Common interface for every model of the project (baselines and networks).

Authors: Youmna Chalak, Miryam Harajly
Written with the help of a generative AI assistant (declared in the README).

The experiment code only calls fit(), predict_proba() and get_name(),
so it never needs to know which model it is running (rule C4).
The baselines (Z-score rule, logistic regression, k-NN) and the networks
(MLP, CNN) will all be subclasses of ScreeningModel; they come in step 2.
"""
from abc import ABC, abstractmethod


class ScreeningModel(ABC):
    """Abstract base class shared by all baselines and networks."""

    def __init__(self, name):
        self.__name = name

    def get_name(self):
        return self.__name

    @abstractmethod
    def fit(self, x_train, y_train, x_val, y_val):
        """Learn from the training set. The validation set is used to choose
        settings or keep the best checkpoint; it is never used for learning.
        A rule with nothing to learn (the Z-score rule) can simply do nothing."""

    @abstractmethod
    def predict_proba(self, x):
        """x: input tensor, batch first.  Returns (N,) float32: probability of class 1."""
