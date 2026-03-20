from abc import ABC, abstractmethod

class MnistClassifierInterface(ABC):
    """
    Every subclass MUST implement train and predict.
    """
    @abstractmethod
    def train(self, x_train, y_train):
        """
        method to train the model
        """
        pass

    @abstractmethod
    def predict(self, x_test):
        """
        method to provide predictions
        """
        pass