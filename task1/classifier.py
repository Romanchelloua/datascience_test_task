from interface import MnistClassifierInterface
from rf import RfClassifier
from nn import NnClassifier
from cnn import CnnClassifier

class MnistClassifier:
    """
    takes an algorithm as an input parameter.
    """
    def __init__(self, algorithm: str):
        models = {
            'rf': RfClassifier(),
            'nn': NnClassifier(),
            'cnn': CnnClassifier()
        }
        
        if algorithm not in models:
            raise ValueError(f"Invalid algorithm '{algorithm}'. Possible: cnn, rf, nn")
        
        self.model = models[algorithm]

    def train(self, x_train, y_train):
        self.model.train(x_train, y_train)

    def predict(self, x_test):
        return self.model.predict(x_test)