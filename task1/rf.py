from sklearn.ensemble import RandomForestClassifier
from interface import MnistClassifierInterface
class RfClassifier(MnistClassifierInterface):
    """
    Random Forest implementation.
    Inherits from MnistClassifierInterface.
    """
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)

    def train(self, x_train, y_train):
        """
        flatten 2D images to 1D vectors before training.
        """
        num_samples = x_train.shape[0]
        x_flattened = x_train.reshape(num_samples, -1)
        
        print(f"Training Random Forest on {num_samples} samples...")
        self.model.fit(x_flattened, y_train)
        print("Training complete.")

    def predict(self, x_test):
        """
        flatten images and return model predictions.
        """
        num_samples = x_test.shape[0]
        x_flattened = x_test.reshape(num_samples, -1)
        
        return self.model.predict(x_flattened)