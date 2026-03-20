import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from interface import MnistClassifierInterface

class SimpleCNN(nn.Module):
    """
    internal CNN architecture.
    """
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # сonvolutional layers extract spatial features
        self.features = nn.Sequential(
            # Input: (1, 28, 28) -> 1 channel (grayscale)
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2), # Reduces size to 14x14
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)  # Reduces size to 7x7
        )
        # аinal classification layers
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        # PyTorch Conv2d expects: (Batch, Channels, Height, Width)
        # If input is (Batch, 28, 28), we need to add the channel dimension
        if len(x.shape) == 3:
            x = x.unsqueeze(1) 
        
        x = self.features(x)
        return self.classifier(x)

class CnnClassifier(MnistClassifierInterface):
    """
    Convolutional Neural Network implementation[cite: 23, 30].
    """
    def __init__(self):
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.model = SimpleCNN().to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)

    def train(self, x_train, y_train):
        # Ensure data is in Float format for PyTorch
        x_tensor = torch.FloatTensor(x_train).to(self.device)
        y_tensor = torch.LongTensor(y_train).to(self.device)
        
        dataset = TensorDataset(x_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=64, shuffle=True)
        
        self.model.train()
        print(f"Training CNN on {self.device}...")
        
        for epoch in range(5):
            running_loss = 0.0
            for batch_x, batch_y in loader:
                self.optimizer.zero_grad()
                outputs = self.model(batch_x)
                loss = self.criterion(outputs, batch_y)
                loss.backward()
                self.optimizer.step()
                running_loss += loss.item()
            print(f"Epoch {epoch+1}, Loss: {running_loss/len(loader):.4f}")
        print("CNN Training complete.")

    def predict(self, x_test):
        self.model.eval()
        x_tensor = torch.FloatTensor(x_test).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(x_tensor)
            _, predicted = torch.max(outputs, 1)
            
        return predicted.cpu().numpy()