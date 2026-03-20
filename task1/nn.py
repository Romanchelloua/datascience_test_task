import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from interface import MnistClassifierInterface

class SimpleMLP(nn.Module):
    """
    internal FFNN architecture.
    """
    def __init__(self):
        super(SimpleMLP, self).__init__()
        self.flatten = nn.Flatten()
        self.network = nn.Sequential(
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10) # 10 output classes for digits 0-9
        )
    
    def forward(self, x):
        x = self.flatten(x)
        return self.network(x)

class NnClassifier(MnistClassifierInterface):
    """
    FFNN implementation.
    """
    def __init__(self):
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.model = SimpleMLP().to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)

    def train(self, x_train, y_train):
        """
        converts data to tensors and runs the training loop.
        """
        # Normalize data to [0, 1] if not already done in demo
        x_tensor = torch.FloatTensor(x_train).to(self.device)
        y_tensor = torch.LongTensor(y_train).to(self.device)
        
        dataset = TensorDataset(x_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=64, shuffle=True)
        
        self.model.train()
        print(f"Training neural network on {self.device}...")
        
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
        print("Training complete.")

    def predict(self, x_test):
        self.model.eval()
        
        # 1. convert to tensor
        x_tensor = torch.FloatTensor(x_test).to(self.device)
        
        # 2. run inference
        with torch.no_grad():
            outputs = self.model(x_tensor)
            _, predicted = torch.max(outputs, 1)
        # 3. move to CPU and convert to numpy
        result = predicted.cpu().numpy()
        
        print(f"DEBUG: Internal prediction shape: {result.shape}")

        return result