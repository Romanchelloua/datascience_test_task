import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

def main():
    parser = argparse.ArgumentParser(description="Train an Image Classification model for Animals-10.")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to 'animals10' folder")
    parser.add_argument("--output_dir", type=str, default="./models", help="Where to save the model")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.0001) # Defaulting to the "fine-tuning" rate
    
    args = parser.parse_args()

    # 1. Device setup
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. Transformations
    data_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 3. Load dataset
    image_dataset = datasets.ImageFolder(args.data_dir, transform=data_transforms)
    
    train_loader = DataLoader(
        image_dataset, 
        batch_size=args.batch_size, 
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    class_names = image_dataset.classes
    print(f"Detected {len(class_names)} classes: {class_names}")

    # 4. Model setup
    model = models.resnet18(weights='IMAGENET1K_V1')
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(class_names))
    model = model.to(device)

    # 5. Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # 6. Training loop with progress bar
    print(f"\nStarting training for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        # Wrap the loader in tqdm for a real-time progress bar
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}", unit="batch")

        for inputs, labels in progress_bar:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Show current accuracy in the progress bar
            current_acc = 100 * (correct / total)
            progress_bar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{current_acc:.2f}%")

        epoch_loss = running_loss / len(image_dataset)
        epoch_acc = correct / total
        print(f"Summary Epoch {epoch+1} - Loss: {epoch_loss:.4f} - Acc: {epoch_acc:.4f}")

    # 7. Save final model
    os.makedirs(args.output_dir, exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'class_names': class_names
    }, os.path.join(args.output_dir, "animal_classifier.pth"))
    
    print(f"\n Success! Model saved to {args.output_dir}/animal_classifier.pth")

if __name__ == "__main__":
    main()