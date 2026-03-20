import argparse
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os

def predict_animal(image_path, model_path):
    # 1. Device setup
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    
    # 2. Load the checkpoint
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        return None
        
    checkpoint = torch.load(model_path, map_location=device)
    class_names = checkpoint['class_names']
    
    # 3. Rebuild the model architecture
    model = models.resnet18()
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(class_names))
    
    # Load the trained weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    # 4. Image preprocessing (Must match training exactly)
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 5. Load and predict
    try:
        img = Image.open(image_path).convert('RGB')
        img_t = preprocess(img).unsqueeze(0).to(device) # Add batch dimension

        with torch.no_grad():
            outputs = model(img_t)
            _, predicted = torch.max(outputs, 1)
            
        return class_names[predicted.item()]
    except Exception as e:
        print(f"Error processing image: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description="Predict the animal in an image.")
    parser.add_argument("--image", type=str, required=True, help="Path to the image file")
    parser.add_argument("--model", type=str, default="./models/animal_classifier.pth", help="Path to .pth model")
    
    args = parser.parse_args()

    prediction = predict_animal(args.image, args.model)
    
    if prediction:
        print(f"\n📸 Image Analysis Result: {prediction.upper()}")

if __name__ == "__main__":
    main()