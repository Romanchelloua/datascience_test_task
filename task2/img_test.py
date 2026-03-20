import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import argparse

def load_model(model_path, device):
    """
    Loads the trained model and class names from the checkpoint.
    """
    checkpoint = torch.load(model_path, map_location=device)
    class_names = checkpoint['class_names']
    
    model = models.resnet18()
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(class_names))
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    return model, class_names

def test_images(image_folder, model_path):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, class_names = load_model(model_path, device)

    # Preprocessing must match training
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    image_files = [f for f in os.listdir(image_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    if not image_files:
        print(f"No images found in {image_folder}")
        return

    print(f"\n{'FILENAME':<30} | {'PREDICTED CLASS'}")
    print("-" * 50)

    for img_name in image_files:
        img_path = os.path.join(image_folder, img_name)
        try:
            img = Image.open(img_path).convert('RGB')
            img_t = preprocess(img).unsqueeze(0).to(device)

            with torch.no_grad():
                outputs = model(img_t)
                _, predicted = torch.max(outputs, 1)
                label = class_names[predicted.item()]
            
            print(f"{img_name[:30]:<30} | {label.upper()}")
        except Exception as e:
            print(f"{img_name[:30]:<30} | ERROR: {str(e)[:15]}...")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=str, required=True, help="Folder with test images")
    parser.add_argument("--model", type=str, default="./models/animal_classifier.pth")
    args = parser.parse_args()

    test_images(args.folder, args.model)