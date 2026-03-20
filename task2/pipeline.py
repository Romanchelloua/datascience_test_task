import argparse
import torch
import torch.nn as nn
from torchvision import models, transforms
from transformers import pipeline
from PIL import Image
import os
import sys

# We suppress non-critical warnings to keep the output "clean"
import warnings
warnings.filterwarnings("ignore")

class AnimalVerificationPipeline:
    def __init__(self, ner_model_path, img_model_path):
        # Using 'cpu' for initialization to avoid MPS logs, then moving to device
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

        # 1. Load NER Pipeline
        self.ner_nlp = pipeline(
            "ner", 
            model=ner_model_path, 
            tokenizer=ner_model_path, 
            aggregation_strategy="simple"
        )

        # 2. Load Image Classifier
        checkpoint = torch.load(img_model_path, map_location=self.device)
        self.class_names = checkpoint['class_names']
        
        self.img_model = models.resnet18()
        num_ftrs = self.img_model.fc.in_features
        self.img_model.fc = nn.Linear(num_ftrs, len(self.class_names))
        self.img_model.load_state_dict(checkpoint['model_state_dict'])
        self.img_model.to(self.device)
        self.img_model.eval()

        self.img_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    def predict(self, text, image_path):
        # Step 1: Extract animals from text
        ner_results = self.ner_nlp(text)
        extracted_animals = [res['word'].lower().strip() for res in ner_results if res['entity_group'] == 'LABEL_1']
        
        if not extracted_animals:
            return False

        # Step 2: Classify image
        try:
            img = Image.open(image_path).convert('RGB')
            img_t = self.img_transform(img).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                outputs = self.img_model(img_t)
                _, predicted = torch.max(outputs, 1)
                predicted_animal = self.class_names[predicted.item()].lower()
        except Exception:
            return False

        # Step 3: Boolean Logic check
        # Checks if the predicted animal is mentioned in the user text
        is_correct = any(predicted_animal in animal for animal in extracted_animals)
        return is_correct

def main():
    parser = argparse.ArgumentParser(description="Strict Boolean Animal Pipeline")
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--ner_path", type=str, default="./results/final_model")
    parser.add_argument("--img_path", type=str, default="./models/animal_classifier.pth")
    
    args = parser.parse_args()

    try:
        pipeline_obj = AnimalVerificationPipeline(args.ner_path, args.img_path)
        result = pipeline_obj.predict(args.text, args.image)
        print(int(result))
    except Exception:
        # If something crashes, we output 0 (False) to maintain boolean consistency
        print(0)

if __name__ == "__main__":
    main()-