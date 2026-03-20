# Task 2: Multimodal Animal Verification Pipeline

## Project Overview
This task implements a multimodal ML pipeline that combines **Named Entity Recognition (NER)** and **Image Classification**. [cite_start]The goal is to extract animal names from a user's text and verify if the provided image matches that description. [cite: 32, 33, 34]

## Technical Solution
* [cite_start]**Dataset**: Trained on the Animals-10 dataset (10 classes). [cite: 36]
* [cite_start]**NER Model**: A Transformer-based model (DistilBERT) fine-tuned to extract animal titles from "noisy" or varied text inputs. [cite: 37, 44]
* [cite_start]**Image Model**: A ResNet18 architecture fine-tuned for high-accuracy animal classification. [cite: 38]
* [cite_start]**The Pipeline**: A unified script that takes text and an image, returning a strict **boolean** (1 for True, 0 for False). [cite: 39, 43, 49]

## Setup & Usage
1. **Install Dependencies**: `pip install -r requirements.txt`
2. **Parametrized Inference**:
   ```bash
   python pipeline.py --text "Look at this dog" --image "path/to/image.jpg"