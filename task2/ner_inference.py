import argparse
import os
from transformers import pipeline

def extract_animals(text, model_path):
    """
    Loads the fine-tuned NER model and extracts animal entities from text.
    """
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}. Did you finish training?")
        return []

    # 'aggregation_strategy="simple"' is the magic here. 
    # It automatically merges subwords (like '##fly') back into full words.
    nlp = pipeline(
        "ner", 
        model=model_path, 
        tokenizer=model_path, 
        aggregation_strategy="simple"
    )

    results = nlp(text)
    
    # We are looking for entities labeled as 'LABEL_1' (our Animal class)
    # The pipeline might return multiple hits for the same word if not aggregated,
    # but 'simple' strategy handles that.
    found_animals = [res['word'].lower().strip() for res in results if res['entity_group'] == 'LABEL_1']
    
    # Remove duplicates if any (e.g., if the user says "dog and dog")
    return list(set(found_animals))

def main():
    parser = argparse.ArgumentParser(description="Extract animal names from text using the fine-tuned NER model.")
    parser.add_argument("--text", type=str, required=True, help="The sentence to analyze.")
    parser.add_argument("--model_path", type=str, default="./results/final_model", help="Path to your saved model.")
    
    args = parser.parse_args()

    print(f"\nAnalyzing: \"{args.text}\"")
    animals = extract_animals(args.text, args.model_path)
    
    if animals:
        print(f"Found animals: {', '.join(animals)}")
    else:
        print("No animals detected in the text.")

if __name__ == "__main__":
    main()