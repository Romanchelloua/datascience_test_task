import os
from transformers import pipeline

def run_robustness_test(model_path):
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return

    print("Loading model for testing...")
    # Using aggregation_strategy="simple" to handle subword tokens
    nlp = pipeline(
        "ner", 
        model=model_path, 
        tokenizer=model_path, 
        aggregation_strategy="simple"
    )

    # Define Test Suite: Category -> list of sentences
    test_suite = {
        "Standard": [
            "There is a cow in the picture.",
            "I see a dog."
        ],
        "Multiple Entities": [
            "I can see a dog and a cat in the grass.",
            "Is that a spider, a butterfly, or a bee?"
        ],
        "Adjectives & Plurals": [
            "Look at those huge elephants.",
            "There is a small brown horse standing there."
        ],
        "Negations & Questions": [
            "That is definitely not a sheep.",
            "Is there a squirrel in this photo?"
        ],
        "Empty/No Animals": [
            "The weather is very nice today.",
            "This is a picture of a sunset."
        ],
        "Out of Vocabulary (Unseen)": [
            "I think I see a dragon.",  
            "Is that a capybara?"
        ]
    }

    print(f"\n{'CATEGORY':<25} | {'INPUT TEXT':<45} | {'EXTRACTED'}")
    print("-" * 100)

    for category, sentences in test_suite.items():
        for text in sentences:
            results = nlp(text)
            # Extract words tagged as Animal (LABEL_1)
            found = [res['word'].lower().strip() for res in results if res['entity_group'] == 'LABEL_1']
            
            found_str = ", ".join(found) if found else "NONE"
            print(f"{category:<25} | {text[:43] + '...' if len(text) > 43 else text:<45} | {found_str}")

if __name__ == "__main__":
    MODEL_PATH = "./results/final_model"
    run_robustness_test(MODEL_PATH)