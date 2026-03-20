import pandas as pd
import random

# 1. Classes: 10 from Animal-10 + 10 Distractors for robustness
target_animals = ["dog", "cat", "horse", "spider", "butterfly", "chicken", "sheep", "cow", "squirrel", "elephant"]
distractor_animals = ["lion", "tiger", "bear", "zebra", "giraffe", "monkey", "rabbit", "shark", "wolf", "fox"]
all_animals = target_animals + distractor_animals

# 2. 15 Standard Sentence Templates (Normal use cases)
templates = [
    "There is a {a} in the picture.",
    "I can see a {a}.",
    "This image shows a {a}.",
    "It looks like a {a}.",
    "That is definitely a {a}.",
    "The photo contains a {a}.",
    "Look at that {a} over there.",
    "Is there a {a} in this photo?",
    "I believe this is a {a}.",
    "A small {a} is visible.",
    "Show me the {a}.",
    "Is that a {a} standing there?",
    "Identify the {a} in the image.",
    "The central object is a {a}.",
    "This is a picture of a {a}."
]

# 3. Edge Case Templates (Negations, Multi-entities, Adjectives)
edge_templates = [
    "That is a brown {a}.",
    "I see two {a}s.",
    "This is not a {a}, it is something else.",
    "Is that a {a} or a bird?",
    "There is a {a} and a {a2} in the frame.",
    "What a beautiful {a}!",
    "The {a} is hidden in the grass."
]

data = []

# Generate 4000 samples
for _ in range(4000):
    is_edge = random.random() < 0.2  # 20% edge cases
    
    if is_edge:
        temp = random.choice(edge_templates)
    else:
        temp = random.choice(templates)
    
    a1 = random.choice(all_animals)
    a2 = random.choice(all_animals)
    
    # Fill template and clean punctuation for tokenization
    sentence = temp.format(a=a1, a2=a2)
    clean_sentence = sentence.replace(".", " .").replace("?", " ?").replace("!", " !")
    tokens = clean_sentence.split()
    
    # Create BIO Labels: 0 (O), 1 (B-ANIMAL), 2 (I-ANIMAL)
    # Note: We use 1 for the whole animal word for simplicity in this binary task
    labels = [1 if t.lower().strip(".,?!") in [a1, a2, a1+"s", a2+"s"] else 0 for t in tokens]
    
    data.append({"tokens": tokens, "ner_tags": labels})

# 4. Save to CSV
df = pd.DataFrame(data)
df.to_csv("animal_ner_dataset.csv", index=False)

print(f"Success! Generated {len(df)} samples.")
print(f"Sample: {df.iloc[0]['tokens']} -> {df.iloc[0]['ner_tags']}")