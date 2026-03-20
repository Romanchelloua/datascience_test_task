import argparse
import os
import pandas as pd
import ast
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForTokenClassification, 
    TrainingArguments, 
    Trainer, 
    DataCollatorForTokenClassification
)

def tokenize_and_align_labels(examples, tokenizer):
    tokenized_inputs = tokenizer(
        examples["tokens"], 
        truncation=True, 
        is_split_into_words=True,
        max_length=64
    )
    labels = []
    for i, label in enumerate(examples["ner_tags"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100) # Index to ignore in loss calculation
            elif word_idx != previous_word_idx:
                label_ids.append(label[word_idx])
            else:
                label_ids.append(label[word_idx])
            previous_word_idx = word_idx
        labels.append(label_ids)
    tokenized_inputs["labels"] = labels
    return tokenized_inputs

def main():
    parser = argparse.ArgumentParser(description="Train a Transformer-based NER model.")
    parser.add_argument("--data_path", type=str, default="animal_ner_dataset.csv", help="Path to the CSV dataset")
    parser.add_argument("--model_name", type=str, default="distilbert-base-uncased", help="Transformer model to use")
    parser.add_argument("--output_dir", type=str, default="./results", help="Directory to save the model")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Training batch size")
    parser.add_argument("--lr", type=float, default=3e-5, help="Learning rate")
    
    args = parser.parse_args()

    # Load and clean data
    df = pd.read_csv(args.data_path)
    df['tokens'] = df['tokens'].apply(ast.literal_eval)
    df['ner_tags'] = df['ner_tags'].apply(ast.literal_eval)
    
    # Convert to huggingFace dataset
    dataset = Dataset.from_pandas(df)
    
    # Initialize tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    
    # Preprocess dataset
    tokenized_dataset = dataset.map(
        lambda x: tokenize_and_align_labels(x, tokenizer), 
        batched=True
    )

    # Initialize model
    model = AutoModelForTokenClassification.from_pretrained(
        args.model_name, 
        num_labels=2
    )

    # Training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=10,
        eval_strategy="no", 
        save_strategy="epoch",
        load_best_model_at_end=False
    )

    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=DataCollatorForTokenClassification(tokenizer),
    )

    print(f"Starting training on {args.data_path}...")
    trainer.train()

    # Save final model and tokenizer
    final_path = os.path.join(args.output_dir, "final_model")
    model.save_pretrained(final_path)
    tokenizer.save_pretrained(final_path)
    print(f"Model saved to {final_path}")

if __name__ == "__main__":
    main()