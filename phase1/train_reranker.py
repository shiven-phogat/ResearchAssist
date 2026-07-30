import json
import torch
from datasets import Dataset
from sklearn.model_selection import train_test_split
# FIXED IMPORT:
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    Trainer, 
    TrainingArguments
)

def compute_metrics(pred):
    """Calculates evaluation metrics during training."""
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    # FIXED FUNCTION CALL:
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def train_cross_encoder(data_path='assets/reranker_train_data.json', output_dir='models/scibert_reranker'):
    print(f"Loading training data from {data_path}...")
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Convert to Hugging Face Dataset format
    # We pair the query and candidate together for the Cross-Encoder
    texts1 = [item['query'] for item in data]
    texts2 = [item['candidate'] for item in data]
    labels = [item['label'] for item in data]

    # Split into 80% Train / 20% Eval (as defined in your report)
    train_t1, eval_t1, train_t2, eval_t2, train_labels, eval_labels = train_test_split(
        texts1, texts2, labels, test_size=0.2, random_state=42
    )

    print("Loading SciBERT tokenizer...")
    # We use the base SciBERT here because we are fine-tuning it specifically for this task!
    tokenizer = AutoTokenizer.from_pretrained('allenai/scibert_scivocab_uncased')

    print("Tokenizing datasets (this may take a minute)...")
    train_encodings = tokenizer(train_t1, train_t2, truncation=True, padding=True, max_length=512)
    eval_encodings = tokenizer(eval_t1, eval_t2, truncation=True, padding=True, max_length=512)

    class RerankerDataset(torch.utils.data.Dataset):
        def __init__(self, encodings, labels):
            self.encodings = encodings
            self.labels = labels

        def __getitem__(self, idx):
            item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
            item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
            return item

        def __len__(self):
            return len(self.labels)

    train_dataset = RerankerDataset(train_encodings, train_labels)
    eval_dataset = RerankerDataset(eval_encodings, eval_labels)

    print("Loading SciBERT model for sequence classification...")
    model = AutoModelForSequenceClassification.from_pretrained(
        'allenai/scibert_scivocab_uncased', 
        num_labels=2 # Binary classification: 0 (Not Relevant) or 1 (Relevant)
    )

    # Define training arguments (optimized for an M-series Mac or standard GPU)
    # Define training arguments (optimized for an M-series Mac or standard GPU)
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,              
        per_device_train_batch_size=8,   
        per_device_eval_batch_size=16,
        warmup_steps=500,                
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=100,
        eval_strategy="epoch",     # <--- THE FIX IS HERE
        save_strategy="epoch",
        load_best_model_at_end=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
    )

    print("\nStarting Phase 3 Fine-Tuning! 🚀")
    trainer.train()

    print(f"\nTraining complete. Saving best model to {output_dir}...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Model saved successfully. Phase 3 Complete!")

if __name__ == "__main__":
    train_cross_encoder()