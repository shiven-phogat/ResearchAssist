import json
import torch
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    Trainer, 
    TrainingArguments
)

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    acc = accuracy_score(labels, preds)
    return {'accuracy': acc, 'f1': f1, 'precision': precision, 'recall': recall}

def train_gan_augmented_model(
    data_path='assets/reranker_merged_train_data.json', # USING MERGED DATA
    output_dir='models/scibert_gan_reranker'            # NEW OUTPUT DIRECTORY
):
    print(f"Loading merged training data from {data_path}...")
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    texts1 = [item['query'] for item in data]
    texts2 = [item['candidate'] for item in data]
    labels = [item['label'] for item in data]

    train_t1, eval_t1, train_t2, eval_t2, train_labels, eval_labels = train_test_split(
        texts1, texts2, labels, test_size=0.2, random_state=42
    )

    print("Loading SciTokenizer...")
    tokenizer = AutoTokenizer.from_pretrained('allenai/scibert_scivocab_uncased')

    print("Tokenizing datasets...")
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

    print("Loading SciBERT model...")
    model = AutoModelForSequenceClassification.from_pretrained(
        'allenai/scibert_scivocab_uncased', num_labels=2
    )

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,              
        per_device_train_batch_size=8,   
        per_device_eval_batch_size=16,
        warmup_steps=500,                
        weight_decay=0.01,
        logging_dir='./logs_gan',
        logging_steps=100,
        eval_strategy="epoch",     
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

    print("\nStarting Phase 5: Adversarial Augmented Fine-Tuning! 🚀")
    trainer.train()

    print(f"\nTraining complete. Saving GAN-Augmented model to {output_dir}...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Model saved successfully!")

if __name__ == "__main__":
    train_gan_augmented_model()