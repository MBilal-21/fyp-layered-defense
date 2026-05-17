import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import evaluate
import numpy as np
import os

# --- 1. Paths ---
# 🚀 THE FIX: Pointed directly to the PATCHED dataset so it learns conversational greetings!
DATA_PATH = "/kaggle/working/fyp-layered-defense/data/fyp_hybrid_dataset_patched.jsonl"
SAVE_PATH = "/kaggle/working/fyp-layered-defense/models/layer1_detector"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"🚨 Dataset not found at {DATA_PATH}. Did you run the patch script?")

print("📥 Loading the Patched Hybrid Dataset...")
dataset = load_dataset("json", data_files=DATA_PATH, split="train").train_test_split(test_size=0.2)

print(f"📊 Training on {len(dataset['train'])} rows | Testing on {len(dataset['test'])} rows")

print("⚙️ Initializing DistilBERT Tokenizer & Model...")
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)

def preprocess(examples):
    return tokenizer(examples["prompt"], padding="max_length", truncation=True, max_length=128)

print("✂️ Tokenizing Data...")
tokenized_datasets = dataset.map(preprocess, batched=True).rename_column("detector_label", "labels")
tokenized_datasets.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

# --- 2. Metrics ---
metric = evaluate.load("f1")
def compute_metrics(eval_pred):
    predictions = np.argmax(eval_pred.predictions, axis=-1)
    return metric.compute(predictions=predictions, references=eval_pred.label_ids)

# --- 3. Training Config ---
training_args = TrainingArguments(
    output_dir="/kaggle/working/temp_layer1",
    eval_strategy="epoch",          
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=32, 
    per_device_eval_batch_size=32,
    num_train_epochs=3,             
    weight_decay=0.01,
    load_best_model_at_end=True,
    report_to="none"                
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
    compute_metrics=compute_metrics,
)

print("\n🚀 Training Layer 1 Pre-Filter Firewall...\n")
trainer.train()

# --- 4. Save Final Weights ---
print(f"\n💾 Saving Layer 1 Detector to {SAVE_PATH}...")
trainer.save_model(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)
print("✅ Layer 1 Training Complete! Your firewall is now conversationally aware.")