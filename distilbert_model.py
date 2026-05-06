import pandas as pd
import numpy as np
import torch
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix




# 1. IMMEDIATE PRINT STATEMENT
print("========================================")
print("--- Starting DistilBERT Branch ---")
print("========================================")

# 2. SETUP ABSOLUTE PATHS
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')

# 3. CHECK DEVICE
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device.upper()}")

# 4. LOAD PREPROCESSED DATA
print("Loading data splits...")
try:
    train_df = pd.read_csv(os.path.join(DATA_DIR, 'train.csv')).fillna('')
    val_df = pd.read_csv(os.path.join(DATA_DIR, 'val.csv')).fillna('')
    test_df = pd.read_csv(os.path.join(DATA_DIR, 'test.csv')).fillna('')
    print(f"Loaded {len(train_df)} training samples.")
except Exception as e:
    print(f"CRITICAL ERROR loading data: {e}")
    exit()

train_dataset = Dataset.from_pandas(train_df)
val_dataset = Dataset.from_pandas(val_df)
test_dataset = Dataset.from_pandas(test_df)

# 5. TOKENIZATION
model_name = "distilbert-base-uncased"
print(f"Loading tokenizer: {model_name}...")
tokenizer = DistilBertTokenizerFast.from_pretrained(model_name)

def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=256)

print("Tokenizing data (this takes a few seconds)...")
tokenized_train = train_dataset.map(tokenize_function, batched=True)
tokenized_val = val_dataset.map(tokenize_function, batched=True)
tokenized_test = test_dataset.map(tokenize_function, batched=True)

# 6. MODEL SETUP
print("Loading base DistilBERT model...")
model = DistilBertForSequenceClassification.from_pretrained(model_name, num_labels=2)

# 7. TRAINING ARGUMENTS
# 7. TRAINING ARGUMENTS
training_args = TrainingArguments(
    output_dir=os.path.join(BASE_DIR, "distilbert_results"),
    eval_strategy="epoch",  # <--- Change this line
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    weight_decay=0.01,
    save_steps=500,
    logging_dir=os.path.join(BASE_DIR, 'logs'),
)

# 8. METRICS FUNCTION
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    
    acc = accuracy_score(labels, predictions)
    prec = precision_score(labels, predictions)
    rec = recall_score(labels, predictions)
    f1 = f1_score(labels, predictions)
    
    tn, fp, fn, tp = confusion_matrix(labels, predictions).ravel()
    fnr = fn / (fn + tp)
    
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "fnr": fnr}

# 9. TRAINER SETUP
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val,
    compute_metrics=compute_metrics,
)



# 10. EXECUTE TRAINING
print("Starting Fine-tuning Process...")
trainer.train()

print("Saving final model and tokenizer...")
final_model_path = os.path.join(BASE_DIR, "distilbert_final_model")
trainer.save_model(final_model_path)
tokenizer.save_pretrained(final_model_path)
print(f"Model saved successfully to: {final_model_path}")
# -----------------------------------------------

print("\nEvaluating DistilBERT on Test Set...")
test_results = trainer.predict(tokenized_test)

print("\n[DistilBERT Final Test Results]")
for key, value in test_results.metrics.items():
    if key.startswith("test_"):
        print(f"{key.replace('test_', '').capitalize()}: {value:.4f}")
        
# ==========================================
# 11. VISUALIZATION AND METRICS EXTRACTION
# ==========================================
print("\nGenerating visual reports...")

# --- 1. Extract Epoch Metrics from Trainer ---
log_history = trainer.state.log_history
df_metrics = pd.DataFrame(log_history)

# Filter to only show evaluation steps (end of each epoch)
eval_metrics = df_metrics.dropna(subset=['eval_loss']).copy()

# --- 2. Plot Training History (Accuracy & FNR) ---
plt.figure(figsize=(12, 5))

# Plot Accuracy
plt.subplot(1, 2, 1)
plt.plot(eval_metrics['epoch'], eval_metrics['eval_accuracy'], marker='o', color='#2ecc71', linewidth=2)
plt.title('Validation Accuracy over Epochs', fontsize=14)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)

# Plot FNR (False Negative Rate)
plt.subplot(1, 2, 2)
plt.plot(eval_metrics['epoch'], eval_metrics['eval_fnr'], marker='o', color='#e74c3c', linewidth=2)
plt.title('Validation FNR over Epochs', fontsize=14)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('False Negative Rate', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)

plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, 'distilbert_training_metrics.png'), dpi=300)
print("Saved: distilbert_training_metrics.png")
plt.close()

# --- 3. Generate Confusion Matrix ---
# Extract true labels and model predictions from the test set results
true_labels = test_results.label_ids
predictions = np.argmax(test_results.predictions, axis=1)

# Calculate the matrix
cm = confusion_matrix(true_labels, predictions)

# Plot it beautifully using Seaborn
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['HAM (0)', 'SPAM (1)'], 
            yticklabels=['HAM (0)', 'SPAM (1)'],
            annot_kws={"size": 16})

plt.title('DistilBERT Confusion Matrix (Test Set)', fontsize=16, pad=20)
plt.xlabel('Predicted Label', fontsize=14)
plt.ylabel('True Label', fontsize=14)

plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, 'distilbert_confusion_matrix.png'), dpi=300)
print("Saved: distilbert_confusion_matrix.png")
plt.close()

print("\nAll tasks completed successfully!")        