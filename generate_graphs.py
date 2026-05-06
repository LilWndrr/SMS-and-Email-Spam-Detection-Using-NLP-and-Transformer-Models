import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, Trainer
from datasets import Dataset
from sklearn.metrics import confusion_matrix
import warnings

warnings.filterwarnings("ignore")

print("=========================================")
print("--- Generating Graphs from Saved Model ---")
print("=========================================")

# Setup paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(BASE_DIR, "distilbert_final_model")
DATA_DIR = os.path.join(BASE_DIR, 'data')

# ==========================================
# 1. PLOT METRICS FROM SAVED JSON
# ==========================================
print("\n1. Extracting training history from saved checkpoint...")
state_file = os.path.join(CHECKPOINT_DIR, "trainer_state.json")

try:
    with open(state_file, "r") as f:
        state_data = json.load(f)
        
    df_metrics = pd.DataFrame(state_data["log_history"])
    eval_metrics = df_metrics.dropna(subset=['eval_loss']).copy()

    plt.figure(figsize=(12, 5))
    
    # Accuracy Plot
    plt.subplot(1, 2, 1)
    plt.plot(eval_metrics['epoch'], eval_metrics['eval_accuracy'], marker='o', color='#2ecc71', linewidth=2)
    plt.title('Validation Accuracy over Epochs', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)

    # FNR Plot
    plt.subplot(1, 2, 2)
    plt.plot(eval_metrics['epoch'], eval_metrics['eval_fnr'], marker='o', color='#e74c3c', linewidth=2)
    plt.title('Validation FNR over Epochs', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('False Negative Rate', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'distilbert_training_metrics_2.png'), dpi=300)
    print("-> Saved 'distilbert_training_metrics.png'")
    plt.close()

except FileNotFoundError:
    print("Could not find trainer_state.json! Make sure your checkpoint path is correct.")

# ==========================================
# 2. GENERATE CONFUSION MATRIX
# ==========================================
print("\n2. Loading saved model to evaluate test set...")
print("(This will take about 1-2 minutes on CPU to run the predictions)")

tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
model = DistilBertForSequenceClassification.from_pretrained(CHECKPOINT_DIR)

# Load the test data
test_df = pd.read_csv(os.path.join(DATA_DIR, 'test.csv')).fillna('')
test_dataset = Dataset.from_pandas(test_df)

def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=256)

tokenized_test = test_dataset.map(tokenize_function, batched=True)

# Use a dummy Trainer to handle batching and prediction easily
trainer = Trainer(model=model)
print("Running predictions...")
predictions_output = trainer.predict(tokenized_test)

# Calculate Confusion Matrix
true_labels = tokenized_test['label']
predictions = np.argmax(predictions_output.predictions, axis=1)

cm = confusion_matrix(true_labels, predictions)

# Plot it beautifully using Seaborn
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['HAM (0)', 'SPAM (1)'], 
            yticklabels=['HAM (0)', 'SPAM (1)'],
            annot_kws={"size": 16})

plt.title('DistilBERT Confusion Matrix', fontsize=16, pad=20)
plt.xlabel('Predicted Label', fontsize=14)
plt.ylabel('True Label', fontsize=14)

plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, 'distilbert_confusion_matrix_2.png'), dpi=300)
print("-> Saved 'distilbert_confusion_matrix.png'")
plt.close()

print("\nAll tasks completed successfully! Check your project folder for the images.")