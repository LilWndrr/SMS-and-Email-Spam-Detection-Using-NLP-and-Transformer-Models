import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import warnings

warnings.filterwarnings("ignore")

print("--- Starting Baseline Branch ---")

# 1. Load Preprocessed Data
train_df = pd.read_csv('data/train.csv').fillna('')
test_df = pd.read_csv('data/test.csv').fillna('')

X_train, y_train = train_df['text'], train_df['label']
X_test, y_test = test_df['text'], test_df['label']

# Custom Evaluation Function
def evaluate_model(y_true, y_pred, model_name):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fnr = fn / (fn + tp)
    
    print(f"\n[{model_name} Results]")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"FNR:       {fnr:.4f}")
    return acc, prec, rec, f1, fnr

# 2. TF-IDF Feature Extraction
print("\nExtracting TF-IDF features...")
tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), sublinear_tf=True)
X_train_tf = tfidf.fit_transform(X_train)
X_test_tf = tfidf.transform(X_test)

# 3. Naive Bayes Implementation
print("Training Naive Bayes...")
nb_model = MultinomialNB(alpha=0.1)
nb_model.fit(X_train_tf, y_train)
nb_preds = nb_model.predict(X_test_tf)
nb_metrics = evaluate_model(y_test, nb_preds, "Naive Bayes") # Capture the metrics

# 4. SVM Implementation
print("Training SVM...")
svm_model = LinearSVC(C=1.0, dual=False)
svm_model.fit(X_train_tf, y_train)
svm_preds = svm_model.predict(X_test_tf)
svm_metrics = evaluate_model(y_test, svm_preds, "SVM") # Capture the metrics

# ==========================================
# 5. VISUALIZATION AND METRICS EXTRACTION
# ==========================================
print("\nGenerating visual reports for Baseline Models...")

# --- Chart 1: Bar Chart Comparison ---
labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'FNR']
nb_scores = list(nb_metrics)
svm_scores = list(svm_metrics)

x = np.arange(len(labels))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))
rects1 = ax.bar(x - width/2, nb_scores, width, label='Naive Bayes', color='#3498db')
rects2 = ax.bar(x + width/2, svm_scores, width, label='SVM', color='#2ecc71')

ax.set_ylabel('Scores', fontsize=12)
ax.set_title('Baseline Models Comparison (NB vs SVM)', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=12)
ax.legend()

# Add text labels above the bars for precision
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), 
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)

autolabel(rects1)
autolabel(rects2)

plt.tight_layout()
plt.savefig('baseline_metrics_comparison.png', dpi=300)
plt.close()
print("-> Saved 'baseline_metrics_comparison.png'")


# --- Chart 2: Dual Confusion Matrices ---
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Naive Bayes CM
cm_nb = confusion_matrix(y_test, nb_preds)
sns.heatmap(cm_nb, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['HAM (0)', 'SPAM (1)'], yticklabels=['HAM (0)', 'SPAM (1)'], annot_kws={"size": 14})
axes[0].set_title('Naive Bayes Confusion Matrix', fontsize=14)
axes[0].set_xlabel('Predicted Label')
axes[0].set_ylabel('True Label')

# SVM CM
cm_svm = confusion_matrix(y_test, svm_preds)
sns.heatmap(cm_svm, annot=True, fmt='d', cmap='Greens', ax=axes[1],
            xticklabels=['HAM (0)', 'SPAM (1)'], yticklabels=['HAM (0)', 'SPAM (1)'], annot_kws={"size": 14})
axes[1].set_title('SVM Confusion Matrix', fontsize=14)
axes[1].set_xlabel('Predicted Label')
axes[1].set_ylabel('True Label')

plt.tight_layout()
plt.savefig('baseline_confusion_matrices.png', dpi=300)
plt.close()
print("-> Saved 'baseline_confusion_matrices.png'")

print("\nAll baseline tasks completed successfully!")