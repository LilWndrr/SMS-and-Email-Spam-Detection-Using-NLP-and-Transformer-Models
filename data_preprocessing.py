import pandas as pd
import re
import string
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
import os

# Ensure the data directory exists
os.makedirs('data', exist_ok=True)

# Download NLTK data
nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

print("--- Starting Data Preprocessing (Combined Dataset) ---")

# ==========================================
# 1. LOAD AND STANDARDIZE EMAILS DATASET
# ==========================================
try:
    df_emails = pd.read_csv('data/emails.csv')
    df_emails = df_emails.rename(columns={'spam': 'label'})
    df_emails['label'] = df_emails['label'].astype(int)
    print(f"Loaded Emails dataset: {len(df_emails)} rows.")
except FileNotFoundError:
    print("Error: 'emails.csv' not found in 'data/' folder.")
    exit()

# ==========================================
# 2. LOAD AND STANDARDIZE SMS DATASET
# ==========================================
try:
    df_sms = pd.read_csv('data/spam.csv', encoding='latin-1')
    df_sms = df_sms[['v1', 'v2']]
    df_sms = df_sms.rename(columns={'v2': 'text', 'v1': 'label'})
    df_sms['label'] = df_sms['label'].map({'ham': 0, 'spam': 1})
    print(f"Loaded SMS dataset: {len(df_sms)} rows.")
except FileNotFoundError:
    print("Error: 'spam.csv' not found in 'data/' folder.")
    exit()

# ==========================================
# 3. LOAD MODERN SPAM DATASET (The Upgrade)
# ==========================================
try:
    df_modern = pd.read_csv('data/modern_spam.csv')
    # Ensure it has the correct 'text' and 'label' columns
    df_modern = df_modern[['text', 'label']]
    print(f"Loaded Modern Spam dataset: {len(df_modern)} rows.")
except FileNotFoundError:
    print("Warning: 'modern_spam.csv' not found. Proceeding without it.")
    df_modern = pd.DataFrame(columns=['text', 'label']) # Empty dataframe to prevent errors

# ==========================================
# 4. COMBINE ALL THREE DATASETS
# ==========================================
# Concatenate them into one large DataFrame
df = pd.concat([df_emails, df_sms, df_modern], ignore_index=True)
df = df.dropna(subset=['text', 'label'])
print(f"Combined Dataset Size: {len(df)} rows.")

# ==========================================
# 5. TEXT CLEANING
# ==========================================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'<[^>]+>', '', text) # Remove HTML (critical for emails)
    text = text.translate(str.maketrans('', '', string.punctuation)) # Remove punctuation
    text = re.sub(r'\s+', ' ', text).strip() # Normalize whitespace
    
    # Remove stopwords
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    return ' '.join(tokens)

print("Cleaning text data... this might take a moment.")
df['clean_text'] = df['text'].apply(clean_text)

# Drop any rows that became empty after cleaning
df = df[df['clean_text'] != '']

# ==========================================
# 6. TRAIN/VAL/TEST SPLIT & SAVE
# ==========================================
X = df['clean_text']
y = df['label'].astype(int)

# First split: 70% Train, 30% Temp (Val + Test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
# Second split: Split the 30% Temp into 15% Val and 15% Test
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)

print("Saving train, val, and test splits to /data folder...")
pd.DataFrame({'text': X_train, 'label': y_train}).to_csv('data/train.csv', index=False)
pd.DataFrame({'text': X_val, 'label': y_val}).to_csv('data/val.csv', index=False)
pd.DataFrame({'text': X_test, 'label': y_test}).to_csv('data/test.csv', index=False)

print(f"Done! Final Data split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")