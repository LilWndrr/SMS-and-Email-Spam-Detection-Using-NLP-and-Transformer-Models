import streamlit as st
import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
import os

# --- PAGE CONFIG ---
st.set_page_config(page_title="AI Spam Filter", page_icon="🛡️")

# --- MODEL LOADING (Cached) ---
@st.cache_resource
def load_model():
    """Loads the model and tokenizer once and stores them in cache."""
    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
    # Ensure this path matches your folder structure
    checkpoint_path = os.path.join(".", "distilbert_final_model")
    model = DistilBertForSequenceClassification.from_pretrained(checkpoint_path)
    model.eval() # Set to evaluation mode
    return tokenizer, model

# Initialize model and tokenizer
try:
    tokenizer, model = load_model()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# --- UI LAYOUT ---
st.title("🤖 Spam Detection Terminal")
st.markdown("""
Predict whether a message is **Spam** or **Ham (Legitimate)** using a fine-tuned DistilBERT model.
""")

with st.sidebar:
    st.header("Settings")
    st.info("This model uses DistilBERT for high-speed sequence classification.")
    if st.button("Clear Cache"):
        st.cache_resource.clear()
        st.rerun()

# --- INPUT AREA ---
new_message = st.text_area("Enter your message below:", height=150, placeholder="Paste email or SMS content here...")

if st.button("Analyze Message", type="primary"):
    if not new_message.strip():
        st.warning("Please enter some text first!")
    else:
        # 3. Prediction Logic
        inputs = tokenizer(new_message, return_tensors="pt", truncation=True, padding=True, max_length=256)

        with torch.no_grad():
            outputs = model(**inputs)
            predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
            
        predicted_class = torch.argmax(predictions).item()
        confidence = predictions[0][predicted_class].item()

        # --- RESULTS DISPLAY ---
        st.divider()
        
        col1, col2 = st.columns(2)
        
        with col1:
            if predicted_class == 1:
                st.error("### Result: 🚨 SPAM")
            else:
                st.success("### Result: ✅ HAM")
        
        with col2:
            st.metric("Confidence Score", f"{confidence:.2%}")

        # Visualizing the distribution
        st.progress(confidence if predicted_class == 1 else (1 - confidence))
        st.caption("Probability scale (Spam is closer to 100%)")

# --- FOOTER ---
st.markdown("---")
st.caption("Built with Streamlit & Hugging Face Transformers")