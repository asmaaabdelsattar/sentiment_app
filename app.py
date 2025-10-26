import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import joblib
import numpy as np

# ===============================
# Load Model and Preprocessing Tools
# ===============================
@st.cache_resource
def load_all():
    model = load_model("sentiment_lstm_model_inference.h5", compile=False)
    tokenizer = joblib.load("tokenizer.pkl")
    label_encoder = joblib.load("label_encoder.pkl")
    return model, tokenizer, label_encoder

model, tokenizer, label_encoder = load_all()

# Must match training value
MAX_SEQ_LEN = 50

# ===============================
# Streamlit App UI
# ===============================
st.set_page_config(page_title="Sentiment Analysis", page_icon="🧠", layout="centered")

st.title("🧠 Sentiment Analysis App")
st.write("Enter a sentence below and I’ll predict whether it’s **Positive**, **Negative**, or **Neutral** 💬")

# Input text
text_input = st.text_area("✏️ Type your text here:", height=150)

if st.button("🔍 Analyze Sentiment"):
    if not text_input.strip():
        st.warning("Please enter some text first!")
    else:
        # Tokenize and pad input
        seq = tokenizer.texts_to_sequences([text_input])
        padded = pad_sequences(seq, maxlen=MAX_SEQ_LEN, padding='post', truncating='post')

        # Predict
        prediction = model.predict(padded)
        predicted_class = np.argmax(prediction, axis=1)[0]
        sentiment = label_encoder.inverse_transform([predicted_class])[0]

        # Display result
        st.subheader("🎯 Sentiment Result:")
        if sentiment.lower() == "positive":
            st.success("✅ Positive Sentiment")
        elif sentiment.lower() == "negative":
            st.error("❌ Negative Sentiment")
        else:
            st.info("😐 Neutral Sentiment")

        # Optionally show raw probabilities
        st.write("**Prediction Confidence:**")
        for label, prob in zip(label_encoder.classes_, prediction[0]):
            st.write(f"- {label}: {prob:.4f}")

# Footer
st.markdown("---")
st.caption("Built with 🧠 LSTM + Streamlit")
