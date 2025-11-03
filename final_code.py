# Importing Libraries
import streamlit as st
import pickle
from tensorflow.keras.models import load_model
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# NLTK Setup
nltk.download('stopwords')
nltk.download('wordnet')
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# Text Cleaning Function
def clean_text(text):
    t = str(text).lower()
    t = re.sub(r'http\S+|www\S+|https\S+', '', t)
    t = re.sub(r'<.*?>', '', t)
    t = re.sub(r'@\w+|#', '', t)
    t = re.sub(r'[^a-zA-Z\s]', ' ', t)
    t = re.sub(r'\s+', ' ', t).strip()
    return ' '.join([lemmatizer.lemmatize(w) for w in t.split() if w not in stop_words])

# Load Model & Vectorizer
model = load_model("toxic_comment_model.h5")
with open("tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# Streamlit Config
st.set_page_config(page_title="Toxic Comment Detector", page_icon="🛡️", layout="wide")

# Custom CSS
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #f5f7fa, #c3cfe2); 
    font-family: 'Segoe UI', sans-serif;
}
.stButton>button {
    width: 60% !important;
    background-color: white;
    color: black;
    font-size: 22px; 
    padding: 12px 0;
    border-radius: 10px;
    border: 2px solid black;
    transition: all 0.3s ease;
}
.stButton>button:hover {
    background-color: #5682e0;
    color: white;
    border-color: #5682e0;
}
textarea {
    font-size: 20px;
    font-weight: bold;
    width: 100% !important;
}
h1, h2, h3, h4 {
    text-align: center;
}
.progress-container {
    width: 100%;
    background-color: #ddd;
    border-radius: 25px;
    margin-left: auto;
    margin-right: auto;
    border: 2px solid black;
}
.progress-bar {
    height: 30px;
    font-size: 26px;
    border-radius: 21px;
    text-align: center;
    color: white;
    line-height: 30px;
}
.footer {
    text-align: center;
    color: #555;
    padding: 10px;
    font-size: 14px;
    border-top: 1px solid #ccc;
    margin-top: 50px;
}
</style>
""", unsafe_allow_html=True)

# Session State
if "history" not in st.session_state:
    st.session_state.history = []

# Title & Input
st.markdown("<h1>Toxic Comment Detector</h1>", unsafe_allow_html=True)
st.markdown("<h3>Enter a comment below to check if it's toxic or not:</h3>", unsafe_allow_html=True)

# Centered text area
col1, col2, col3 = st.columns([1,2,1])
with col2:
    user_input = st.text_area("", height=150, key="user_input")

# Callback function to safely reset
def reset_all():
    st.session_state.user_input = ""
    st.session_state.history = []

# Buttons: Predict and Reset (side by side, slightly shifted right)
col_empty1, col_predict, col_reset, col_empty2 = st.columns([4,3,3,3])

with col_predict:
    if st.button("Predict"):
        if not user_input.strip():
            st.warning("Please enter a comment first........")
        else:
            with st.spinner("Predicting..."):
                cleaned_input = clean_text(user_input)
                input_vec = vectorizer.transform([cleaned_input]).toarray()
                pred_prob = float(model.predict(input_vec)[0][0])
                pred_label = "Toxic Comment" if pred_prob >= 0.5 else "Non-Toxic Comment"
                color = "red" if pred_label=="Toxic Comment" else "green"

                # Show Prediction
                st.markdown(f"<h3 style='color:{color};'>{pred_label}</h3>", unsafe_allow_html=True)

                # Custom progress bar (full width like original)
                st.markdown(f"""
                <div class="progress-container">
                    <div class="progress-bar" style="width:{pred_prob*100}%; background-color:{color};">
                        {pred_prob*100:.2f}%
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Save history (max 5)
                st.session_state.history.insert(0, (user_input, pred_label, f"{pred_prob*100:.2f}%"))
                st.session_state.history = st.session_state.history[:5]

with col_reset:
    st.button("Reset", on_click=reset_all)

# Show Prediction History
if st.session_state.history:
    st.markdown("<h3>Past Predictions:</h3>", unsafe_allow_html=True)
    for i, (comment, label, prob) in enumerate(st.session_state.history):
        color = "red" if label=="Toxic Comment" else "green"
        st.markdown(f"{i+1}. <b>{comment}</b> → <span style='color:{color};'>{label} ({prob})</span>", unsafe_allow_html=True)

# Footer
st.markdown("""
<div class="footer">
    &copy; 2025, Toxic Comment Detector | Developed By: Abhay Patial & Sudhanshu Gandhi.
</div>
""", unsafe_allow_html=True)