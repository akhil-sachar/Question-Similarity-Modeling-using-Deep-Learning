import streamlit as st
import pickle
import re
import keras
import unicodedata
import contractions
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from model_utils import load_quora_model

MAX_SEQ_LEN = 60

st.set_page_config(
    page_title="Quora Duplicate Detector",
    page_icon="🔍",
    layout="centered"
)

st.markdown("""
<style>
.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: 800;
}
.subtitle {
    text-align: center;
    color: #666;
    font-size: 18px;
    margin-bottom: 30px;
}
.result-box {
    padding: 25px;
    border-radius: 18px;
    background-color: #f7f7f9;
    border: 1px solid #ddd;
    text-align: center;
}
.score {
    font-size: 32px;
    font-weight: 800;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">Quora Duplicate Detector</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Enter two questions and check whether they mean the same thing</div>',
    unsafe_allow_html=True
)

@st.cache_resource
def load_assets():

    model = load_quora_model("best_model.keras")

    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    return model, tokenizer
model, tokenizer = load_assets()

def clean_text(text):
    text = str(text).lower()
    text = contractions.fix(text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)

    text = unicodedata.normalize("NFKD", text).encode(
        "ascii", "ignore"
    ).decode("utf-8", "ignore")

    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text

def predict_duplicate(q1, q2):
    q1 = clean_text(q1)
    q2 = clean_text(q2)

    seq1 = tokenizer.texts_to_sequences([q1])
    seq2 = tokenizer.texts_to_sequences([q2])

    pad1 = pad_sequences(seq1, maxlen=MAX_SEQ_LEN)
    pad2 = pad_sequences(seq2, maxlen=MAX_SEQ_LEN)

    prediction = model.predict([pad1, pad2], verbose=0)[0][0]

    return float(prediction)

with st.container():
    q1 = st.text_area(
        "Question 1",
        placeholder="Example: How can I learn machine learning?",
        height=120
    )

    q2 = st.text_area(
        "Question 2",
        placeholder="Example: What is the best way to study ML?",
        height=120
    )

    threshold = st.slider(
        "Duplicate threshold",
        min_value=0.1,
        max_value=0.9,
        value=0.5,
        step=0.05
    )

    check = st.button("Check Duplicate", use_container_width=True)

if check:
    if q1.strip() == "" or q2.strip() == "":
        st.warning("Please enter both questions.")
    else:
        with st.spinner("Analyzing questions..."):
            score = predict_duplicate(q1, q2)

        st.divider()

        st.markdown('<div class="result-box">', unsafe_allow_html=True)

        st.markdown(f'<div class="score">{score:.2%}</div>', unsafe_allow_html=True)
        st.write("Duplicate probability")

        st.progress(score)

        if score >= threshold:
            st.success("These questions are likely duplicates.")
        else:
            st.error("These questions are not likely duplicates.")

        st.markdown("</div>", unsafe_allow_html=True)