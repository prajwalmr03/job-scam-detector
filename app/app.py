import re
from pathlib import Path

import joblib
import numpy as np
import streamlit as st

MODELS = Path(__file__).resolve().parent.parent / "models"


@st.cache_resource
def load_models():
    tfidf = joblib.load(MODELS / "tfidf.pkl")
    svm = joblib.load(MODELS / "svm.pkl")
    return tfidf, svm


def clean(t):
    t = re.sub(r"&amp;|&[a-z]+;", " ", t)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"http\S+", " ", t)
    t = re.sub(r"\s+", " ", t)
    return t.lower().strip()


tfidf, svm = load_models()

st.title("Job Scam Detector")
st.write("Paste a job posting (title, company details, description, requirements) and check if it looks fake.")

text = st.text_area("Job posting text", height=300)

if st.button("Check posting"):
    if len(text.split()) < 20:
        st.warning("Please paste a longer posting (at least 20 words).")
    else:
        vec = tfidf.transform([clean(text)])
        score = float(svm.decision_function(vec)[0])
        risk = 1 / (1 + np.exp(-2 * score))  # rough 0-1 risk estimate

        if score > 0:
            st.error(f"Likely FAKE. Risk score: {risk:.0%}")
        else:
            st.success(f"Looks REAL. Risk score: {risk:.0%}")
        st.caption("The score is a rough estimate from the SVM, not a guarantee. Always verify the company independently.")
                # words that pushed the score toward FAKE or REAL
        feature_names = tfidf.get_feature_names_out()
        contrib = vec.multiply(svm.coef_[0]).tocoo()
        pairs = sorted(zip(contrib.col, contrib.data), key=lambda x: x[1])
        fake_words = [feature_names[i] for i, v in reversed(pairs) if v > 0][:8]
        real_words = [feature_names[i] for i, v in pairs if v < 0][:8]

        st.subheader("Why this result?")
        st.write("**Words pushing toward FAKE:** " + (", ".join(fake_words) or "none"))
        st.write("**Words pushing toward REAL:** " + (", ".join(real_words) or "none"))