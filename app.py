"""
Fresher-Friendly Sentiment Analysis App using Streamlit
------------------------------------------------------
Features:
1. Upload CSV (text + label) or use demo dataset.
2. Train a machine learning model (TF-IDF + chosen classifier).
3. See accuracy, classification report, confusion matrix.
4. Predict single text sentiment interactively.
5. Predict batch sentiments from CSV.
6. Download trained model.

How to run:
-----------
1. Install requirements: pip install -r requirements.txt
2. Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import re
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import nltk
from nltk.corpus import stopwords

# Download stopwords if not present
nltk.download('stopwords', quiet=True)
STOPWORDS = set(stopwords.words("english"))

# Function to clean text
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)  # remove urls
    text = re.sub(r'[^a-z0-9\s]', ' ', text)     # remove punctuation
    text = re.sub(r'\s+', ' ', text).strip()     # remove extra spaces
    return text

# Demo dataset if user doesn't upload
def load_demo_data():
    demo = [
        ("I loved the movie, it was fantastic!", "positive"),
        ("The film was terrible and I hated it.", "negative"),
        ("It was okay — not bad, not great.", "neutral"),
        ("Absolutely amazing acting!", "positive"),
        ("Worst experience ever.", "negative")
    ]
    return pd.DataFrame(demo, columns=["text", "label"])

# Build ML pipeline
def build_pipeline(model_choice, C=1.0, max_features=None, n_estimators=100):
    vectorizer = TfidfVectorizer(
        preprocessor=clean_text,
        stop_words=STOPWORDS,
        max_features=max_features,
        ngram_range=(1,2)
    )
    if model_choice == "LogisticRegression":
        model = LogisticRegression(C=C, max_iter=1000)
    elif model_choice == "LinearSVC":
        model = LinearSVC(C=C, max_iter=1000)
    elif model_choice == "RandomForest":
        model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
    else:
        model = LogisticRegression(C=C, max_iter=1000)

    return Pipeline([("tfidf", vectorizer), ("clf", model)])

# Plot confusion matrix
def plot_confusion_matrix(cm, labels):
    fig, ax = plt.subplots()
    ax.imshow(cm, cmap=plt.cm.Blues)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max()/2 else "black")
    ax.set_ylabel('True label')
    ax.set_xlabel('Predicted label')
    return fig

# Streamlit UI starts
st.title("📊 Sentiment Analysis App")
st.write("Upload a dataset or use demo data to train and test sentiment analysis models.")

# Upload section
file = st.file_uploader("Upload CSV with 'text' and 'label' columns", type=["csv"])
if file:
    df = pd.read_csv(file)
    st.success("File uploaded successfully!")
else:
    st.info("Using demo dataset.")
    df = load_demo_data()

if st.checkbox("Show dataset sample"):
    st.write(df.head())

# Model configuration
st.sidebar.header("Model Settings")
model_choice = st.sidebar.selectbox("Choose Model", ["LogisticRegression", "LinearSVC", "RandomForest"])
max_features = st.sidebar.selectbox("Max Features", [None, 2000, 5000])
C = st.sidebar.slider("Regularization C", 0.1, 5.0, 1.0)
n_estimators = st.sidebar.slider("n_estimators (RandomForest)", 50, 300, 100)
test_size = st.sidebar.slider("Test Size", 0.1, 0.5, 0.2)

# Train model
if st.button("Train Model"):
    X_train, X_test, y_train, y_test = train_test_split(df["text"], df["label"], test_size=test_size, random_state=42)
    pipeline = build_pipeline(model_choice, C, max_features, n_estimators)
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    st.write(f"**Accuracy:** {acc:.2f}")
    st.text("Classification Report:")
    st.text(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred, labels=np.unique(y_test))
    fig = plot_confusion_matrix(cm, np.unique(y_test))
    st.pyplot(fig)

    # Save trained model
    joblib.dump(pipeline, "sentiment_model.joblib")
    with open("sentiment_model.joblib", "rb") as f:
        st.download_button("Download Model", f, "sentiment_model.joblib")

    st.session_state["model"] = pipeline

# Single prediction
if "model" in st.session_state:
    user_input = st.text_input("Enter text to analyze sentiment")
    if st.button("Predict Sentiment"):
        pred = st.session_state["model"].predict([user_input])[0]
        st.write(f"**Predicted Sentiment:** {pred}")
