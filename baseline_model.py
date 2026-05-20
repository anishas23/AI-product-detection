# =============================================================
# FILE: baseline_model.py
# PURPOSE: Train a TF-IDF + Logistic Regression classifier
#          on CLEAN ENGLISH product descriptions.
#          This is our "baseline" — works well on English,
#          but will FAIL on Hinglish (we prove this next).
# =============================================================

import pandas as pd
import numpy as np
import pickle
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ---------------------------------------------------------------
# WHAT IS TF-IDF?
# ---------------------------------------------------------------
# TF-IDF stands for Term Frequency - Inverse Document Frequency.
# Simple explanation:
#   - TF  = how often a word appears in THIS product description
#   - IDF = how rare that word is across ALL descriptions
#   - TF-IDF = words that appear often HERE but rarely elsewhere
#              are given HIGH importance (e.g. "inverter" or "refrigerator")
#   - Common words like "the", "is", "and" get LOW importance
#
# It converts text into a numerical vector (a list of numbers)
# that the Logistic Regression model can learn from.
# ---------------------------------------------------------------


# ---------------------------------------------------------------
# STEP 1: Load cleaned dataset
# ---------------------------------------------------------------

def load_data(filepath="cleaned_dataset.csv"):
    if not os.path.exists(filepath):
        print("[ERROR] cleaned_dataset.csv not found.")
        print("Please run dataset.py first.")
        return None, None

    df = pd.read_csv(filepath)
    print(f"[INFO] Loaded {len(df)} rows")
    print(f"[INFO] Categories: {df['category'].unique().tolist()}")

    X = df["clean_description"].tolist()   # input: product text
    y = df["category"].tolist()            # output: category label

    return X, y


# ---------------------------------------------------------------
# STEP 2: Split into training and testing sets
# ---------------------------------------------------------------

def split_data(X, y, test_size=0.2, random_state=42):
    """
    80% of data is used to TRAIN the model.
    20% is kept HIDDEN for TESTING (model has never seen this).
    random_state=42 ensures same split every time you run.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y    # ensures equal proportion of each category
    )
    print(f"[INFO] Training samples: {len(X_train)}")
    print(f"[INFO] Testing samples:  {len(X_test)}")
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------
# STEP 3: Convert text to numbers using TF-IDF
# ---------------------------------------------------------------

def build_tfidf_vectorizer(X_train):
    """
    Fits TF-IDF on training data only.
    We NEVER fit on test data — that would be "cheating".
    """
    vectorizer = TfidfVectorizer(
        max_features=10000,    # use top 10,000 most important words
        ngram_range=(1, 2),    # consider single words AND word pairs
        stop_words="english",  # remove common English words (the, is, and)
        min_df=2               # ignore words that appear in fewer than 2 docs
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    print(f"[INFO] TF-IDF vocabulary size: {len(vectorizer.vocabulary_)}")
    return vectorizer, X_train_vec


# ---------------------------------------------------------------
# STEP 4: Train the Logistic Regression classifier
# ---------------------------------------------------------------

def train_classifier(X_train_vec, y_train):
    """
    Logistic Regression is a simple but powerful classification algorithm.
    It learns: "which words are most associated with each category?"
    For example: 'inverter', 'ton', 'split' → Electronics (AC)
                 'washing', 'drum', 'rpm'   → Household
    """
    print("[INFO] Training Logistic Regression classifier...")

    clf = LogisticRegression(
        max_iter=1000,      # maximum training iterations
        C=1.0,              # regularization strength
        random_state=42,
        multi_class="auto"  # handles multiple categories automatically
    )
    clf.fit(X_train_vec, y_train)
    print("[INFO] Training complete.")
    return clf


# ---------------------------------------------------------------
# STEP 5: Evaluate the model on test set
# ---------------------------------------------------------------

def evaluate_model(clf, vectorizer, X_test, y_test, label="Baseline (English)"):
    """
    Evaluates the trained model.
    Returns accuracy and prints a full classification report.
    """
    print(f"\n{'='*50}")
    print(f"EVALUATION: {label}")
    print(f"{'='*50}")

    # Transform test data using the SAME vectorizer (do not re-fit)
    X_test_vec = vectorizer.transform(X_test)

    # Predict categories
    y_pred = clf.predict(X_test_vec)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Accuracy: {accuracy * 100:.2f}%")
    print("\nDetailed Report:")
    print(classification_report(y_test, y_pred))

    return accuracy, y_pred


# ---------------------------------------------------------------
# STEP 6: Save the trained model and vectorizer to disk
# ---------------------------------------------------------------
# We save both so we can load them later in other files
# without retraining every time.

def save_model(clf, vectorizer, model_path="baseline_model.pkl", vec_path="tfidf_vectorizer.pkl"):
    with open(model_path, "wb") as f:
        pickle.dump(clf, f)
    with open(vec_path, "wb") as f:
        pickle.dump(vectorizer, f)
    print(f"\n[INFO] Model saved to: {model_path}")
    print(f"[INFO] Vectorizer saved to: {vec_path}")


def load_model(model_path="baseline_model.pkl", vec_path="tfidf_vectorizer.pkl"):
    with open(model_path, "rb") as f:
        clf = pickle.load(f)
    with open(vec_path, "rb") as f:
        vectorizer = pickle.load(f)
    print("[INFO] Model and vectorizer loaded.")
    return clf, vectorizer


# ---------------------------------------------------------------
# STEP 7: Predict a single product title (for demos)
# ---------------------------------------------------------------

def predict_single(title, clf, vectorizer):
    """
    Takes a single product title string,
    returns the predicted category and confidence score.
    """
    import re
    cleaned = re.sub(r'[^a-z0-9\s]', ' ', title.lower()).strip()
    vec = vectorizer.transform([cleaned])
    prediction = clf.predict(vec)[0]
    probabilities = clf.predict_proba(vec)[0]
    confidence = max(probabilities) * 100

    return prediction, confidence


# ---------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------

if __name__ == "__main__":
    # Load data
    X, y = load_data("cleaned_dataset.csv")

    if X is None:
        exit()

    # Split
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Vectorize
    vectorizer, X_train_vec = build_tfidf_vectorizer(X_train)

    # Train
    clf = train_classifier(X_train_vec, y_train)

    # Evaluate on English test set
    accuracy, y_pred = evaluate_model(clf, vectorizer, X_test, y_test)

    # Save model
    save_model(clf, vectorizer)

    # Quick demo on clean English titles
    print("\n--- Quick Demo: English titles ---")
    test_titles = [
        "1.5 ton split inverter air conditioner with copper condenser",
        "6 kg fully automatic top load washing machine",
        "250 litre double door frost free refrigerator",
        "tower fan with remote control and timer",
        "1200 mm ceiling fan with energy saving motor"
    ]
    for title in test_titles:
        pred, conf = predict_single(title, clf, vectorizer)
        print(f"  '{title[:55]}...' → {pred} ({conf:.1f}% confidence)")

    print("\n[DONE] Baseline model ready. Now run: hinglish_test_data.py")