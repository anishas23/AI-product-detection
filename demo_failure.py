# =============================================================
# FILE: demo_failure.py
# PURPOSE: Feed Hinglish titles to the BASELINE (English-only)
#          model and SHOW that it fails badly.
#          This is the "proof of problem" section of your project.
# =============================================================

import pandas as pd
import pickle
import re
import os


# ---------------------------------------------------------------
# Load baseline model
# ---------------------------------------------------------------

def load_model():
    if not os.path.exists("baseline_model.pkl"):
        print("[ERROR] baseline_model.pkl not found. Run baseline_model.py first.")
        return None, None

    with open("baseline_model.pkl", "rb") as f:
        clf = pickle.load(f)
    with open("tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    print("[INFO] Baseline model loaded.")
    return clf, vectorizer


# ---------------------------------------------------------------
# Predict on Hinglish titles (NO TRANSLATION — raw Hinglish)
# ---------------------------------------------------------------

def predict_hinglish_baseline(titles, clf, vectorizer):
    """
    Runs the baseline model directly on raw Hinglish titles.
    No translation. This shows how badly it fails.
    """
    results = []

    for title in titles:
        # Same basic cleaning as training (but Hindi words remain unknown)
        cleaned = re.sub(r'[^a-z0-9\s]', ' ', title.lower()).strip()
        vec = vectorizer.transform([cleaned])
        prediction = clf.predict(vec)[0]
        proba = clf.predict_proba(vec)[0]
        confidence = max(proba) * 100
        results.append({
            "title": title,
            "predicted_category": prediction,
            "confidence": round(confidence, 1)
        })

    return results


# ---------------------------------------------------------------
# Compare predictions to true labels
# ---------------------------------------------------------------

def evaluate_baseline_on_hinglish(df_hinglish, clf, vectorizer):
    """
    Evaluates baseline accuracy on Hinglish titles.
    Prints a clear before/after comparison.
    """
    titles = df_hinglish["title"].tolist()
    true_labels = df_hinglish["true_category"].tolist()

    results = predict_hinglish_baseline(titles, clf, vectorizer)

    correct = 0
    total = len(results)

    print("\n" + "="*70)
    print("BASELINE MODEL PERFORMANCE ON HINGLISH TITLES")
    print("="*70)
    print(f"{'Title (truncated)':<45} {'True':>12} {'Predicted':>12} {'Conf%':>7} {'OK?':>4}")
    print("-"*70)

    failed_examples = []
    correct_examples = []

    for i, (result, true_label) in enumerate(zip(results, true_labels)):
        is_correct = result["predicted_category"] == true_label
        if is_correct:
            correct += 1
            correct_examples.append((result["title"], true_label, result["confidence"]))
        else:
            failed_examples.append((result["title"], true_label,
                                    result["predicted_category"], result["confidence"]))

        status = "✓" if is_correct else "✗"
        print(f"  {result['title'][:43]:<43} {true_label:>12} "
              f"{result['predicted_category']:>12} {result['confidence']:>6.1f}% {status:>3}")

    accuracy = (correct / total) * 100

    print("-"*70)
    print(f"\nBASELINE ACCURACY ON HINGLISH: {correct}/{total} = {accuracy:.1f}%")
    print()

    # Show most embarrassing failures
    print("TOP FAILURE CASES (where model was WRONG):")
    print("-"*50)
    for title, true, pred, conf in failed_examples[:5]:
        print(f"  Title:     '{title[:60]}'")
        print(f"  True:      {true}")
        print(f"  Predicted: {pred}  ({conf:.1f}% confidence)")
        print()

    return accuracy, failed_examples


# ---------------------------------------------------------------
# Print Out-of-Vocabulary analysis
# ---------------------------------------------------------------

def show_oov_analysis(titles, vectorizer):
    """
    Shows which Hindi/Hinglish words the model has NEVER seen.
    These are the "Out of Vocabulary" (OOV) words — the core problem.
    """
    known_vocab = set(vectorizer.vocabulary_.keys())
    all_unknown = []

    print("OUT-OF-VOCABULARY (OOV) ANALYSIS")
    print("(Words in Hinglish titles that the model has never seen)")
    print("-"*50)

    for title in titles[:8]:
        words = re.sub(r'[^a-z0-9\s]', ' ', title.lower()).split()
        unknown = [w for w in words if w not in known_vocab and len(w) > 2]
        if unknown:
            print(f"  Title: '{title[:55]}'")
            print(f"  Unknown words: {unknown}")
            all_unknown.extend(unknown)
            print()

    # Show most common unknown words
    from collections import Counter
    common_unknown = Counter(all_unknown).most_common(10)
    print("Most frequently UNKNOWN Hindi/Hinglish words:")
    for word, count in common_unknown:
        print(f"  '{word}' — appeared {count} time(s) — model has NO IDEA what this means")


# ---------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------

if __name__ == "__main__":
    # Load baseline model
    clf, vectorizer = load_model()
    if clf is None:
        exit()

    # Load Hinglish test set
    if not os.path.exists("hinglish_test_set.csv"):
        print("[ERROR] hinglish_test_set.csv not found. Run hinglish_test_data.py first.")
        exit()

    df_hinglish = pd.read_csv("hinglish_test_set.csv")
    print(f"[INFO] Loaded {len(df_hinglish)} Hinglish test examples")

    # Evaluate baseline on Hinglish
    accuracy, failures = evaluate_baseline_on_hinglish(df_hinglish, clf, vectorizer)

    # Show OOV analysis
    print("\n" + "="*70)
    show_oov_analysis(df_hinglish["title"].tolist(), vectorizer)

    print("\n" + "="*70)
    print("CONCLUSION:")
    print(f"  The baseline model achieves only {accuracy:.1f}% on Hinglish titles.")
    print("  This PROVES the problem: English-only models fail on code-mixed text.")
    print("  Next step: run translate_pipeline.py to see the improvement.")
    print("="*70)

    print("\n[DONE] Problem demonstrated. Now run: translate_pipeline.py")