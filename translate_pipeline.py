# =============================================================
# FILE: translate_pipeline.py
# PURPOSE: Improved Hinglish → English → Category pipeline
#
# THE 3-STEP PIPELINE (this is the core of your project):
#
#   Step 1 — EXPAND ABBREVIATIONS
#             "erphne tru wrlss" → "earphone true wireless"
#             "lptop i5 8gb"     → "laptop i5 8gb"
#             This fixes the "abbreviation" type of Hinglish.
#
#   Step 2 — TRANSLATE TO ENGLISH
#             "thanda karne wala machine" → "cooling machine"
#             This fixes the "Hindi words" type of Hinglish.
#
#   Step 3 — KEYWORD NORMALISATION
#             "photo taking machine" → "camera digital photo"
#             "led display machine"  → "television LED smart"
#             Google Translate gives natural English but not the
#             technical vocabulary the TF-IDF model was trained on.
#             We map common translated phrases to model-known keywords.
#
# =============================================================

import pandas as pd
import pickle
import re
import os
import time

from deep_translator import GoogleTranslator


# ================================================================
# STEP 1: ABBREVIATION EXPANDER
# ================================================================
# Maps common abbreviated tokens to their full English form.
# These are the patterns seen in "Type 3" Hinglish titles.

ABBREVIATION_MAP = {
    # Electronics — phones
    "smrtphn":  "smartphone",
    "smtphn":   "smartphone",
    "mbl":      "mobile",
    "phn":      "phone",
    "phne":     "phone",
    "cmra":     "camera",
    "camra":    "camera",
    "btry":     "battery",
    "bttry":    "battery",
    "chrgng":   "charging",
    "chrging":  "charging",
    "chrgr":    "charger",
    "strg":     "storage",
    "scrn":     "screen",
    "dsply":    "display",
    "prcesr":   "processor",
    "procesr":  "processor",
    "andrd":    "android",
    "ntflx":    "netflix",
    "nw":       "new",
    "mdl":      "model",

    # Electronics — laptops
    "lptop":    "laptop",
    "cmptr":    "computer",
    "cmputer":  "computer",
    "gming":    "gaming",
    "gmng":     "gaming",
    "prformance": "performance",
    "ssd":      "ssd",
    "win11":    "windows11",
    "win10":    "windows10",
    "lght":     "lightweight",
    "lghtwght": "lightweight",

    # Electronics — earphones/audio
    "erphne":   "earphone",
    "earphn":   "earphone",
    "erphone":  "earphone",
    "earbds":   "earbuds",
    "hdphnes":  "headphones",
    "hdphn":    "headphone",
    "wirlss":   "wireless",
    "wrlss":    "wireless",
    "nois":     "noise",
    "cncl":     "cancelling",
    "cncllng":  "cancelling",
    "tru":      "true",
    "blutooth": "bluetooth",
    "blth":     "bluetooth",
    "sndr":     "sound",

    # Electronics — TV
    "smrt":     "smart",
    "reslutn":  "resolution",
    "rsltn":    "resolution",

    # Household — appliances
    "wshing":   "washing",
    "wshng":    "washing",
    "wshg":     "washing",
    "mchn":     "machine",
    "mchne":    "machine",
    "mchna":    "machine",
    "auto":     "automatic",
    "lod":      "load",
    "kpde":     "clothes",
    "dhne":     "washing",
    "mchne":    "machine",
    "thnd":     "cooling",
    "krne":     "doing",
    "wla":      "type",
    "invtr":    "inverter",
    "invter":   "inverter",
    "coppr":    "copper",
    "copr":     "copper",
    "enrgy":    "energy",
    "savng":    "saving",
    "svng":     "saving",
    "pnkh":     "fan",
    "pnkha":    "fan",
    "tble":     "table",
    "typ":      "type",
    "spd":      "speed",
    "rmot":     "remote",
    "cntrl":    "control",
    "contrl":   "control",
    "clng":     "ceiling",
    "ceilng":   "ceiling",
    "enegry":   "energy",
    "savng":    "saving",
    "mottr":    "motor",
    "frj":      "refrigerator",
    "frij":     "refrigerator",
    "rfrigerator": "refrigerator",
    "dbl":      "double",
    "dr":       "door",
    "frst":     "frost",
    "fr":       "free",
    "fst":      "fast",
    "wht":      "white",
    "dsrt":     "desert",
    "coolr":    "cooler",
    "wtr":      "water",
    "tnk":      "tank",
    "remot":    "remote",
    "contrl":   "control",
    "gd":       "good",
    "towr":     "tower",
    "oscillatn": "oscillation",
    "timr":     "timer",
}


def expand_abbreviations(text):
    """
    Replaces abbreviated tokens with their full English form.
    Works token by token so it doesn't break normal words.
    """
    tokens = text.lower().split()
    expanded = []
    for token in tokens:
        # Strip punctuation from token for lookup, then restore
        clean_tok = re.sub(r'[^a-z0-9]', '', token)
        if clean_tok in ABBREVIATION_MAP:
            expanded.append(ABBREVIATION_MAP[clean_tok])
        else:
            expanded.append(token)
    result = ' '.join(expanded)
    return result


# ================================================================
# STEP 2: TRANSLATION
# ================================================================

def translate_to_english(text, src_lang="auto", delay=0.3):
    """Translates Hinglish/Hindi text to English using Google Translate."""
    try:
        translator = GoogleTranslator(source=src_lang, target="en")
        translated = translator.translate(text)
        time.sleep(delay)
        return translated if translated else text
    except Exception as e:
        print(f"  [WARNING] Translation failed: {e}")
        return text


# ================================================================
# STEP 3: KEYWORD NORMALISER
# ================================================================
# After translation, Google gives natural English like:
#   "photo taking machine" — but model was trained on "camera"
#   "LED display machine"  — but model was trained on "television"
#   "small computer"       — ambiguous (phone or laptop?)
#
# This step injects the precise technical keywords the
# TF-IDF model recognises, alongside the translated text.

KEYWORD_INJECTION = [
    # Pattern in translated text → keywords to append
    (r'photo.{0,15}(machine|device|gadget)',        "camera digital photography"),
    (r'(taking|click|capture).{0,10}(photo|image)', "camera digital"),
    (r'(led|lcd).{0,10}(display|screen|machine)',   "television LED smart TV"),
    (r'(display|screen).{0,10}(machine|device)',    "television monitor screen"),
    (r'(watch|view).{0,10}(movie|video|screen)',    "television smart TV"),
    (r'small.{0,10}computer',                       "laptop notebook computer"),
    (r'(portable|light).{0,10}computer',            "laptop notebook"),
    (r'(study|work).{0,10}computer',                "laptop notebook"),
    (r'handheld.{0,10}computer',                    "smartphone mobile phone"),
    (r'(talk|call|selfie).{0,10}device',            "smartphone mobile phone"),
    (r'(ear|listen).{0,10}(device|gadget|music)',   "earphone headphone audio"),
    (r'bluetooth.{0,10}(device|music|audio)',       "earphone bluetooth wireless"),
    (r'(cooling|cool).{0,10}(machine|device)',      "air conditioner refrigerator"),
    (r'clothes.{0,10}(wash|clean|machine)',         "washing machine laundry"),
    (r'(wash|laundry).{0,10}(machine|clothes)',     "washing machine"),
    (r'(ceiling|table|tower).{0,10}(fan|air)',      "fan electric household"),
]


def inject_keywords(translated_text):
    """
    Appends technical keywords to translated text so the
    TF-IDF model has stronger signals to classify from.
    """
    text_lower = translated_text.lower()
    extra_keywords = []

    for pattern, keywords in KEYWORD_INJECTION:
        if re.search(pattern, text_lower):
            extra_keywords.append(keywords)

    if extra_keywords:
        enriched = translated_text + " " + " ".join(extra_keywords)
        return enriched
    return translated_text


# ================================================================
# FULL PIPELINE: Expand → Translate → Inject → Clean
# ================================================================

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def run_full_pipeline(title):
    """
    Runs the complete 3-step pipeline on a single title.
    Returns a dict with all intermediate steps for transparency.
    """
    # Step 1: Expand abbreviations
    after_expand = expand_abbreviations(title)

    # Step 2: Translate to English
    after_translate = translate_to_english(after_expand)

    # Step 3: Inject technical keywords
    after_inject = inject_keywords(after_translate)

    # Step 4: Clean for model input
    final = clean_text(after_inject)

    return {
        "original":        title,
        "after_expand":    after_expand,
        "after_translate": after_translate,
        "after_inject":    after_inject,
        "final_input":     final,
    }


# ================================================================
# PROCESS FULL DATASET WITH CACHING
# ================================================================

def process_dataset(df_hinglish, cache_path="translated_cache.csv"):
    """
    Runs the full pipeline on all titles.
    Caches results so re-runs are instant.
    """
    if os.path.exists(cache_path):
        print(f"[INFO] Found cached results at: {cache_path}")
        df_cached = pd.read_csv(cache_path)
        print(f"[INFO] Loaded {len(df_cached)} cached entries")
        return df_cached

    print(f"[INFO] Processing {len(df_hinglish)} titles through 3-step pipeline...")
    print("[INFO] This may take 2-3 minutes. Please wait...\n")

    rows = []
    for i, row in df_hinglish.iterrows():
        result = run_full_pipeline(row["title"])
        result["true_category"] = row["true_category"]

        print(f"  [{i+1}/{len(df_hinglish)}]")
        print(f"    Original   : '{row['title'][:60]}'")
        print(f"    Expanded   : '{result['after_expand'][:60]}'")
        print(f"    Translated : '{result['after_translate'][:60]}'")
        print(f"    + Keywords : '{result['after_inject'][:70]}'")
        print()

        rows.append(result)

    df_processed = pd.DataFrame(rows)
    df_processed.to_csv(cache_path, index=False)
    print(f"[INFO] Results cached to: {cache_path}")
    return df_processed


# ================================================================
# PREDICT AND COMPARE
# ================================================================

def predict_batch(texts, clf, vectorizer):
    cleaned = [clean_text(t) for t in texts]
    vecs = vectorizer.transform(cleaned)
    preds = clf.predict(vecs)
    probas = clf.predict_proba(vecs)
    confs = [round(max(p) * 100, 1) for p in probas]
    return preds.tolist(), confs


def run_comparison(df_hinglish, df_processed, clf, vectorizer):
    """
    Compares baseline (raw Hinglish) vs improved (full pipeline).
    """
    true_labels = df_hinglish["true_category"].tolist()

    # Baseline: raw Hinglish, no processing
    baseline_preds, baseline_confs = predict_batch(
        df_hinglish["title"].tolist(), clf, vectorizer)
    baseline_acc = sum(p == t for p, t in zip(baseline_preds, true_labels)) / len(true_labels) * 100

    # Improved: full 3-step pipeline output
    improved_preds, improved_confs = predict_batch(
        df_processed["final_input"].tolist(), clf, vectorizer)
    improved_acc = sum(p == t for p, t in zip(improved_preds, true_labels)) / len(true_labels) * 100

    # Build results table
    results = []
    for i in range(len(true_labels)):
        results.append({
            "original_title":       df_hinglish["title"].iloc[i],
            "after_expand":         df_processed["after_expand"].iloc[i],
            "translated_title":     df_processed["after_translate"].iloc[i],
            "enriched_input":       df_processed["after_inject"].iloc[i],
            "true_category":        true_labels[i],
            "baseline_prediction":  baseline_preds[i],
            "baseline_confidence":  baseline_confs[i],
            "baseline_correct":     baseline_preds[i] == true_labels[i],
            "improved_prediction":  improved_preds[i],
            "improved_confidence":  improved_confs[i],
            "improved_correct":     improved_preds[i] == true_labels[i],
        })

    df_results = pd.DataFrame(results)
    df_results["fixed_by_pipeline"] = (
        ~df_results["baseline_correct"] & df_results["improved_correct"]
    )
    df_results["broken_by_pipeline"] = (
        df_results["baseline_correct"] & ~df_results["improved_correct"]
    )

    # Print summary
    print("\n" + "="*65)
    print("FINAL COMPARISON: BASELINE vs 3-STEP PIPELINE")
    print("="*65)
    print(f"  Total test examples     : {len(true_labels)}")
    print()

    # Per-category breakdown
    for cat in sorted(set(true_labels)):
        mask = [t == cat for t in true_labels]
        b = sum(bc for bc, m in zip(df_results["baseline_correct"], mask) if m)
        imp = sum(ic for ic, m in zip(df_results["improved_correct"], mask) if m)
        total_cat = sum(mask)
        print(f"  {cat:<15} Baseline: {b}/{total_cat} ({b/total_cat*100:.1f}%)  "
              f"→  Improved: {imp}/{total_cat} ({imp/total_cat*100:.1f}%)")

    print()
    print(f"  OVERALL Baseline accuracy : {baseline_acc:.1f}%")
    print(f"  OVERALL Improved accuracy : {improved_acc:.1f}%")
    print(f"  Absolute improvement      : {improved_acc - baseline_acc:+.1f}%")
    print()
    fixed = df_results["fixed_by_pipeline"].sum()
    broken = df_results["broken_by_pipeline"].sum()
    print(f"  Cases FIXED  by pipeline  : {fixed}")
    print(f"  Cases BROKEN by pipeline  : {broken}")
    print("="*65)

    # Show fixed cases
    if fixed > 0:
        print("\nCASES WHERE PIPELINE FIXED THE CLASSIFICATION:")
        for _, row in df_results[df_results["fixed_by_pipeline"]].iterrows():
            print(f"\n  Original  : '{row['original_title']}'")
            print(f"  Expanded  : '{row['after_expand']}'")
            print(f"  Translated: '{row['translated_title']}'")
            print(f"  Enriched  : '{row['enriched_input'][:70]}'")
            print(f"  True      : {row['true_category']}")
            print(f"  Before    : {row['baseline_prediction']} ({row['baseline_confidence']}%)")
            print(f"  After     : {row['improved_prediction']} ({row['improved_confidence']}%)  ✓ FIXED")

    # Show remaining failures
    remaining_fails = df_results[~df_results["improved_correct"]]
    if len(remaining_fails) > 0:
        print(f"\nREMAINING FAILURES ({len(remaining_fails)} cases):")
        for _, row in remaining_fails.iterrows():
            print(f"  '{row['original_title'][:55]}' → {row['improved_prediction']} "
                  f"(true: {row['true_category']}) — Enriched: '{row['enriched_input'][:50]}'")

    return df_results, baseline_acc, improved_acc


# ================================================================
# MAIN
# ================================================================

if __name__ == "__main__":
    # Load model
    for f in ["baseline_model.pkl", "tfidf_vectorizer.pkl", "hinglish_test_set.csv"]:
        if not os.path.exists(f):
            print(f"[ERROR] Missing: {f}. Run previous steps first.")
            exit()

    with open("baseline_model.pkl", "rb") as f:
        clf = pickle.load(f)
    with open("tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)

    df_hinglish = pd.read_csv("hinglish_test_set.csv")
    print(f"[INFO] Loaded {len(df_hinglish)} Hinglish test examples")

    # Run 3-step pipeline
    df_processed = process_dataset(df_hinglish, cache_path="translated_cache.csv")

    # Compare
    df_results, b_acc, i_acc = run_comparison(
        df_hinglish, df_processed, clf, vectorizer)

    # Save
    df_results.to_csv("pipeline_results.csv", index=False)
    print(f"\n[INFO] Results saved to: pipeline_results.csv")
    print("\n[DONE] Pipeline complete. Now run: evaluate.py")