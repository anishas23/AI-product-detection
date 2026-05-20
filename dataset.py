# =============================================================
# FILE: dataset.py
# PURPOSE: Load, clean, and prepare the e-commerce dataset
# DATASET: E-Commerce Text Classification (Kaggle)
#          https://www.kaggle.com/datasets/saurabhshahane/ecommerce-text-classification
# =============================================================

import pandas as pd
import numpy as np
import re
import os

# ---------------------------------------------------------------
# STEP 1: Load the dataset
# ---------------------------------------------------------------
# After downloading from Kaggle, place the CSV in the same folder
# as this file and name it: ecommerce.csv
# The CSV has two columns: category, description

def load_dataset(filepath="ecommerce.csv"):
    """
    Loads the raw e-commerce CSV file.
    Returns a cleaned pandas DataFrame.
    """
    print("[INFO] Loading dataset...")

    # Check if file exists
    if not os.path.exists(filepath):
        print(f"[ERROR] File not found: {filepath}")
        print("Please download from Kaggle and place in this folder.")
        print("URL: https://www.kaggle.com/datasets/saurabhshahane/ecommerce-text-classification")
        return None

    # Load CSV (no header row in this dataset)
    df = pd.read_csv(filepath, header=None, names=["category", "description"])
    print(f"[INFO] Raw dataset shape: {df.shape}")
    print(f"[INFO] Categories found: {df['category'].unique().tolist()}")

    return df


# ---------------------------------------------------------------
# STEP 2: Clean the text
# ---------------------------------------------------------------

def clean_text(text):
    """
    Cleans a single product description string.
    Removes noise so the model can focus on important words.
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()                          # lowercase everything
    text = re.sub(r'http\S+', '', text)          # remove URLs
    text = re.sub(r'[^a-z0-9\s]', ' ', text)    # keep only letters/numbers
    text = re.sub(r'\s+', ' ', text)             # collapse multiple spaces
    text = text.strip()                          # remove leading/trailing spaces

    return text


def preprocess_dataset(df):
    """
    Applies cleaning to the full DataFrame.
    Also removes empty rows and duplicates.
    """
    print("[INFO] Cleaning dataset...")

    # Drop rows with missing values
    df = df.dropna()

    # Apply text cleaning
    df["clean_description"] = df["description"].apply(clean_text)

    # Remove rows where description is too short (less than 5 characters)
    df = df[df["clean_description"].str.len() > 5]

    # Remove duplicate descriptions
    df = df.drop_duplicates(subset=["clean_description"])

    # Reset index
    df = df.reset_index(drop=True)

    print(f"[INFO] Cleaned dataset shape: {df.shape}")
    print(f"[INFO] Category distribution:")
    print(df["category"].value_counts())

    return df


# ---------------------------------------------------------------
# STEP 3: Focus on appliance-like categories
# ---------------------------------------------------------------
# The dataset has 4 categories: Electronics, Household, Books,
# Clothing & Accessories. We will keep Electronics and Household
# since these are most relevant to appliances (AC, fans, etc.)
# You can change this to use all 4 if needed.

APPLIANCE_CATEGORIES = ["Electronics", "Household"]

def filter_appliance_categories(df, categories=APPLIANCE_CATEGORIES):
    """
    Filters dataset to only include appliance-related categories.
    This makes the demo more focused and relevant.
    """
    filtered = df[df["category"].isin(categories)].copy()
    filtered = filtered.reset_index(drop=True)
    print(f"[INFO] Filtered to {categories}: {filtered.shape[0]} rows")
    return filtered


# ---------------------------------------------------------------
# STEP 4: Save cleaned data
# ---------------------------------------------------------------

def save_cleaned_data(df, output_path="cleaned_dataset.csv"):
    df.to_csv(output_path, index=False)
    print(f"[INFO] Cleaned dataset saved to: {output_path}")


# ---------------------------------------------------------------
# MAIN - Run this file directly to prepare your dataset
# ---------------------------------------------------------------

if __name__ == "__main__":
    # Load
    df_raw = load_dataset("ecommerce.csv")

    if df_raw is not None:
        # Clean
        df_clean = preprocess_dataset(df_raw)

        # Filter (optional — comment out to use all 4 categories)
        df_clean = filter_appliance_categories(df_clean)

        # Save
        save_cleaned_data(df_clean, "cleaned_dataset.csv")

        print("\n[DONE] Dataset ready. Now run: baseline_model.py")