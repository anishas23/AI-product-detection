# =============================================================
# FILE: visualize_results.py
# PURPOSE: Generate professional charts for your presentation.
#          Produces 3 charts:
#          1. Bar chart: Baseline vs Improved accuracy
#          2. Confusion matrices (before and after)
#          3. Case study table image
# =============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pickle
import re
import os

from sklearn.metrics import confusion_matrix


# ---------------------------------------------------------------
# CHART STYLE SETTINGS
# ---------------------------------------------------------------

COLORS = {
    "baseline": "#E8593C",    # coral-red for baseline (bad)
    "improved": "#1D9E75",    # teal-green for improved (good)
    "neutral":  "#888780",    # gray for neutral elements
    "bg":       "#F8F8F6",    # light background
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": COLORS["bg"],
    "axes.facecolor": COLORS["bg"],
})


def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def load_all_results():
    """Load everything needed for visualization."""
    required = ["full_evaluation.csv", "baseline_model.pkl", "tfidf_vectorizer.pkl"]
    for f in required:
        if not os.path.exists(f):
            print(f"[ERROR] Missing: {f}. Run evaluate.py first.")
            return None

    df = pd.read_csv("full_evaluation.csv")
    with open("baseline_model.pkl", "rb") as f:
        clf = pickle.load(f)
    with open("tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)

    return df, clf, vectorizer


# ---------------------------------------------------------------
# CHART 1: Accuracy Comparison Bar Chart
# ---------------------------------------------------------------

def chart_accuracy_comparison(df, save_path="chart_accuracy.png"):
    """
    Simple bar chart comparing baseline vs improved accuracy.
    This is the most important chart for your presentation.
    """
    baseline_acc = df["baseline_correct"].mean() * 100
    improved_acc = df["improved_correct"].mean() * 100
    improvement = improved_acc - baseline_acc

    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor(COLORS["bg"])
    ax.set_facecolor(COLORS["bg"])

    bars = ax.bar(
        ["Baseline\n(English-only,\nno translation)", "Improved\n(Hinglish → English\ntranslation)"],
        [baseline_acc, improved_acc],
        color=[COLORS["baseline"], COLORS["improved"]],
        width=0.45,
        edgecolor="white",
        linewidth=1.5
    )

    # Add value labels on top of bars
    for bar, val in zip(bars, [baseline_acc, improved_acc]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{val:.1f}%",
            ha="center", va="bottom",
            fontsize=16, fontweight="bold",
            color=bar.get_facecolor()
        )

    # Improvement arrow annotation
    ax.annotate(
        f"+{improvement:.1f}%\nimprovement",
        xy=(1, improved_acc - 5),
        xytext=(0.5, (baseline_acc + improved_acc) / 2),
        arrowprops=dict(arrowstyle="->", color=COLORS["neutral"], lw=1.5),
        fontsize=11, color=COLORS["neutral"], ha="center"
    )

    ax.set_ylabel("Accuracy (%)", fontsize=13)
    ax.set_title("Accuracy on Hinglish Product Titles\nBaseline vs. Translation Pipeline",
                 fontsize=14, fontweight="bold", pad=15)
    ax.set_ylim(0, 110)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Chart saved: {save_path}")


# ---------------------------------------------------------------
# CHART 2: Confusion Matrices (Before and After)
# ---------------------------------------------------------------

def chart_confusion_matrices(df, save_path="chart_confusion.png"):
    """
    Side-by-side confusion matrices for baseline and improved model.
    Shows WHERE errors happen for each category.
    """
    categories = sorted(df["true_category"].unique())
    true = df["true_category"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor(COLORS["bg"])
    fig.suptitle("Confusion Matrix: Before vs After Translation",
                 fontsize=14, fontweight="bold", y=1.02)

    for ax, pred_col, title, color in zip(
        axes,
        ["baseline_prediction", "improved_prediction"],
        ["Baseline (No Translation)", "Improved (With Translation)"],
        [COLORS["baseline"], COLORS["improved"]]
    ):
        cm = confusion_matrix(true, df[pred_col], labels=categories)

        # Normalize to percentages
        cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis] * 100

        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)

        # Labels
        ax.set_xticks(range(len(categories)))
        ax.set_yticks(range(len(categories)))
        ax.set_xticklabels(categories, rotation=30, ha="right", fontsize=10)
        ax.set_yticklabels(categories, fontsize=10)
        ax.set_xlabel("Predicted", fontsize=11)
        ax.set_ylabel("True", fontsize=11)
        ax.set_title(title, fontsize=12, fontweight="bold", color=color)

        # Add text values inside cells
        for i in range(len(categories)):
            for j in range(len(categories)):
                val = cm_norm[i, j]
                text_color = "white" if val > 55 else "black"
                ax.text(j, i, f"{val:.0f}%",
                       ha="center", va="center",
                       fontsize=12, color=text_color, fontweight="bold")

        ax.set_facecolor(COLORS["bg"])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Chart saved: {save_path}")


# ---------------------------------------------------------------
# CHART 3: Category-level comparison bar chart
# ---------------------------------------------------------------

def chart_category_breakdown(df, save_path="chart_category.png"):
    """
    Grouped bar chart showing accuracy per category for both models.
    """
    categories = sorted(df["true_category"].unique())
    baseline_accs = []
    improved_accs = []

    for cat in categories:
        mask = df["true_category"] == cat
        baseline_accs.append(df[mask]["baseline_correct"].mean() * 100)
        improved_accs.append(df[mask]["improved_correct"].mean() * 100)

    x = np.arange(len(categories))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor(COLORS["bg"])
    ax.set_facecolor(COLORS["bg"])

    bars1 = ax.bar(x - width/2, baseline_accs, width, label="Baseline",
                   color=COLORS["baseline"], edgecolor="white", linewidth=1.2)
    bars2 = ax.bar(x + width/2, improved_accs, width, label="With Translation",
                   color=COLORS["improved"], edgecolor="white", linewidth=1.2)

    # Value labels
    for bar in bars1 + bars2:
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.5,
                f"{bar.get_height():.0f}%",
                ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Per-Category Accuracy: Baseline vs Translation Pipeline",
                 fontsize=13, fontweight="bold")
    ax.set_ylim(0, 115)
    ax.legend(fontsize=11)
    ax.yaxis.grid(True, linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Chart saved: {save_path}")


# ---------------------------------------------------------------
# CHART 4: Case studies table
# ---------------------------------------------------------------

def chart_case_studies(df, save_path="chart_case_studies.png"):
    """
    Creates a clean table image showing 5 example cases
    where translation fixed the wrong prediction.
    Perfect for presentation slides.
    """
    # Pick cases where translation fixed the error
    fixed = df[df["baseline_correct"] == False].head(5)

    if len(fixed) == 0:
        print("[INFO] No failure cases to show in case studies chart.")
        return

    fig, ax = plt.subplots(figsize=(14, len(fixed) * 1.2 + 1.5))
    fig.patch.set_facecolor(COLORS["bg"])
    ax.set_facecolor(COLORS["bg"])
    ax.axis("off")

    ax.set_title("Case Studies: Where Translation Fixed the Classification",
                 fontsize=13, fontweight="bold", loc="left", pad=15)

    col_labels = ["Hinglish Title", "Translated to English",
                  "True Category", "Baseline Predicted", "After Translation"]
    col_widths = [0.30, 0.30, 0.10, 0.15, 0.15]

    # Header row
    y_pos = 0.92
    x_positions = [0.01, 0.31, 0.61, 0.71, 0.86]

    for col, x_pos in zip(col_labels, x_positions):
        ax.text(x_pos, y_pos, col, transform=ax.transAxes,
                fontsize=9, fontweight="bold", color="#333333",
                verticalalignment="top")

    # Divider line
    ax.axhline(y=0.88, xmin=0, xmax=1, color=COLORS["neutral"], linewidth=0.8, alpha=0.5)

    # Data rows
    row_height = 0.14
    for i, (_, row) in enumerate(fixed.iterrows()):
        y_row = 0.84 - i * row_height

        # Determine result column color
        improved_correct = row.get("improved_correct", False)
        result_text = "✓ Correct" if improved_correct else "✗ Wrong"
        result_color = COLORS["improved"] if improved_correct else COLORS["baseline"]

        values = [
            str(row["original_title"])[:42],
            str(row["translated_title"])[:42],
            str(row["true_category"]),
            str(row["baseline_prediction"]),
            result_text,
        ]
        colors = ["#222222", "#222222", "#222222",
                  COLORS["baseline"], result_color]

        for val, x_pos, col_color in zip(values, x_positions, colors):
            ax.text(x_pos, y_row, val, transform=ax.transAxes,
                    fontsize=8, color=col_color, verticalalignment="top",
                    wrap=True)

        # Alternate row background
        if i % 2 == 0:
            ax.add_patch(plt.Rectangle(
                (0, y_row - 0.005), 1, row_height,
                transform=ax.transAxes,
                color="#ECECEA", alpha=0.4, zorder=0
            ))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Chart saved: {save_path}")


# ---------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------

if __name__ == "__main__":
    result = load_all_results()
    if result is None:
        exit()

    df, clf, vectorizer = result

    print("[INFO] Generating charts...\n")

    chart_accuracy_comparison(df,       "chart_accuracy.png")
    chart_confusion_matrices(df,        "chart_confusion.png")
    chart_category_breakdown(df,        "chart_category.png")
    chart_case_studies(df,              "chart_case_studies.png")

    print("\n[DONE] All charts generated:")
    print("  chart_accuracy.png     — Main accuracy comparison (use this in slides)")
    print("  chart_confusion.png    — Confusion matrices before/after")
    print("  chart_category.png     — Per-category breakdown")
    print("  chart_case_studies.png — Example cases for presentation")
    print("\nYou are ready to present!")