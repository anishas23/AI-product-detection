# =============================================================
# FILE: hinglish_test_data.py
# PURPOSE: Create a labelled Hinglish product title dataset
#          to TEST whether our baseline model fails on them.
#
# DESIGN PHILOSOPHY:
#   A good test set must be HARD for the baseline to expose the
#   real problem. We deliberately include titles where:
#     - Hindi words REPLACE key English product nouns (hardest)
#     - Abbreviations/typos hide recognisable keywords (hard)
#     - Hinglish mixing dilutes the English signal (medium)
#   If the baseline already knows all the keywords, translation
#   has nothing to fix. So we focus on truly challenging cases.
#
# LABEL CONVENTION (matches training dataset):
#   "Electronics" = phones, laptops, cameras, TVs, earphones
#   "Household"   = ACs, refrigerators, coolers, fans, washing machines
# =============================================================

import pandas as pd
import os

hinglish_titles = [

    # ================================================================
    # CATEGORY: Household — HARD (pure Hindi, no English product noun)
    # ================================================================

    ("thanda karne wala machine, ghar ke liye, 1.5 ton, bijli bhi kam leta",           "Household"),
    ("kapde dhone ki machine chahiye, 7 kilo wali, khud se kaam kare",                 "Household"),
    ("thande hawa dene wala pankha, chhat ke liye lagane wala",                        "Household"),
    ("khana thanda rakhne wala bada dabbe wala machine",                               "Household"),
    ("paani se thanda karne wala desert cooler, 50 litre tank",                        "Household"),
    ("kapde sukhane ke baad dhone wali machine, fully automatic",                      "Household"),
    ("bijli se chalne wala pankha, deewar pe lagane wala nahi, table pe",              "Household"),
    ("ghar thanda rakhne ka sabse sasta jugaad, paani wala cooler",                    "Household"),

    # ================================================================
    # CATEGORY: Household — HARD (heavy abbreviation)
    # ================================================================

    ("thnd krne wla mchn 1.5tn invtr coppr",                                           "Household"),
    ("kpde dhne ki mchne 7kg fll auto top",                                            "Household"),
    ("pnkh tble typ 3spd enrgy svng",                                                  "Household"),
    ("frj 300L dbl dr frst fr no fst",                                                 "Household"),
    ("clng pnkh 48inch 1200rpm rmot cntrl",                                            "Household"),
    ("dsrt coolr 50L wtr tnk remot",                                                   "Household"),

    # ================================================================
    # CATEGORY: Household — MEDIUM (Hinglish mixing)
    # ================================================================

    ("1.5 ton wala AC hai, inverter type, bahut thanda karta",                         "Household"),
    ("fridge double door wala, 250 litre, frost free, bahut achha hai",                "Household"),
    ("washing machine 7 kg, fully automatic, kapde acche saaf hote hain",              "Household"),
    ("tower fan wala, remote se chalta, 7 ghante timer, oscillation bhi",              "Household"),
    ("kapde dhone ki machine, 6 kilo, top load, automatic",                            "Household"),
    ("ceiling pankha, 48 inch, energy saving motor, teeno blade",                      "Household"),

    # ================================================================
    # CATEGORY: Household — EASY (mostly English, baseline should pass)
    # ================================================================

    ("1.5 ton split inverter AC, copper condenser, 5 star rating",                     "Household"),
    ("6 kg fully automatic top load washing machine",                                  "Household"),
    ("250 litre double door frost free refrigerator",                                  "Household"),
    ("tower fan with remote control and 7 hour timer",                                 "Household"),
    ("desert cooler 50 litre tank remote control",                                     "Household"),

    # ================================================================
    # CATEGORY: Electronics — HARD (pure Hindi, no English product noun)
    # ================================================================

    ("haath mein pakad ke baat karne wala aur selfie lene wala chota device",          "Electronics"),
    ("typing karne wala chhota computer, battery 8 ghante chalti hai",                 "Electronics"),
    ("kaan mein lagane wala sangeet sunne ka chota yantra, wireless",                  "Electronics"),
    ("bade parde pe dikhane wala LED machine, 43 inch, smart",                         "Electronics"),
    ("tasveer khichne wala machine, 24MP, zoom bhi hai, professional",                 "Electronics"),
    ("haath mein chalane wala computer, 128GB memory, double camera",                  "Electronics"),
    ("padhai aur kaam dono ke liye chhota computer, halka wala",                       "Electronics"),

    # ================================================================
    # CATEGORY: Electronics — HARD (heavy abbreviation)
    # ================================================================

    ("smrtphn 128gb 6gb ram 5000mah nw mdl",                                           "Electronics"),
    ("lptop i5 8gb 512ssd win11 14inch lght",                                          "Electronics"),
    ("erphne tru wrlss nois cncl 30hr",                                                "Electronics"),
    ("mbl 108mp cmra 6.7inch scrn octa cor",                                           "Electronics"),
    ("gming lptop rtx3060 16gb 144hz dsply",                                           "Electronics"),
    ("smrt tv 43inch 4k andrd os ntflx",                                               "Electronics"),

    # ================================================================
    # CATEGORY: Electronics — MEDIUM (Hinglish mixing)
    # ================================================================

    ("phone bahut badhiya hai, 128GB storage, 5000mAh battery wala",                  "Electronics"),
    ("smartphone 6GB RAM wala, fast charging ke saath, acha camera",                  "Electronics"),
    ("laptop 8GB RAM wala, SSD 512GB hai, kaam ke liye bahut acha",                   "Electronics"),
    ("earphone wireless hai, noise cancelling bhi, 30 ghante ki battery",             "Electronics"),
    ("gaming laptop, RTX graphics card ke saath, 16GB RAM, fast hai",                 "Electronics"),
    ("bluetooth earbuds, true wireless, bahut clear sound, acha bass",                "Electronics"),

    # ================================================================
    # CATEGORY: Electronics — EASY (mostly English, baseline should pass)
    # ================================================================

    ("smartphone 128GB 6GB RAM 5000mAh battery fast charging",                        "Electronics"),
    ("laptop core i5 8GB RAM 512GB SSD Windows 11",                                   "Electronics"),
    ("wireless earphone noise cancelling 30 hour battery",                             "Electronics"),
    ("43 inch smart TV 4K resolution android OS",                                      "Electronics"),
    ("gaming laptop RTX 3060 16GB RAM 144Hz display",                                  "Electronics"),

    # ================================================================
    # TRICKY / AMBIGUOUS CASES
    # ================================================================
    ("ghar ke liye kuch thanda karne wala chahiye, paani wala",                        "Household"),
    ("chhota sa device, bluetooth se jode, music ke liye",                             "Electronics"),
    ("screen wala device, 6 inch, camera bhi hai, call bhi kar sakta",                "Electronics"),
    ("kapda sukhane ke liye nahi, sirf dhone ke liye, fully auto",                    "Household"),
]


# ---------------------------------------------------------------
# CREATE DATAFRAME AND SAVE
# ---------------------------------------------------------------

def create_hinglish_dataset(output_path="hinglish_test_set.csv"):
    df = pd.DataFrame(hinglish_titles, columns=["title", "true_category"])

    elec  = df[df["true_category"] == "Electronics"].shape[0]
    house = df[df["true_category"] == "Household"].shape[0]
    total = len(df)

    # Count difficulty tiers
    hard_keywords = ["wala","wali","karne","dhone","lagane","sunne",
                     "kaam","thanda","kapde","pankha","haath","kaan",
                     "typing","bade","tasveer","padhai","bijli","ghar"]
    hard = sum(1 for t, _ in hinglish_titles
               if any(w in t.lower() for w in hard_keywords))

    print(f"[INFO] Created Hinglish test set: {total} examples")
    print(f"[INFO] Electronics : {elec}")
    print(f"[INFO] Household   : {house}")
    print(f"\n[INFO] Approx difficulty breakdown:")
    print(f"         Hard / Medium (Hindi words present)  : {hard}")
    print(f"         Easy (mostly English keywords)       : {total - hard}")
    print()
    print("[INFO] Sample titles:")
    for title, cat in hinglish_titles[:6]:
        print(f"  [{cat:12}] {title[:70]}")

    df.to_csv(output_path, index=False)
    print(f"\n[INFO] Saved to: {output_path}")
    return df


if __name__ == "__main__":
    df = create_hinglish_dataset("hinglish_test_set.csv")
    print("\n[DONE] Hinglish test data ready. Now run: demo_failure.py")