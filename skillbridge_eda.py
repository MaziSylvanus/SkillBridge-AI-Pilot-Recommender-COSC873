"""
SkillBridge AI — COSC 873 Section 3 Exploratory Data Analysis (EDA)
Covers: CourseraDataset-Clean.csv + ESCO v1.2.1 (4 tables)
Outputs: Console audit summary + 5 publication-ready PNG figures

Usage:
  1. Place all 5 CSV files in the same folder (or edit DATA_DIR below).
  2. Run: python skillbridge_eda.py
  3. Keep raw CSV files in .gitignore before pushing this script to GitHub.
"""

# ========================================================================
# 1. Setup & Configuration
# ========================================================================
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

# ------------------------------------------------------------------
# Configuration: point DATA_DIR to the folder holding the 5 CSVs.
# In Google Colab, upload the CSVs or mount Drive and update DATA_DIR.
# NOTE: Never commit raw third-party CSVs to a public GitHub repo.
# ------------------------------------------------------------------
DATA_DIR = "."
OUT_DIR = "."
os.makedirs(OUT_DIR, exist_ok=True)

COURSERA_FILE = os.path.join(DATA_DIR, "CourseraDataset-Clean.csv")
OCC_FILE = os.path.join(DATA_DIR, "occupations_en.csv")
SK_FILE = os.path.join(DATA_DIR, "skills_en.csv")
OSR_FILE = os.path.join(DATA_DIR, "occupationSkillRelations_en.csv")
SSR_FILE = os.path.join(DATA_DIR, "skillSkillRelations_en.csv")

# Plot styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 180,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

NAVY, TEAL, AMBER, CORAL, SLATE = "#1F4E78", "#2A9D8F", "#E9C46A", "#E76F51", "#6C757D"

def iqr_outliers(series: pd.Series, name: str) -> None:
    """Print Q1, Q3, IQR, Tukey fences, and outlier counts."""
    s = series.dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_lo, n_hi = int((s < lo).sum()), int((s > hi).sum())
    tot = n_lo + n_hi
    print(f"  {name:24s}: Q1={q1:.2f}, Q3={q3:.2f}, IQR={iqr:.2f}, "
          f"fences=[{lo:.2f}, {hi:.2f}] -> low={n_lo}, high={n_hi}, "
          f"total={tot} ({tot/len(s)*100:.2f}%)")

# ========================================================================
# 2. Load All Five Datasets & Inventory Check
# ========================================================================
c = pd.read_csv(COURSERA_FILE)
occ = pd.read_csv(OCC_FILE)
sk = pd.read_csv(SK_FILE)
osr = pd.read_csv(OSR_FILE)
ssr = pd.read_csv(SSR_FILE)

print("=== DATASET INVENTORY ===")
for label, df, path in [
    ("CourseraDataset-Clean", c, COURSERA_FILE),
    ("occupations_en", occ, OCC_FILE),
    ("skills_en", sk, SK_FILE),
    ("occupationSkillRelations_en", osr, OSR_FILE),
    ("skillSkillRelations_en", ssr, SSR_FILE),
]:
    sz_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"  {label:30s}: {df.shape[0]:7,d} rows x {df.shape[1]:2d} cols ({sz_mb:5.2f} MB) | exact dups={df.duplicated().sum()}")

print("\nCoursera dtypes:\n", c.dtypes.to_string())

# ========================================================================
# 3. Coursera Data Quality: Missingness, Disguised Nulls & Duplication
# ========================================================================
print("\n================ COURSERA DATA QUALITY AUDIT ================")
print("\n--- True NaN Counts (Raw) ---")
nan_raw = c.isna().sum()
print(nan_raw[nan_raw > 0].to_string())
print(f"Rows with >=1 true NaN: {c.isna().any(axis=1).sum():,} ({c.isna().any(axis=1).mean()*100:.2f}%)")

print("\n--- Disguised Missingness ('Not specified' / empty strings, Raw) ---")
for col in c.select_dtypes(include="object").columns:
    vals = c[col].fillna("").astype(str).str.strip().str.lower()
    ns = int((vals == "not specified").sum())
    emp = int(((vals == "") & c[col].notna()).sum())
    if ns > 0 or emp > 0:
        print(f"  {col:24s}: 'Not specified'={ns:,} ({ns/len(c)*100:.2f}%), empty_str={emp}")

# Rating == 0 vs Number of Review == 0 check
r0 = c["Rating"] == 0.0
n0 = c["Number of Review"] == 0
print(f"\n--- Unrated Placeholder Check (Raw) ---")
print(f"  Rating == 0.0            : {r0.sum():,} ({r0.mean()*100:.2f}%)")
print(f"  Number of Review == 0    : {n0.sum():,} ({n0.mean()*100:.2f}%)")
print(f"  Both Rating==0 & Rev==0  : {(r0 & n0).sum():,}")
print(f"  Rating==0 & Rev>0        : {(r0 & ~n0).sum():,}")
print(f"  Rating>0 & Rev==0        : {(~r0 & n0).sum():,}")

# Exact vs Title vs URL duplicates
print("\n--- Duplication Audit (Raw) ---")
print(f"  Exact duplicate rows           : {c.duplicated().sum():,}")
print(f"  Unique Course Title            : {c['Course Title'].nunique():,} (extra rows: {c['Course Title'].duplicated().sum():,})")
print(f"  Unique Course Url              : {c['Course Url'].nunique():,} (extra rows: {c['Course Url'].duplicated().sum():,})")
url_counts = c["Course Url"].value_counts()
print(f"  Distinct URLs appearing >1x    : {(url_counts > 1).sum():,} (max repeats: {url_counts.max()}x)")
print("  URL repeat multiplicity table  :", url_counts.value_counts().sort_index().to_dict())

# Columns differing across duplicated URLs
dup_urls = c[c.duplicated("Course Url", keep=False)].sort_values("Course Url")
diff_cols = {
    col: int((dup_urls.groupby("Course Url")[col].nunique(dropna=False) > 1).sum())
    for col in c.columns if col != "Course Url"
}
print("  Duplicated URLs differing per col:", diff_cols)

print("\n  URLs with multiple titles:")
for url, grp in dup_urls.groupby("Course Url"):
    if grp["Course Title"].nunique() > 1:
        print(f"    {url}: {grp['Course Title'].unique().tolist()}")

# Engineer helper indicators (raw) and deduplicate by Course Url
c["url_type"] = (
    c["Course Url"]
    .str.extract(r"coursera\.org/([^/]+)/")[0]
    .replace({"professional-certificate": "professional-certificates"})
)
c["is_unrated"] = (c["Rating"] == 0.0).astype(int)
c["skill_missing"] = (c["Skill gain"].str.strip().str.lower() == "not specified").astype(int)
c["wyl_missing"] = (c["What you will learn"].str.strip().str.lower() == "not specified").astype(int)
c["level_missing"] = (c["Level"].str.strip().str.lower() == "not specified").astype(int)
c["inst_nan"] = c["Instructor"].isna().astype(int)
c["mod_nan"] = c["Modules"].isna().astype(int)
c["num_skills"] = np.where(
    c["skill_missing"] == 1, 0,
    c["Skill gain"].apply(lambda x: len([s for s in str(x).split(",") if s.strip()]))
)
c["num_modules"] = c["Modules"].apply(
    lambda x: 0 if pd.isna(x) else len([m for m in str(x).split(",") if m.strip()])
)

# Deduplicate by Course Url (note: for modelling, aggregate Keyword into a multi-label set)
cd = c.drop_duplicates(subset=["Course Url"], keep="first").copy()
print(f"\nDeduplicated catalog: {len(cd):,} unique courses (removed {len(c) - len(cd):,} rows, {(len(c)-len(cd))/len(c)*100:.2f}%)")

print("\n--- Missingness Comparison (Unique vs Raw) ---")
for col, label in [
    ("wyl_missing", "What you will learn ('Not spec')"),
    ("skill_missing", "Skill gain ('Not specified')"),
    ("is_unrated", "Unrated (Rating=0 & Rev=0)"),
    ("level_missing", "Level ('Not specified')"),
    ("inst_nan", "Instructor (True NaN)"),
    ("mod_nan", "Modules (True NaN)"),
]:
    print(f"  {label:34s}: Dedup={cd[col].sum():4,d} ({cd[col].mean()*100:5.2f}%) | Raw={c[col].sum():4,d} ({c[col].mean()*100:5.2f}%)")

print("\n--- Missingness (%) by Program Type (Unique, n={:,}) ---".format(len(cd)))
miss_type = cd.groupby("url_type")[["wyl_missing", "skill_missing", "level_missing", "is_unrated"]].mean() * 100
miss_type["count"] = cd.groupby("url_type").size()
print(miss_type.round(2).to_string())

print("\n--- Missingness (%) by Keyword (Raw, n={:,}) ---".format(len(c)))
miss_kw = c.groupby("Keyword")[["skill_missing", "wyl_missing", "is_unrated"]].mean() * 100
miss_kw["count"] = c.groupby("Keyword").size()
print(miss_kw.sort_values("count", ascending=False).round(2).to_string())

# Language proxy check (non-ASCII & non-Latin scripts)
non_ascii = cd["Course Title"].apply(lambda s: any(ord(ch) > 127 for ch in str(s)))
non_latin = cd["Course Title"].apply(
    lambda s: bool(re.search(r"[\u0400-\u04FF\u0600-\u06FF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF\u0900-\u097F]", str(s)))
)
print(f"\nNon-ASCII titles (Unique)       : {non_ascii.sum():,} ({non_ascii.mean()*100:.2f}%)")
print(f"Non-Latin-script titles (Unique): {non_latin.sum():,} ({non_latin.mean()*100:.2f}%)")

# ========================================================================
# 4. Target Distribution, Outliers, Correlations & AI/PM Candidate Pool
# ========================================================================
num_cols = ["Rating", "Duration to complete (Approx.)", "Number of Review"]
rd = cd[cd["Rating"] > 0].copy()
rated_raw = c[c["Rating"] > 0].copy()

print("\n================ NUMERIC DISTRIBUTIONS & IMBALANCE ================")
print("\n--- ALL Unique Courses (n={:,}) ---".format(len(cd)))
print(cd[num_cols].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).round(2).to_string())

print("\n--- RATED Unique Courses Only (n={:,}) ---".format(len(rd)))
print(rd[num_cols].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).round(2).to_string())

# Rating bands
bins = [-0.1, 0.0, 3.999, 4.499, 4.799, 5.0]
labels = ["Unrated (0.0)", "3.0–3.9", "4.0–4.4", "4.5–4.7", "4.8–5.0"]
print("\n--- Rating Bands (Unique, n={:,}) ---".format(len(cd)))
vc_band = pd.cut(cd["Rating"], bins=bins, labels=labels).value_counts().reindex(labels)
for k, v in vc_band.items():
    print(f"  {k:15s}: {v:5,d} ({v/len(cd)*100:5.2f}%)")

# Class imbalance ratios
for tag, df_r in [("Unique rated", rd), ("Raw rated", rated_raw)]:
    ge45 = int((df_r["Rating"] >= 4.5).sum())
    lt45 = int((df_r["Rating"] < 4.5).sum())
    ge40 = int((df_r["Rating"] >= 4.0).sum())
    lt40 = int((df_r["Rating"] < 4.0).sum())
    print(f"  {tag:13s}: >=4.5 ({ge45:,}, {ge45/len(df_r)*100:.2f}%) vs <4.5 ({lt45:,}, {lt45/len(df_r)*100:.2f}%) -> {ge45/lt45:.2f}:1")
    print(f"  {tag:13s}: >=4.0 ({ge40:,}, {ge40/len(df_r)*100:.2f}%) vs <4.0 ({lt40:,}, {lt40/len(df_r)*100:.2f}%) -> {ge40/lt40:.2f}:1")

print("\nInvalid rating checks (<0, >5, or 0<r<1):",
      int(((c["Rating"] < 0) | (c["Rating"] > 5) | ((c["Rating"] > 0) & (c["Rating"] < 1))).sum()))
r5 = c[c["Rating"] == 5.0]
print(f"Raw courses with Rating == 5.0: {len(r5)} (median reviews={r5['Number of Review'].median():.0f}, max={r5['Number of Review'].max()})")

# IQR Outliers
print("\n--- IQR Outliers (Unique, n={:,}) ---".format(len(cd)))
iqr_outliers(cd["Duration to complete (Approx.)"], "Duration (hrs)")
iqr_outliers(cd["Number of Review"], "Number of Review")
iqr_outliers(rd["Rating"], "Rating (rated only)")

print("\n--- IQR Outliers (Raw, n={:,}) ---".format(len(c)))
iqr_outliers(c["Duration to complete (Approx.)"], "Duration (hrs)")
iqr_outliers(c["Number of Review"], "Number of Review")
iqr_outliers(rated_raw["Rating"], "Rating (rated only)")

print("\n--- Duration (hrs) by Program Type (Unique) ---")
print(cd.groupby("url_type")["Duration to complete (Approx.)"]
      .agg(["count", "min", "median", "mean", "std", "max"]).round(2).to_string())

print("\n--- Top 8 Providers (Unique) ---")
print(cd["Offered By"].value_counts().head(8).to_string())

# Correlations on rated unique courses
rd["log_reviews"] = np.log1p(rd["Number of Review"])
rd["log_duration"] = np.log1p(rd["Duration to complete (Approx.)"])
rd["level_ord"] = rd["Level"].map({"Beginner level": 1, "Intermediate level": 2, "Advanced level": 3})
corr_cols = ["Rating", "log_reviews", "log_duration", "num_skills", "num_modules", "level_ord", "wyl_missing"]
print(f"\n--- Spearman Correlation Matrix (Rated Unique n={len(rd):,}; Level non-missing n={int(rd['level_ord'].notna().sum()):,}) ---")
print(rd[corr_cols].corr(method="spearman").round(3).to_string())

# AI / ML / PM candidate-pool check (Unique)
title_blob = cd["Course Title"].fillna("").str.lower()
text_blob = (
    cd["Course Title"].fillna("") + " " +
    cd["Skill gain"].fillna("") + " " +
    cd["Modules"].fillna("") + " " +
    cd["What you will learn"].fillna("")
).str.lower()

print("\n--- AI / PM Coverage in Unique Catalog (n={:,}) ---".format(len(cd)))
for desc, mask in [
    ("Title: 'product manag'", title_blob.str.contains("product manag", regex=False)),
    ("Title: 'artificial intelligence' or AI", title_blob.str.contains(r"artificial intelligence|\bai\b", regex=True)),
    ("Title: 'machine learning' or ML", title_blob.str.contains(r"machine learning|\bml\b", regex=True)),
    ("Title: GenAI / LLM / ChatGPT", title_blob.str.contains(r"generative ai|genai|\bllm\b|large language model|chatgpt", regex=True)),
    ("Title: (AI/ML/Data) AND 'product'", title_blob.str.contains(r"artificial intelligence|\bai\b|machine learning|\bml\b|data", regex=True) & title_blob.str.contains("product", regex=False)),
    ("Any text: 'product management'", text_blob.str.contains("product management", regex=False)),
    ("Any text: AI or machine learning", text_blob.str.contains(r"artificial intelligence|machine learning", regex=True)),
]:
    print(f"  {desc:40s}: {int(mask.sum()):4,d} ({mask.mean()*100:.2f}%)")

pool = cd[text_blob.str.contains(r"artificial intelligence|machine learning|product management|generative ai|deep learning|\bllm\b|data science", regex=True)]
print(f"\nBroad AI/ML/Data/PM candidate pool: {len(pool):,} courses ({len(pool)/len(cd)*100:.2f}%)")
print(f"  Skill gain 'Not specified': {pool['skill_missing'].sum()} ({pool['skill_missing'].mean()*100:.2f}%)")
print(f"  WYL 'Not specified'       : {pool['wyl_missing'].sum()} ({pool['wyl_missing'].mean()*100:.2f}%)")
print(f"  Unrated (0.0)             : {pool['is_unrated'].sum()} ({pool['is_unrated'].mean()*100:.2f}%)")

# ========================================================================
# 5. ESCO v1.2.1 Taxonomy, Bridge Integrity & AI PM Proxy-Role Overlap
# ========================================================================
print("\n================ ESCO v1.2.1 EDA ================")
for label, df in [
    ("occupations_en", occ),
    ("skills_en", sk),
    ("occupationSkillRelations_en", osr),
    ("skillSkillRelations_en", ssr),
]:
    nulls = (df.isna().sum()[df.isna().sum() > 0] / len(df) * 100).round(4)
    print(f"  {label} null %:", nulls.to_dict() if len(nulls) else "None")

# Deduplicate occupations & skills keeping latest modifiedDate
occ_dup_n = occ.duplicated("conceptUri").sum()
sk_dup_n = sk.duplicated("conceptUri").sum()
print(f"\nDuplicate conceptUri extra rows -> occupations: {occ_dup_n}, skills: {sk_dup_n}")
occ_d = occ.sort_values("modifiedDate").drop_duplicates("conceptUri", keep="last").copy()
sk_d = sk.sort_values("modifiedDate").drop_duplicates("conceptUri", keep="last").copy()
print(f"Unique URIs -> occupations: {len(occ_d):,}, skills: {len(sk_d):,}")

# Verify which columns differ on duplicated URIs
occ_dups = occ[occ.duplicated("conceptUri", keep=False)]
sk_dups = sk[sk.duplicated("conceptUri", keep=False)]
print("  Occ dup differing cols:", {col: int((occ_dups.groupby("conceptUri")[col].nunique(dropna=False) > 1).sum())
                                  for col in occ.columns if col != "conceptUri" and (occ_dups.groupby("conceptUri")[col].nunique(dropna=False) > 1).sum() > 0})
print("  Sk dup differing cols :", {col: int((sk_dups.groupby("conceptUri")[col].nunique(dropna=False) > 1).sum())
                                  for col in sk.columns if col != "conceptUri" and (sk_dups.groupby("conceptUri")[col].nunique(dropna=False) > 1).sum() > 0})

# Foreign-key integrity checks
print("\n--- Referential Integrity ---")
print(f"  OSR occ URIs not in occ     : {len(set(osr['occupationUri']) - set(occ_d['conceptUri']))}")
print(f"  OSR skill URIs not in sk    : {len(set(osr['skillUri']) - set(sk_d['conceptUri']))}")
print(f"  OSR dup (occ, skill) pairs  : {osr.duplicated(['occupationUri', 'skillUri']).sum()}")
print(f"  SSR orig URIs not in sk     : {len(set(ssr['originalSkillUri']) - set(sk_d['conceptUri']))}")
print(f"  SSR related URIs not in sk  : {len(set(ssr['relatedSkillUri']) - set(sk_d['conceptUri']))}")
print(f"  Unlinked skills (in sk only): {len(set(sk_d['conceptUri']) - set(osr['skillUri']))}")

# Relation balance
osr_vc = osr["relationType"].value_counts().to_dict()
ssr_vc = ssr["relationType"].value_counts().to_dict()
print(f"\nOSR relationType: {osr_vc} (ess:opt = {osr_vc['essential']/osr_vc['optional']:.2f}:1)")
print(f"SSR relationType: {ssr_vc} (opt:ess = {ssr_vc['optional']/ssr_vc['essential']:.2f}:1)")
print("OSR rows missing skillType (unique labels):", osr[osr["skillType"].isna()]["skillLabel"].value_counts().to_dict())

# Skills per occupation distribution
spo = osr.groupby("occupationUri").size()
print("\n--- Skills per Occupation (n={:,}) ---".format(len(spo)))
print(spo.describe().round(2).to_string())
iqr_outliers(spo, "Skills per occupation")
print("Top 5:", osr.groupby("occupationLabel").size().sort_values(ascending=False).head(5).to_dict())
print("Bot 5:", osr.groupby("occupationLabel").size().sort_values(ascending=True).head(5).to_dict())

# Exact AI/ML/PM skill-label scan & SSR edges
ai_sk = sk_d[sk_d["preferredLabel"].str.contains("artificial intelligence|machine learning|product management", case=False, na=False)]
ai_uris = set(ai_sk["conceptUri"])
sub_ssr = ssr[ssr["originalSkillUri"].isin(ai_uris) | ssr["relatedSkillUri"].isin(ai_uris)]
print(f"\nExact-match AI/ML/PM skill labels ({len(ai_sk)}): {ai_sk['preferredLabel'].tolist()}")
print(f"SSR edges touching those labels: {len(sub_ssr)}")

# Proxy-role overlap matrix
roles = ["product manager", "ICT product manager", "artificial intelligence engineer", "data scientist"]
role_sets = {}
print("\n--- AI PM Proxy Roles Skill Counts ---")
for r in roles:
    sub = osr[osr["occupationLabel"].str.lower() == r.lower()]
    role_sets[r] = set(sub["skillLabel"])
    print(f"  {r:33s}: total={len(sub):2d} (essential={(sub['relationType']=='essential').sum():2d}, optional={(sub['relationType']=='optional').sum():2d})")

print("\n--- Pairwise Shared Skills & Jaccard ---")
for i in range(len(roles)):
    for j in range(i + 1, len(roles)):
        inter = len(role_sets[roles[i]] & role_sets[roles[j]])
        union = len(role_sets[roles[i]] | role_sets[roles[j]])
        print(f"  {roles[i]} ∩ {roles[j]}: {inter} shared (Jaccard={inter/union:.3f})")

print(f"Unique skills across all 4 proxy roles : {len(set().union(*role_sets.values()))}")
print(f"Unique skills across ICT PM ∪ AI Eng   : {len(role_sets['ICT product manager'] | role_sets['artificial intelligence engineer'])}")

# ========================================================================
# 6. Generate All 5 Section 3.2 Figures (Fully Dynamic & Patched)
# ========================================================================
# ------------------------------------------------------------------
# Figure 1: Proxy Target (Rating) & Review-Volume Skew
# ------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))
fig.suptitle(f"Figure 1: Coursera Proxy Target (Rating) & Review-Volume Skew (Unique Courses, n = {len(cd):,})",
             fontsize=13, fontweight="bold", y=1.01, color="#102A43")

bins = [-0.1, 0.0, 3.999, 4.499, 4.799, 5.0]
labels = ["Unrated\n(0.0)", "3.0–3.9", "4.0–4.4", "4.5–4.7", "4.8–5.0"]
counts = pd.cut(cd["Rating"], bins=bins, labels=labels).value_counts().reindex(labels)
bars = ax1.bar(labels, counts.values, color=[CORAL, SLATE, AMBER, TEAL, NAVY],
               width=0.66, edgecolor="white", linewidth=0.8)
ax1.set_title("(a) Course Rating Distribution (Raw 0.0 = Unrated)", pad=10)
ax1.set_ylabel("Number of Unique Courses")
ax1.set_xlabel("Rating Band (Stars)")
ax1.set_ylim(0, counts.max() * 1.27)
ax1.grid(axis="y", linestyle="--", alpha=0.4)
for b, v in zip(bars, counts.values):
    ax1.text(b.get_x() + b.get_width()/2, v + 55, f"{v:,}\n({v/len(cd)*100:.1f}%)",
             ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#102A43")

ge45_pct = (rd["Rating"] >= 4.5).mean() * 100
ge45_ratio = (rd["Rating"] >= 4.5).sum() / (rd["Rating"] < 4.5).sum()
ax1.annotate(f"{ge45_pct:.1f}% of rated courses\nare ≥ 4.5 ({ge45_ratio:.2f}:1 ratio)",
             xy=(2.72, counts.iloc[3] * 0.93), xytext=(0.45, counts.max() * 0.92),
             fontsize=8.2, color="#102A43",
             bbox=dict(boxstyle="round,pad=0.38", fc="#F0F4F8", ec=NAVY, lw=0.9),
             arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.1, connectionstyle="arc3,rad=-0.12"))

log_rev = np.log10(rd["Number of Review"])
ax2.hist(log_rev, bins=28, color=TEAL, edgecolor="white", linewidth=0.6, alpha=0.92)
med_r, mean_r, max_r = rd["Number of Review"].median(), rd["Number of Review"].mean(), rd["Number of Review"].max()
ax2.axvline(np.log10(med_r), color=NAVY, linestyle="--", linewidth=1.8, label=f"Median = {med_r:,.0f}")
ax2.axvline(np.log10(mean_r), color=CORAL, linestyle="-.", linewidth=1.8, label=f"Mean = {mean_r:,.0f}")
ax2.set_title(f"(b) Review Volume on Log10 Scale (Rated Only, n = {len(rd):,})", pad=10)
ax2.set_xlabel("Number of Reviews (log₁₀ scale)")
ax2.set_ylabel("Number of Unique Courses")
tick_vals = [10, 100, 1000, 10000, 100000]
ax2.set_xticks([np.log10(v) for v in tick_vals])
ax2.set_xticklabels(["10", "100", "1k", "10k", "100k"])
ax2.grid(axis="y", linestyle="--", alpha=0.4)
ax2.legend(frameon=True, facecolor="white", fontsize=8.5, loc="upper right")
ax2.annotate(f"Max = {max_r:,} reviews\n(extreme popularity skew)",
             xy=(np.log10(max_r), 2), xytext=(3.82, 190),
             fontsize=8.2, color="#102A43",
             bbox=dict(boxstyle="round,pad=0.35", fc="#FFF5F2", ec=CORAL, lw=0.8),
             arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.0))

fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig1_coursera_rating_distribution.png"), dpi=180, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ------------------------------------------------------------------
# Figure 2: True NaN vs. Disguised Missingness & Heatmap by Program Type
# ------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), gridspec_kw={"width_ratios": [1.15, 1.0]})
fig.suptitle(f"Figure 2: True NaN vs. Disguised Missingness in Coursera Catalog (Unique Courses, n = {len(cd):,})",
             fontsize=13, fontweight="bold", y=1.01, color="#102A43")

fields = ["Modules", "Instructor", "Level", "Rating & Reviews\n(0.0 / 0 = unrated)", "Skill gain", "What you will learn"]
true_nan_pct = [cd["mod_nan"].mean()*100, cd["inst_nan"].mean()*100, 0, 0, 0, 0]
hidden_pct = [0, 0, cd["level_missing"].mean()*100, cd["is_unrated"].mean()*100,
              cd["skill_missing"].mean()*100, cd["wyl_missing"].mean()*100]

y = np.arange(len(fields))
ax1.barh(y, true_nan_pct, color=NAVY, height=0.6, label="True NaN (detected by .isna())")
ax1.barh(y, hidden_pct, left=true_nan_pct, color=CORAL, height=0.6, label='Disguised ("Not specified" / 0.0 placeholder)')
ax1.set_yticks(y)
ax1.set_yticklabels(fields, fontsize=9)
ax1.set_xlabel("Percentage of Unique Courses (%)")
ax1.set_xlim(0, 62)
ax1.set_title("(a) Standard vs. Disguised Missingness by Field", pad=10)
ax1.grid(axis="x", linestyle="--", alpha=0.4)
ax1.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white")
for i, (tn, hd) in enumerate(zip(true_nan_pct, hidden_pct)):
    tot = tn + hd
    cnt = int(round(tot / 100 * len(cd)))
    ax1.text(tot + 0.9, i, f"{tot:.1f}% ({cnt:,})", va="center", fontsize=8.5, fontweight="bold", color="#102A43")

type_order = ["learn", "specializations", "projects", "professional-certificates"]
type_counts = cd["url_type"].value_counts()
type_labels = [
    f"Courses\n(learn, n={type_counts['learn']:,})",
    f"Specializations\n(n={type_counts['specializations']:,})",
    f"Guided Projects\n(n={type_counts['projects']:,})",
    f"Prof. Certs\n(n={type_counts['professional-certificates']:,})",
]
hm = cd.groupby("url_type")[["wyl_missing", "skill_missing", "level_missing", "is_unrated"]].mean().reindex(type_order) * 100
hm.index = type_labels
hm.columns = ["What you\nwill learn", "Skill\ngain", "Level", "Unrated\n(0.0)"]
sns.heatmap(hm, annot=True, fmt=".1f", cmap="YlOrRd", vmin=0, vmax=60,
            cbar_kws={"label": "Missing / Unrated (%)"}, ax=ax2, linewidths=0.8, linecolor="white",
            annot_kws={"fontsize": 9.2, "fontweight": "bold"})
ax2.set_title("(b) Disguised Missingness (%) by Program Type", pad=10)
ax2.set_ylabel("")
ax2.tick_params(axis="y", rotation=0, labelsize=8.5)
ax2.tick_params(axis="x", labelsize=8.5)

fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig2_missing_and_hidden_values.png"), dpi=180, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ------------------------------------------------------------------
# Figure 3: Duration Heterogeneity & URL Duplication (PATCHED)
# Uses set_xticks/set_xticklabels so it works across all matplotlib versions
# and places 'med Xh' cleanly beneath each x-axis label.
# ------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.1))
fig.suptitle("Figure 3: Catalog Heterogeneity (Duration) & Cross-Category Duplication",
             fontsize=13, fontweight="bold", y=1.01, color="#102A43")

order_d = ["projects", "learn", "specializations", "professional-certificates"]
data_d = [cd[cd["url_type"] == t]["Duration to complete (Approx.)"].values for t in order_d]
names_d = ["Projects", "Courses", "Specializations", "Prof. Certs"]
labels_d = [f"{nm}\n(n={len(vals):,})\nmed = {np.median(vals):.0f}h" for nm, vals in zip(names_d, data_d)]

bp = ax1.boxplot(data_d, patch_artist=True,
                 medianprops=dict(color="#102A43", linewidth=2.2),
                 flierprops=dict(marker="o", markersize=3, alpha=0.32, markeredgecolor="none", markerfacecolor=SLATE))
for patch, col in zip(bp["boxes"], [AMBER, TEAL, NAVY, CORAL]):
    patch.set_facecolor(col)
    patch.set_alpha(0.85)
ax1.set_xticks(range(1, len(labels_d) + 1))
ax1.set_xticklabels(labels_d, fontsize=8.8)

q1_d, q3_d = cd["Duration to complete (Approx.)"].quantile([0.25, 0.75])
upper_fence_d = q3_d + 1.5 * (q3_d - q1_d)
ax1.set_yscale("log")
ax1.axhline(upper_fence_d, color=CORAL, linestyle="--", linewidth=1.3,
            label=f"Global IQR upper fence ({upper_fence_d:.1f} hrs)")
ax1.set_yticks([1, 2, 5, 10, 20, 50, 100, 200, 480])
ax1.get_yaxis().set_major_formatter(mticker.ScalarFormatter())
ax1.set_ylabel("Approx. Duration (Hours, log scale)")
ax1.set_title(f"(a) Duration Spread by Program Type (Unique, n = {len(cd):,})", pad=10)
ax1.grid(axis="y", linestyle="--", alpha=0.4)
ax1.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white")

vc_mult = c["Course Url"].value_counts().value_counts().sort_index()
rep_labels = [f"{k}×" for k in vc_mult.index]
rep_colors = [TEAL if k == 1 else CORAL if k >= 4 else AMBER for k in vc_mult.index]
bars2 = ax2.bar(rep_labels, vc_mult.values, color=rep_colors, width=0.62, edgecolor="white", linewidth=0.8)
ax2.set_title(f"(b) How Often Each Unique URL Appears (Raw n = {len(c):,})", pad=10)
ax2.set_xlabel("Times Same Course URL Appears Across Keywords")
ax2.set_ylabel("Number of Unique Course URLs")
ax2.set_ylim(0, vc_mult.max() * 1.18)
ax2.grid(axis="y", linestyle="--", alpha=0.4)
for b, v in zip(bars2, vc_mult.values):
    ax2.text(b.get_x() + b.get_width()/2, v + 80, f"{v:,}\n({v/len(cd)*100:.1f}%)",
             ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#102A43")
n_rep_urls = int((c["Course Url"].value_counts() > 1).sum())
n_extra_rows = len(c) - len(cd)
ax2.annotate(f"{n_rep_urls:,} URLs repeated\n→ {n_extra_rows:,} extra rows ({n_extra_rows/len(c)*100:.1f}%)",
             xy=(1.42, 920), xytext=(2.35, 2900),
             fontsize=8.3, color="#102A43",
             bbox=dict(boxstyle="round,pad=0.35", fc="#FFF5F2", ec=CORAL, lw=0.8),
             arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.0))

fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig3_duration_and_duplication.png"), dpi=180, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ------------------------------------------------------------------
# Figure 4: Spearman Rank Correlation Heatmap (PATCHED: dynamic n_level)
# ------------------------------------------------------------------
n_level = int(rd["level_ord"].notna().sum())
pretty_names = ["Rating\n(1–5)", "Reviews\n(log₁₊ₓ)", "Duration\n(log₁₊ₓ)", "Skills\ncount", "Modules\ncount", "Level\n(1–3)", "WYL\nmissing"]
corr_mat = rd[corr_cols].corr(method="spearman")
corr_mat.index = pretty_names
corr_mat.columns = pretty_names

fig, ax = plt.subplots(figsize=(8.2, 6.4))
mask = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)
sns.heatmap(corr_mat, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-0.6, vmax=0.6,
            square=True, linewidths=0.8, linecolor="white",
            cbar_kws={"label": "Spearman Rank Correlation (ρ)", "shrink": 0.8},
            annot_kws={"fontsize": 9.5, "fontweight": "bold"}, ax=ax)
ax.set_title(f"Figure 4: Spearman Correlation Heatmap of Coursera Features\n(Rated Unique Courses, n = {len(rd):,}; Level non-missing n = {n_level:,})",
             fontsize=12.2, fontweight="bold", pad=14, color="#102A43")
ax.tick_params(axis="x", rotation=0, labelsize=9)
ax.tick_params(axis="y", rotation=0, labelsize=9)

fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig4_feature_correlation_heatmap.png"), dpi=180, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ------------------------------------------------------------------
# Figure 5: ESCO v1.2.1 Skills-per-Occupation & Proxy-Role Overlap
# ------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), gridspec_kw={"width_ratios": [1.1, 1.0]})
fig.suptitle("Figure 5: ESCO v1.2.1 Occupation–Skill Structure & AI PM Proxy-Role Gap",
             fontsize=13, fontweight="bold", y=1.01, color="#102A43")

ax1.hist(spo, bins=32, color="#486581", edgecolor="white", linewidth=0.5, alpha=0.88)
ax1.axvline(spo.median(), color=SLATE, linestyle=":", linewidth=1.8, label=f"All occ. median = {spo.median():.0f}")
for lbl, rkey, col in [
    ("ICT PM", "ICT product manager", TEAL),
    ("PM", "product manager", AMBER),
    ("AI Eng", "artificial intelligence engineer", CORAL),
    ("Data Sci", "data scientist", NAVY),
]:
    cnt = len(role_sets[rkey])
    ax1.axvline(cnt, color=col, linestyle="--", linewidth=2.0, label=f"{lbl} ({cnt})")
ax1.set_title(f"(a) Skills per Occupation (n = {len(spo):,} Occupations)", pad=10)
ax1.set_xlabel("Number of Linked Skills (Essential + Optional)")
ax1.set_ylabel("Number of Occupations")
ax1.grid(axis="y", linestyle="--", alpha=0.4)
ax1.legend(loc="upper right", fontsize=8.1, frameon=True, facecolor="white")

short_lbls = [
    f"Product\nManager\n({len(role_sets['product manager'])})",
    f"ICT Product\nManager\n({len(role_sets['ICT product manager'])})",
    f"AI\nEngineer\n({len(role_sets['artificial intelligence engineer'])})",
    f"Data\nScientist\n({len(role_sets['data scientist'])})",
]
n_roles = len(roles)
plot_mat = np.full((n_roles, n_roles), np.nan)
annot_mat = np.empty((n_roles, n_roles), dtype=object)
for i in range(n_roles):
    for j in range(n_roles):
        inter = len(role_sets[roles[i]] & role_sets[roles[j]])
        union = len(role_sets[roles[i]] | role_sets[roles[j]])
        if i == j:
            annot_mat[i, j] = f"{len(role_sets[roles[i]])}\n(self)"
        else:
            plot_mat[i, j] = inter
            annot_mat[i, j] = f"{inter}\n(J={inter/union:.2f})"

sns.heatmap(plot_mat, annot=annot_mat, fmt="", cmap="Blues", vmin=0, vmax=25,
            square=True, linewidths=1.0, linecolor="white",
            cbar_kws={"label": "Shared Skills Count (Off-Diagonal)"},
            annot_kws={"fontsize": 9.2, "fontweight": "bold"}, ax=ax2)
for i in range(n_roles):
    ax2.add_patch(plt.Rectangle((i, i), 1, 1, fill=True, facecolor="#E4E7EB", edgecolor="white", lw=1.0))
ax2.set_xticks(np.arange(n_roles) + 0.5)
ax2.set_yticks(np.arange(n_roles) + 0.5)
ax2.set_xticklabels(short_lbls, fontsize=8.3)
ax2.set_yticklabels(short_lbls, fontsize=8.3, rotation=0)
ax2.set_title("(b) Shared Skills & Jaccard Across AI PM Proxy Roles", pad=10)

fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig5_esco_proxy_roles_overlap.png"), dpi=180, bbox_inches="tight", facecolor="white")
plt.close(fig)

print("\nSaved all 5 figures cleanly to:", os.path.abspath(OUT_DIR))
