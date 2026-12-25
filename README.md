# SkillBridge-AI-Pilot-Recommender-COSC873
# SkillBridge AI — COSC 873 Exploratory Data Analysis

**Course:** COSC 873 — Applied Machine Learning and Applications  
**Project Title:** A Skill-Gap-Driven Hybrid Course Recommender System for Mid-Career Professionals and Graduates Transitioning into AI Product Management in Nigeria  
**Student:** Ambrose Sylvanus Ndukwe Joshua (PG/26/0680)

## Repository Contents
* `skillbridge_eda.ipynb` — Reproducible Jupyter/Colab notebook covering all Section 3 EDA checks and visualizations.
* `skillbridge_eda.py` — Standalone Python script mirroring the notebook.
* `figures/` — Exported Section 3.2 figures (`fig1`–`fig5`).
* `requirements.txt` — Python dependencies.

## Datasets (Not Committed to This Repo)
Raw third-party CSV files are excluded via `.gitignore` to comply with redistribution terms and keep the repository lightweight. Place these five files in the project root (or update `DATA_DIR` in Cell 1):
1. `CourseraDataset-Clean.csv` (Coursera course catalog — 8,370 rows × 13 cols) — *[add Kaggle/source link]*
2. `occupations_en.csv` (ESCO v1.2.1 — 3,043 rows → 3,039 unique URIs) — *[add official ESCO portal link]*
3. `skills_en.csv` (ESCO v1.2.1 — 13,960 rows → 13,939 unique URIs)
4. `occupationSkillRelations_en.csv` (ESCO v1.2.1 — 126,051 rows)
5. `skillSkillRelations_en.csv` (ESCO v1.2.1 — 5,818 rows)

## How to Reproduce
```bash
pip install -r requirements.txt
# Place the 5 CSVs in the repo root (or edit DATA_DIR in skillbridge_eda.py / Cell 1)
python skillbridge_eda.py
```
Or upload `skillbridge_eda.ipynb` and the 5 CSVs to **Google Colab**, then select **Runtime → Run all**.

## Key EDA Summary
* **Duplication:** Deduplicating Coursera by `Course Url` reduces `8,370` raw rows to `6,093` unique courses (`2,277` extra rows removed, `27.20%`).
* **Disguised Missingness (unique courses):** `What you will learn` is `"Not specified"` for `3,051` (`50.07%`), `Skill gain` for `2,183` (`35.83%`), and `1,068` (`17.53%`) are unrated placeholders (`Rating == 0.0` and `Number of Review == 0`).
* **Target Skew:** Among `5,025` rated unique courses, `4,369` (`86.95%`) have ratings `>= 4.5` (`6.66:1` imbalance ratio).
* **ESCO Proxy Roles:** `267` unique skills span all 4 proxy roles (`135` across `ICT product manager ∪ artificial intelligence engineer`), with `19` shared between AI Engineer & Data Scientist, `7` between Product Manager & ICT PM, and `4` between ICT PM & AI Engineer.

## Key Figures
![Figure 1: Coursera Proxy Target and Review Skew](figures/fig1_coursera_rating_distribution.png)
![Figure 2: True NaN vs Disguised Missingness](figures/fig2_missing_and_hidden_values.png)
![Figure 3: Catalog Heterogeneity and URL Duplication](figures/fig3_duration_and_duplication.png)
![Figure 4: Spearman Feature Correlation Heatmap](figures/fig4_feature_correlation_heatmap.png)
![Figure 5: ESCO Occupation-Skill Structure and Proxy-Role Overlap](figures/fig5_esco_proxy_roles_overlap.png)
