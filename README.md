# Student Placement Prediction & Data Quality Audit

End-to-end binary classification (`Placement`: `Yes` / `No`), schema validation, training-set statistical diagnostics, synthetic-rule investigation, and an interactive Gradio demo on Kaggle's **`CollegePlacement.csv`** dataset (**10,000 students, 10 columns**).

---

## 1. Overview

This project builds a classification pipeline on `CollegePlacement.csv` (**`8,341 No` / `83.4%`** vs. **`1,659 Yes` / `16.6%`**), focusing on **domain validation, imbalanced-class evaluation, and inspecting why tree models hit near-100% accuracy**.

| Property | Value |
|---|---|
| **Dataset** | Kaggle `CollegePlacement.csv` (`10,000 × 10`) |
| **Target** | `Placement` (`83.4% No` / `16.6% Yes`) |
| **Split** | Stratified `80/20` (`8,000` train / `2,000` test, `seed = 42`) |
| **Cross-validation** | 5-fold `StratifiedKFold` on training data only |
| **Primary metrics** | CV F1 (`Placed = 1`), ROC-AUC, and PR-AUC |

---

## 2. Data Quality & Preprocessing

| Check / Step | Finding | Action |
|---|---|---|
| **Missing values & duplicates** | `0` nulls, `0` duplicate rows | No imputation or deduplication needed |
| **Categorical allowlists** | `Internship_Experience`, `Placement` ∈ `{'Yes', 'No'}` (`0` whitespace issues) | Encoded via `OneHotEncoder(drop='if_binary', handle_unknown='ignore')` |
| **Out-of-range `CGPA`** | **`249` rows > `10.0`** (max `10.46`; `CGPA - Prev_Sem_Result` in `[-0.50, +0.50]`, std `0.2870`) | Clipped to valid `[0.0, 10.0]` domain bound; all `10,000` students retained |
| **Extreme statistical values** | Valid extreme `IQ` values (`41–158`) | Kept all `10,000` rows (no pre-split IQR outlier deletion) |
| **`College_ID` (`100` IDs)** | Rate std `0.0376` vs. binomial noise expectation `0.0372` | Dropped as a non-predictive identifier |
| **Leakage prevention** | Scaling & encoding inside `ColumnTransformer` + `Pipeline` | Fitted strictly inside each training CV fold |

---

## 3. Feature Relevance Diagnostics (`X_train`, `n = 8,000`)

Computed strictly on the training split (with `CGPA` clipped to `[0, 10]`):

| Feature | Pearson `r` | Spearman `ρ` | ANOVA `F` | ANOVA `p` | Mutual Info | Role |
|---|---|---|---|---|---|---|
| `Communication_Skills` | `+0.3202` | `+0.3204` | `913.42` | `0.0000` | `0.0777` | Key driver |
| `CGPA` *(clipped)* | `+0.3177` | `+0.3204` | `897.58` | `0.0000` | `0.0670` | Key driver |
| `IQ` | `+0.2885` | `+0.2912` | `726.35` | `0.0000` | `0.0662` | Key driver |
| `Prev_Sem_Result` | `+0.3134` | `+0.3145` | `871.37` | `0.0000` | `0.0601` | Proxy for `CGPA` (`r = 0.9812`) |
| `Projects_Completed` | `+0.2199` | `+0.2197` | `406.45` | `0.0000` | `0.0469` | Key driver |
| `Academic_Performance` | `-0.0111` | `-0.0110` | `0.98` | `0.3210` | `0.0007` | Noise |
| `Extra_Curricular_Score` | `-0.0044` | `-0.0044` | `0.15` | `0.6972` | `0.0007` | Noise |
| `Internship_Experience` | `-0.0104` | `-0.0104` | `0.87` | `0.3512` | `0.0001` | Noise (`2×2 χ² = 0.8130`, `p = 0.3672`) |

---

## 4. Model Comparison Results

All `6` models use the same `scikit-learn` `Pipeline` (`StandardScaler` + `OneHotEncoder`), ranked by **5-fold Stratified CV F1 (`Placed = 1`)** with held-out test metrics (`n = 2,000`):

| Model | CV F1 (SD) | CV ROC-AUC | Test Acc | Test Prec | Test Recall | Test F1 | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|---|---|---|---|---|
| **Gradient Boosting** | `0.9989` (`0.0023`) | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| **Decision Tree (depth=4)** | `0.9985` (`0.0030`) | `0.9989` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| **Random Forest** | `0.9981` (`0.0029`) | `1.0000` | `0.9980` | `1.0000` | `0.9880` | `0.9939` | `1.0000` | `1.0000` |
| **Gaussian NB** | `0.6885` (`0.0199`) | `0.9154` | `0.9035` | `0.7603` | `0.6114` | `0.6778` | `0.9183` | `0.7680` |
| **Logistic Regression (balanced)** | `0.6585` (`0.0083`) | `0.9400` | `0.8670` | `0.5657` | `0.8554` | `0.6811` | `0.9459` | `0.7810` |
| **Dummy (most_frequent)** | `0.0000` (`0.0000`) | `0.5000` | `0.8340` | `0.0000` | `0.0000` | `0.0000` | `0.5000` | `0.1660` |

The `Dummy` baseline achieves **`83.40%` accuracy** while detecting **`0%`** of placed students — illustrating why F1 and PR-AUC are essential on imbalanced targets.

---

## 5. Synthetic Rule Diagnosis & Unsupervised Sanity Check

Inspecting the unscaled depth-4 Decision Tree explains why axis-aligned trees hit `1.000` while linear models plateau near `0.66` CV F1. The dataset label follows an **exact 3-of-4 threshold rule**:

- `IQ > 110`
- `CGPA > 8.0`
- `Communication_Skills >= 8`
- `Projects_Completed >= 2`

| Rule Variant Across All `10,000` Clipped Rows | Exact Matches |
|---|---|
| At least 3 of 4 met (**`CGPA > 8.0`**) | **`10,000 / 10,000` (`100.00%`)** |
| At least 3 of 4 met (`CGPA >= 8.0`) | `9,994 / 10,000` (`99.94%`) |

- **Unsupervised check (K-Means + PCA):** `KMeans(k=3)` on standardized features produces **Adjusted Rand Index = `0.0438`** against `Placement` (Silhouette `0.1420`; PCA `PC1 = 24.8%`, `PC2 = 13.1%`), confirming that global feature variance does not separate placed from unplaced students without labels.

---

## 6. Repository Structure

| Path | Description |
|---|---|
| `notebooks/student_placement_prediction.ipynb` | Executed notebook: schema validation, stats table, CV pipelines, rule audit, clustering (`7` plots) |
| `app/app.py` | Standalone Gradio web demo (`http://127.0.0.1:7860`, trains depth-4 pipeline on startup in `< 0.1 s`) |
| `data/CollegePlacement.csv` | Public Kaggle dataset (`10,000 × 10`) |
| `requirements.txt` | Python dependencies for the notebook and Gradio demo |
| `.gitignore` | Excludes caches, checkpoints, `.env`, `.venv/`, and `*.pkl` files |
| `README.md` | Project overview, statistical diagnostics, and verified results |

---

## 7. How to Run Locally

```bash
git clone https://github.com/ZiadLeydham/student-placement-prediction.git
cd student-placement-prediction
pip install -r requirements.txt
```

- **Run the analysis notebook:**
  ```bash
  jupyter notebook notebooks/student_placement_prediction.ipynb
  ```
- **Launch the interactive Gradio demo:**
  ```bash
  python app/app.py
  ```
  Opens locally at `http://127.0.0.1:7860` (and can also be hosted free on Hugging Face Spaces with `app/app.py`, `data/CollegePlacement.csv`, and `requirements.txt`).

---

## 8. Limitations

- **Synthetic dataset:** `CollegePlacement.csv` is synthetically generated from an exact 3-of-4 threshold rule with unclipped `CGPA` noise; near-perfect tree accuracy reflects recovering those synthetic boundaries rather than real-world university placement predictability.
