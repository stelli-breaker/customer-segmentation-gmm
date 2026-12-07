# GMM 1 – Customer Value & Activity (Phase 1 Report & Meeting Brief)

**Owner:** Stelli (`Student 1 – GMM1`)  
**Dataset:** Customer Personality Analysis (`2,240` raw records, `29` columns)  
**Phase 1 Goal:** Explore data quality, engineer and analyze GMM 1 features, and prepare a clean, documented feature table. **No GMM training performed in Phase 1.**

---

## 1. Experiment Overview & Objective

- **Experiment Name:** GMM 1 – Customer Value & Activity
- **Selected Features:**
  - `TotalSpending` (engineered)
  - `TotalPurchases` (engineered)
  - `Recency` (original)
- **Identifier Kept (Not a Model Feature):** `ID` (retained only for matching records across experiments and post-clustering inspection).
- **Objective:** Discover distinct customer segments based on total monetary value (`TotalSpending`), purchasing frequency (`TotalPurchases`), and how recently they interacted (`Recency`).
- **Key Questions for Phase 2 Modeling:**
  1. Which customers spend the most?
  2. Are frequent buyers also high spenders?
  3. Can we distinguish active (low `Recency`) and less active (high `Recency`) customer groups?

---

## 2. Task 1 & Task 2 – Data Understanding & Quality Audit

### Dataset Scope
- Raw rows: **2,240** (`29` columns across demographics, product spending, purchase channels, activity, and marketing campaigns).
- Constant zero-variance columns (not used in GMM 1): `Z_CostContact` (always `3`), `Z_Revenue` (always `11`).
- No negative numerical values were found in any column.

### Data Quality Findings & Cleaning Decisions

| Issue | Count | Affects GMM 1 Directly? | Decision Taken (Primary Table) | Reasoning |
| --- | ---: | --- | --- | --- |
| Exact full-row duplicates | 0 | No | — | Every row has a unique `ID`. |
| Duplicate `ID`s | 0 | No | — | All `2,240` `ID` values are unique. |
| **Duplicates ignoring `ID`** | **182** | **Yes** | **Dropped (`keep='first'`)** → `N = 2,058` | 358 rows belong to identical customer profiles assigned different `ID`s; keeping duplicates would distort Gaussian component weights and covariances. |
| Missing `Income` | 24 | No | **Kept** in `gmm1_features_clean.csv` | `Income` is not used in GMM 1 (`TotalSpending`, `TotalPurchases`, `Recency` have **0** missing values). Also exported `gmm1_features_strict_team.csv` (`N = 2,024`) if the team enforces identical rows with GMM 4. |
| `Year_Birth < 1920` (`1893, 1899, 1900`) | 3 | No | **Kept** in primary table; dropped in strict table | `Year_Birth` is not in GMM 1; flagged for alignment with Azim (GMM 4). |
| Extreme `Income` (`> 150,000`, incl. `666,666`) | 8 (`1` at `666,666`) | No | **Kept** in primary table; `666,666` dropped in strict table | `Income` is not in GMM 1; flagged for alignment with GMM 4. |
| `TotalPurchases == 0` (`Web+Catalog+Store = 0`) | 6 | Mildly (edge case) | **Kept** in primary table; dropped in strict table | IDs `5555, 3955, 6862, 11110, 9931, 11181` have `TotalSpending` between `5` and `9` despite `0` Web/Catalog/Store purchases (some have `NumDealsPurchases = 15`). Critical for Ali (GMM 2–3) because `TotalPurchases == 0` causes division by zero in `OnlineShare`/`CatalogShare`. |
| Extreme single-channel / high-spend anomalies | 3 (`TotalSpending` IQR upper outliers `> 2510.6`); 1 (`ID 8720`: `TotalPurchases = 1`, `TotalSpending = 1,679`) | Yes | **Kept** for now (flagged) | Legitimate high-value customers (top 5% spenders `>= 1,779.45`) or single-bulk meat buyer (`ID 8720`, `MntMeatProducts = 1,607`). Should be evaluated with `log`/`sqrt`/Yeo-Johnson vs. robust covariance in Phase 2 rather than silently deleting high spenders. |

---

## 3. Task 3 – Feature Engineering Definitions

Following the team's shared definitions in Section 2:

1. **`TotalSpending`** (Engineered):
   $$\text{TotalSpending} = \text{MntWines} + \text{MntFruits} + \text{MntMeatProducts} + \text{MntFishProducts} + \text{MntSweetProducts} + \text{MntGoldProds}$$
   - *Why selected:* Measures overall monetary customer value across all six product categories.
2. **`TotalPurchases`** (Engineered):
   $$\text{TotalPurchases} = \text{NumWebPurchases} + \text{NumCatalogPurchases} + \text{NumStorePurchases}$$
   - *Why selected:* Measures purchasing frequency across the three sales channels. Note that `NumDealsPurchases` is **not** added here per the shared team definition (avoiding double-counting deal purchases that also occur via web/catalog/store).
3. **`Recency`** (Original):
   - Days since the customer's last purchase (`0` = most recent, `99` = least recent).
   - *Why selected:* Captures current engagement/activity level independently of cumulative spending.

---

## 4. Task 4 – Exploratory Analysis & Observations (`N = 2,058`)

### Descriptive Statistics

| Feature | Mean | Std | Min | 25% | Median | 75% | Max | IQR | Skewness | Kurtosis |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TotalSpending` | 606.24 | 602.84 | 5 | 69.0 | 396.5 | 1,046.5 | 2,525 | 977.5 | **0.8667** | -0.3276 |
| `TotalPurchases` | 12.53 | 7.19 | 0 | 6.0 | 12.0 | 18.0 | 32 | 12.0 | **0.2959** | -1.1108 |
| `Recency` | 48.95 | 29.00 | 0 | 24.0 | 49.0 | 74.0 | 99 | 50.0 | **0.0021** | -1.2063 |

### Correlations (Pearson / Spearman)

| Pair | Pearson $r$ | Spearman $\rho$ | Observation |
| --- | ---: | ---: | --- |
| `TotalSpending` vs. `TotalPurchases` | **0.8179** | **0.9073** | Very strong positive relationship: frequent buyers usually spend much more, though spread widens noticeably above `10` purchases (`TotalSpending` ranges from ~`300` to `2,525`). |
| `TotalSpending` vs. `Recency` | **0.0134** | **0.0151** | Virtually zero correlation; high-value and low-value customers appear across all recency levels. |
| `TotalPurchases` vs. `Recency` | **0.0015** | **0.0077** | Virtually zero correlation; purchase frequency is independent of days since last purchase. |

### Key Visual Findings
- **Distributions (`reports/figures/01_gmm1_distributions_raw.png`):**
  - `TotalSpending` is right-skewed (`skew = 0.87`) with a heavy concentration of low-spend customers (`25%` spend `<= 69`) and a long upper tail (`max = 2,525`).
  - `TotalPurchases` is clearly **bimodal**, with peaks around `4–7` purchases and `16–18` purchases.
  - `Recency` is almost perfectly **uniform** on `[0, 99]` (`mean = 49.0`, `median = 49.0`, `kurtosis = -1.21`).
- **Pre-training Quadrant Check (`reports/figures/04_gmm1_value_activity_quadrants.png`):**
  - Splitting at the medians (`TotalPurchases = 12`, `TotalSpending = 396.5`):
    - High-Frequency & High-Spend: **1,009** (`49.0%`)
    - Low-Frequency & Low-Spend: **961** (`46.7%`)
    - High-Frequency & Low-Spend: **68** (`3.3%`)
    - Low-Frequency & High-Spend: **20** (`1.0%`)
  - Meanwhile, `Recency` cuts orthogonally across all value levels, indicating that GMM will likely find segments differentiated along both a **value/frequency axis** and an **activity (recency) axis** (or within the wide high-spend fan).

---

## 5. Task 5 – Feature Preparation, Transformations & Scaling Plan

### Scale & Skewness Issues
1. **Large scale mismatch:** `TotalSpending` (`std = 602.84`) has **~84×** the standard deviation of `TotalPurchases` (`std = 7.19`) and **~21×** that of `Recency` (`std = 29.00`). Unscaled features would cause GMM initialization and covariances to be dominated by `TotalSpending`.
2. **Skewness & Transformation Effects (verified on `N = 2,058`):**

| Feature | Raw Skew | `sqrt` Skew | `log1p` Skew | Yeo-Johnson Skew | Recommendation for Phase 2 |
| --- | ---: | ---: | ---: | ---: | --- |
| `TotalSpending` | `0.8667` | `0.2872` | `-0.3804` | `-0.1216` ($\lambda = 0.1789$) | Apply **`sqrt`** or **`Yeo-Johnson`** (or test `log1p` vs. `sqrt` via BIC/visual cluster quality), followed by **`StandardScaler`**. |
| `TotalPurchases` | `0.2959` | `-0.0998` | `-0.4491` | `-0.0979` ($\lambda = 0.3997$) | Apply **`sqrt`** or **`Yeo-Johnson`** (note: `log1p` slightly over-skews it to `-0.45` and creates a gap near zero), followed by **`StandardScaler`**. |
| `Recency` | `0.0021` | `-0.6285` | `-1.5497` | — | **Do NOT nonlinearly transform `Recency`** (`log1p` introduces severe negative skew of `-1.55`). Apply **`StandardScaler` only**. |

### Generated Output Tables (`data/processed/`)
- `gmm1_features_clean.csv` (`2,058` rows × `4` cols: `ID, TotalSpending, TotalPurchases, Recency`) — **Primary Phase 1 deliverable**.
- `gmm1_features_strict_team.csv` (`2,024` rows × `4` cols) — Optional strictly filtered table matching GMM 2–4 exclusion rules.
- `gmm1_features_scaled_candidates.csv` (`2,058` rows) — Pre-computed candidate transformations (`std`, `sqrt_std`, `log1p_std`, `yeo_johnson_std`, `robust`) ready for Phase 2 comparison.

---

## 6. Unresolved Questions for the December 3 Team Meeting

1. **Shared Row Exclusion Rule:** Should all three experiments (GMM 1, GMM 2–3, GMM 4) drop the **182 non-ID duplicates** (`N = 2,058`)? And should GMM 1 also drop the **24 missing-`Income`**, **3 `Year_Birth < 1920`**, **1 `Income = 666,666`**, and **6 `TotalPurchases == 0`** rows (`N = 2,024`) so every experiment runs on the exact same customer set?
2. **Treatment of `ID 8720` (`TotalPurchases = 1`, `TotalSpending = 1,679`, `Income = NaN`):** Keep as a genuine bulk-meat outlier or exclude?
3. **Standardized Preprocessing Pipeline:** Should the team agree on feature-selective transformation (`sqrt` or `Yeo-Johnson` only on skewed spend/frequency features, linear `StandardScaler` on `Recency`) before training `GaussianMixture(covariance_type='full' | 'diag')` and comparing BIC?
4. **Definition Check on `NumDealsPurchases`:** Confirm everyone excludes `NumDealsPurchases` from `TotalPurchases` (`Web + Catalog + Store`) as written in Section 2.
