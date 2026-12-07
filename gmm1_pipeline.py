"""Phase 1 Data Preparation & Exploratory Analysis Pipeline for GMM 1 (Stelli).

Experiment: GMM 1 - Customer Value & Activity
Selected features: TotalSpending, TotalPurchases, Recency
Constraint: Phase 1 only - NO GMM model training is performed in this script.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.preprocessing import PowerTransformer, RobustScaler, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "marketing_campaign.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

SPENDING_COLS = [
    "MntWines",
    "MntFruits",
    "MntMeatProducts",
    "MntFishProducts",
    "MntSweetProducts",
    "MntGoldProds",
]
PURCHASE_COLS = [
    "NumWebPurchases",
    "NumCatalogPurchases",
    "NumStorePurchases",
]
GMM1_FEATURES = ["TotalSpending", "TotalPurchases", "Recency"]


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the tab-separated Customer Personality Analysis dataset."""
    return pd.read_csv(path, sep="\t")


def audit_data_quality(df: pd.DataFrame) -> dict:
    """Inspect missing values, duplicates, constant columns, and anomalies."""
    feature_cols_no_id = [c for c in df.columns if c != "ID"]
    spending_tmp = df[SPENDING_COLS].sum(axis=1)
    purchases_tmp = df[PURCHASE_COLS].sum(axis=1)

    iqr_outliers = {}
    for name, series in [
        ("TotalSpending", spending_tmp),
        ("TotalPurchases", purchases_tmp),
        ("Recency", df["Recency"]),
    ]:
        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower = float(q1 - 1.5 * iqr)
        upper = float(q3 + 1.5 * iqr)
        count = int(((series < lower) | (series > upper)).sum())
        iqr_outliers[name] = {
            "q1": float(q1),
            "q3": float(q3),
            "iqr": float(iqr),
            "lower_bound": lower,
            "upper_bound": upper,
            "outlier_count": count,
        }

    constant_cols = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    missing_counts = {k: int(v) for k, v in df.isna().sum().items() if v > 0}

    return {
        "raw_rows": int(len(df)),
        "raw_columns": int(df.shape[1]),
        "missing_values": missing_counts,
        "exact_row_duplicates": int(df.duplicated().sum()),
        "duplicate_ids": int(df["ID"].duplicated().sum()),
        "duplicates_ignoring_id": int(df.duplicated(subset=feature_cols_no_id).sum()),
        "constant_columns": constant_cols,
        "unrealistic_year_birth_lt_1920": int((df["Year_Birth"] < 1920).sum()),
        "unrealistic_income_gt_150k": int((df["Income"] > 150000).sum()),
        "income_666666_count": int((df["Income"] == 666666).sum()),
        "total_spending_zero_count": int((spending_tmp == 0).sum()),
        "total_purchases_zero_count": int((purchases_tmp == 0).sum()),
        "zero_purchase_ids": df.loc[purchases_tmp == 0, "ID"].astype(int).tolist(),
        "iqr_outliers_raw": iqr_outliers,
    }


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute GMM1 engineered features according to shared team definitions."""
    out = df.copy()
    out["TotalSpending"] = out[SPENDING_COLS].sum(axis=1)
    out["TotalPurchases"] = out[PURCHASE_COLS].sum(axis=1)
    return out


def build_clean_tables(df_feat: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create primary clean GMM1 table, team-aligned strict table, and candidate scaled table."""
    raw_feature_cols = [c for c in df_feat.columns if c not in ["ID", *GMM1_FEATURES]]

    # Primary GMM1 clean table: remove exact customer duplicates (ignoring ID)
    # Keep rows with missing Income or unrealistic Year_Birth because GMM1 does not use them.
    df_dedup = df_feat.drop_duplicates(subset=raw_feature_cols, keep="first").copy()
    clean_table = df_dedup[["ID", *GMM1_FEATURES]].reset_index(drop=True)

    # Strict team-aligned table: additionally drops rows flagged for GMM2-4 compatibility
    # (missing Income, Year_Birth < 1920, Income == 666666, TotalPurchases == 0)
    strict_mask = (
        df_dedup["Income"].notna()
        & (df_dedup["Year_Birth"] >= 1920)
        & (df_dedup["Income"] != 666666)
        & (df_dedup["TotalPurchases"] > 0)
    )
    strict_table = df_dedup.loc[strict_mask, ["ID", *GMM1_FEATURES]].reset_index(drop=True)

    # Candidate transformed & scaled representations (for Phase 2 comparison, NOT trained here)
    candidates = clean_table[["ID"]].copy()
    candidates["TotalSpending_raw"] = clean_table["TotalSpending"]
    candidates["TotalPurchases_raw"] = clean_table["TotalPurchases"]
    candidates["Recency_raw"] = clean_table["Recency"]

    # Option A: StandardScaler on raw features
    std_raw = StandardScaler().fit_transform(clean_table[GMM1_FEATURES])
    for idx, col in enumerate(GMM1_FEATURES):
        candidates[f"{col}_std"] = std_raw[:, idx]

    # Option B: sqrt on skewed count/spend features + StandardScaler (recommended candidate)
    sqrt_df = clean_table[GMM1_FEATURES].copy()
    sqrt_df["TotalSpending"] = np.sqrt(sqrt_df["TotalSpending"])
    sqrt_df["TotalPurchases"] = np.sqrt(sqrt_df["TotalPurchases"])
    std_sqrt = StandardScaler().fit_transform(sqrt_df)
    candidates["TotalSpending_sqrt_std"] = std_sqrt[:, 0]
    candidates["TotalPurchases_sqrt_std"] = std_sqrt[:, 1]
    candidates["Recency_linear_std"] = std_sqrt[:, 2]

    # Option C: log1p on TotalSpending & TotalPurchases + StandardScaler
    log_df = clean_table[GMM1_FEATURES].copy()
    log_df["TotalSpending"] = np.log1p(log_df["TotalSpending"])
    log_df["TotalPurchases"] = np.log1p(log_df["TotalPurchases"])
    std_log = StandardScaler().fit_transform(log_df)
    candidates["TotalSpending_log1p_std"] = std_log[:, 0]
    candidates["TotalPurchases_log1p_std"] = std_log[:, 1]

    # Option D: Yeo-Johnson on TotalSpending & TotalPurchases + StandardScaler
    pt = PowerTransformer(method="yeo-johnson", standardize=True)
    yj_spend_purch = pt.fit_transform(clean_table[["TotalSpending", "TotalPurchases"]])
    candidates["TotalSpending_yj_std"] = yj_spend_purch[:, 0]
    candidates["TotalPurchases_yj_std"] = yj_spend_purch[:, 1]

    # Option E: RobustScaler on raw features
    rob_raw = RobustScaler().fit_transform(clean_table[GMM1_FEATURES])
    for idx, col in enumerate(GMM1_FEATURES):
        candidates[f"{col}_robust"] = rob_raw[:, idx]

    return clean_table, strict_table, candidates


def compute_feature_summary(clean_table: pd.DataFrame) -> dict:
    """Compute distribution stats, transformation skewness, and correlations."""
    feats = clean_table[GMM1_FEATURES]
    desc = feats.describe().T
    desc["median"] = feats.median()
    desc["iqr"] = desc["75%"] - desc["25%"]
    desc["skewness"] = feats.apply(skew)
    desc["kurtosis"] = feats.apply(kurtosis)

    pt = PowerTransformer(method="yeo-johnson", standardize=True)
    yj = pt.fit_transform(feats[["TotalSpending", "TotalPurchases"]])

    transform_skew = {
        "TotalSpending": {
            "raw": float(skew(feats["TotalSpending"])),
            "sqrt": float(skew(np.sqrt(feats["TotalSpending"]))),
            "log1p": float(skew(np.log1p(feats["TotalSpending"]))),
            "yeo_johnson": float(skew(yj[:, 0])),
        },
        "TotalPurchases": {
            "raw": float(skew(feats["TotalPurchases"])),
            "sqrt": float(skew(np.sqrt(feats["TotalPurchases"]))),
            "log1p": float(skew(np.log1p(feats["TotalPurchases"]))),
            "yeo_johnson": float(skew(yj[:, 1])),
        },
        "Recency": {
            "raw": float(skew(feats["Recency"])),
            "sqrt": float(skew(np.sqrt(feats["Recency"]))),
            "log1p": float(skew(np.log1p(feats["Recency"]))),
        },
    }

    return {
        "rows_clean": int(len(clean_table)),
        "descriptive_stats": desc.round(4).to_dict(orient="index"),
        "transformation_skewness": {
            k: {tk: round(tv, 4) for tk, tv in v.items()}
            for k, v in transform_skew.items()
        },
        "yeo_johnson_lambdas": {
            "TotalSpending": round(float(pt.lambdas_[0]), 4),
            "TotalPurchases": round(float(pt.lambdas_[1]), 4),
        },
        "pearson_correlation": feats.corr(method="pearson").round(4).to_dict(),
        "spearman_correlation": feats.corr(method="spearman").round(4).to_dict(),
    }


def generate_plots(clean_table: pd.DataFrame, df_raw_feat: pd.DataFrame) -> None:
    """Generate exploratory Phase 1 visualizations for GMM1."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )

    colors = ["#1f77b4", "#2ca02c", "#ff7f0e"]

    # 1. Raw Distributions + Boxplots
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), gridspec_kw={"height_ratios": [3, 1]})
    for idx, col in enumerate(GMM1_FEATURES):
        s = clean_table[col]
        ax_hist = axes[0, idx]
        ax_box = axes[1, idx]

        ax_hist.hist(s, bins=30, color=colors[idx], alpha=0.75, edgecolor="white")
        mean_val = s.mean()
        med_val = s.median()
        ax_hist.axvline(mean_val, color="crimson", linestyle="--", linewidth=1.6, label=f"Mean: {mean_val:.1f}")
        ax_hist.axvline(med_val, color="black", linestyle="-", linewidth=1.6, label=f"Median: {med_val:.1f}")
        ax_hist.set_title(f"{col} (skew={skew(s):.2f})", fontsize=12, fontweight="bold")
        ax_hist.set_ylabel("Customer Count" if idx == 0 else "")
        ax_hist.legend(frameon=True, fontsize=9)

        ax_box.boxplot(s, orientation="horizontal", patch_artist=True, boxprops=dict(facecolor=colors[idx], alpha=0.5))
        ax_box.set_yticks([])
        ax_box.set_xlabel(col)

    fig.suptitle(f"GMM 1 Selected Feature Distributions (Clean N={len(clean_table)})", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_gmm1_distributions_raw.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Transformation Comparison for Skewed Features
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    pt = PowerTransformer(method="yeo-johnson", standardize=True)
    yj_vals = pt.fit_transform(clean_table[["TotalSpending", "TotalPurchases"]])

    for row_idx, col in enumerate(["TotalSpending", "TotalPurchases"]):
        raw_s = clean_table[col]
        variants = [
            ("Raw", raw_s.values),
            ("sqrt(x)", np.sqrt(raw_s.values)),
            ("log1p(x)", np.log1p(raw_s.values)),
            ("Yeo-Johnson (std)", yj_vals[:, row_idx]),
        ]
        for col_idx, (title, arr) in enumerate(variants):
            ax = axes[row_idx, col_idx]
            ax.hist(arr, bins=28, color=colors[row_idx], alpha=0.75, edgecolor="white")
            ax.set_title(f"{col}: {title}\nskew = {skew(arr):.3f}", fontsize=10, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel("Count")

    fig.suptitle("Transformation Comparison on Right-Skewed GMM 1 Features (Recency Left Untransformed)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_gmm1_transformations_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Relationships & Correlation Heatmap
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), gridspec_kw={"width_ratios": [1.4, 1]})

    ax_sc = axes[0]
    sc = ax_sc.scatter(
        clean_table["TotalPurchases"],
        clean_table["TotalSpending"],
        c=clean_table["Recency"],
        cmap="viridis",
        alpha=0.7,
        s=28,
        edgecolors="none",
    )
    zero_p = clean_table[clean_table["TotalPurchases"] == 0]
    if not zero_p.empty:
        ax_sc.scatter(
            zero_p["TotalPurchases"],
            zero_p["TotalSpending"],
            color="red",
            s=70,
            marker="X",
            label=f"TotalPurchases = 0 (n={len(zero_p)})",
            zorder=5,
        )
        ax_sc.legend(loc="upper left", frameon=True)
    cbar = fig.colorbar(sc, ax=ax_sc)
    cbar.set_label("Recency (days since last purchase)")
    ax_sc.set_title("TotalPurchases vs. TotalSpending (colored by Recency)", fontsize=12, fontweight="bold")
    ax_sc.set_xlabel("TotalPurchases (Web + Catalog + Store)")
    ax_sc.set_ylabel("TotalSpending (Sum of 6 Product Categories)")

    ax_hm = axes[1]
    corr = clean_table[GMM1_FEATURES].corr(method="pearson")
    im = ax_hm.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax_hm.set_xticks(range(len(GMM1_FEATURES)))
    ax_hm.set_yticks(range(len(GMM1_FEATURES)))
    ax_hm.set_xticklabels(GMM1_FEATURES, rotation=20, ha="right")
    ax_hm.set_yticklabels(GMM1_FEATURES)
    for i in range(len(GMM1_FEATURES)):
        for j in range(len(GMM1_FEATURES)):
            val = corr.values[i, j]
            ax_hm.text(
                j,
                i,
                f"{val:.3f}",
                ha="center",
                va="center",
                color="white" if abs(val) > 0.6 else "black",
                fontweight="bold",
            )
    fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)
    ax_hm.set_title("Pearson Correlation Matrix (GMM 1 Features)", fontsize=12, fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_gmm1_relationships_and_outliers.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Exploratory Value & Activity Quadrants (Answering Meeting Questions Without GMM)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    med_spend = clean_table["TotalSpending"].median()
    med_purch = clean_table["TotalPurchases"].median()
    med_rec = clean_table["Recency"].median()

    ax1 = axes[0]
    ax1.scatter(
        clean_table["TotalPurchases"],
        clean_table["TotalSpending"],
        alpha=0.45,
        s=22,
        color="#1f77b4",
    )
    ax1.axvline(med_purch, color="crimson", linestyle="--", label=f"Median Purchases = {med_purch:.0f}")
    ax1.axhline(med_spend, color="darkgreen", linestyle="--", label=f"Median Spending = {med_spend:.1f}")
    ax1.set_title("Value vs. Purchase Frequency Quadrants", fontsize=12, fontweight="bold")
    ax1.set_xlabel("TotalPurchases")
    ax1.set_ylabel("TotalSpending")
    ax1.legend(frameon=True, fontsize=9)

    ax2 = axes[1]
    ax2.scatter(
        clean_table["Recency"],
        clean_table["TotalSpending"],
        alpha=0.45,
        s=22,
        color="#ff7f0e",
    )
    ax2.axvline(med_rec, color="crimson", linestyle="--", label=f"Median Recency = {med_rec:.0f} days")
    ax2.axhline(med_spend, color="darkgreen", linestyle="--", label=f"Median Spending = {med_spend:.1f}")
    ax2.set_title("Activity (Recency) vs. Customer Value (TotalSpending)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Recency (0 = most recent, 99 = least recent)")
    ax2.set_ylabel("TotalSpending")
    ax2.legend(frameon=True, fontsize=9)

    fig.suptitle("Exploratory Views for GMM 1 Business Questions (Pre-Training)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "04_gmm1_value_activity_quadrants.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df_raw = load_raw_data()
    audit = audit_data_quality(df_raw)
    df_feat = engineer_features(df_raw)
    clean_table, strict_table, candidates = build_clean_tables(df_feat)
    summary = compute_feature_summary(clean_table)
    generate_plots(clean_table, df_feat)

    clean_table.to_csv(PROCESSED_DIR / "gmm1_features_clean.csv", index=False)
    strict_table.to_csv(PROCESSED_DIR / "gmm1_features_strict_team.csv", index=False)
    candidates.to_csv(PROCESSED_DIR / "gmm1_features_scaled_candidates.csv", index=False)

    report_payload = {
        "audit": audit,
        "summary": summary,
        "strict_team_rows": int(len(strict_table)),
    }
    (REPORTS_DIR / "gmm1_phase1_metrics.json").write_text(
        json.dumps(report_payload, indent=2), encoding="utf-8"
    )
    print("Pipeline completed successfully.")
    print(f"Raw rows: {audit['raw_rows']}, Clean GMM1 rows: {len(clean_table)}, Strict team rows: {len(strict_table)}")


if __name__ == "__main__":
    main()
