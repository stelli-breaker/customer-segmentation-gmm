# Customer Segmentation – GMM 1 (Customer Value & Activity)

**Owner:** Stelli (`Student 1`)  
**Phase:** Phase 1 – Data Understanding, Quality Audit, Feature Engineering & EDA (**No GMM training**)

## Directory Structure

```text
customer-segmentation-gmm1/
├── data/
│   ├── raw/
│   │   └── marketing_campaign.csv              # Original tab-separated dataset (2,240 rows, 29 cols)
│   └── processed/
│       ├── gmm1_features_clean.csv             # Primary clean GMM1 table (N=2,058: ID, TotalSpending, TotalPurchases, Recency)
│       ├── gmm1_features_strict_team.csv       # Strict team-aligned table (N=2,024)
│       └── gmm1_features_scaled_candidates.csv # Candidate transformed/scaled features for Phase 2
├── notebooks/
│   └── GMM1_Phase1_Stelli.ipynb                # Reproducible Phase 1 notebook
├── reports/
│   ├── figures/                                # Exploratory visualizations (4 PNG plots)
│   ├── gmm1_phase1_metrics.json                # Exact audit & summary statistics
│   └── GMM1_Meeting_Report.md                  # Section 6 meeting brief
└── src/
    └── gmm1_pipeline.py                        # End-to-end Phase 1 preparation script
```

## How to Run

```bash
python src/gmm1_pipeline.py
```
