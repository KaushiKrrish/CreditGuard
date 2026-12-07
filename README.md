[README.md](https://github.com/user-attachments/files/35983159/README.md)
# Drift-Resilient Credit Risk & Expected-Loss Underwriting Engine (Azure + SSMS + ML)

An end-to-end financial machine learning system that reframes consumer loan default classification into a **temporally stable Probability of Default (PD) and Expected-Loss underwriting engine** built across **Azure Data Factory**, **Azure SQL Database (SSMS)**, **Python**, **LightGBM**, **Isotonic Calibration**, **TreeSHAP**, and **Azure Machine Learning**.

### Headline Out-of-Time Impact (Unseen Weeks 41–49 · n = 36,853 Loans)
- **+28.6% Gini Stability Lift:** `0.4718` vs. `0.3670` regulated Logistic Regression baseline (`OOT ROC-AUC = 0.7452`, `KS = 0.3676`, `PR-AUC = 0.1197`)
- **−36 bps Default Reduction at 70% Approval:** Approved-loan default rate cut from `2.28%` → `1.92%` (**15.8% relative drop in defaults** at identical approval volume)
- **Simulated Lending Margin Impact:** **~$126,177 Expected Credit Loss saved per 10,000 approved loans** *(simulated under illustrative unsecured lending assumptions: $5,000 EAD, 70% LGD)*
- **Production Data-Quality Catch:** Phase 3 PSI drift audit exposed a chronological source-file shard cliff (`PSI = 12.4`) at Week 50 before modeling, preventing silent out-of-time failure

---

## 1. Business Problem & Expected-Loss Policy

Standard portfolio projects stop at predicting binary loan default and reporting ROC-AUC. In production consumer lending, that fails for two reasons:
1. **Model Decay:** Credit scorecards stay live for 12+ months; models that overfit shifting features collapse as macroeconomic conditions change.
2. **Decision Economics & Explainability:** Underwriters cannot act on raw tree scores—they require calibrated **Probability of Default (PD)** to compute Expected Credit Loss (`EL = PD × LGD × EAD`) and borrower-level **adverse-action reason codes** for regulatory transparency.

This project couples a **PSI-screened, regularized LightGBM PD model** with a **three-tier credit underwriting policy**:
- **Auto-Approve:** Calibrated `PD < 3.5%`
- **Manual Review / Risk-Based Pricing:** `3.5% ≤ PD ≤ 8.5%`
- **Auto-Decline:** `PD > 8.5%` *(returned with Top-3 TreeSHAP adverse-action drivers)*

---

## 2. Cloud & Data Engineering Architecture

```text
Kaggle Home Credit 2024 (Multi-Depth Parquet)
  └─> Stratified-by-Week Cohort Staging (250,002 loans · 1.97M rows across 5 tables)
        └─> Azure Blob Storage (raw-credit-data)
              └─> Azure Data Factory (Parameterized ForEach Copy Pipeline)
                    └─> Azure SQL Database Free Tier + SSMS (stg → feat → mart)
                          └─> T-SQL Stored Procedure: mart.usp_BuildCreditFeatureStore
                                └─> Python Banking Stats (IV, PSI, Bootstrap CIs)
                                      └─> Calibrated LightGBM + TreeSHAP
                                            └─> Azure ML Model Registry (credit-risk-pd-stability:1)
```

- **Azure Data Factory:** Parameterized `ForEach` pipeline (`pl_ingest_credit_staging`) ingesting 5 multi-depth tables (`stg.base`, `stg.static_0`, `stg.static_cb_0`, `stg.applprev_1`, `stg.bureau_a_1`) in parallel.
- **SSMS & T-SQL (`sql/02_build_credit_feature_store.sql`):** Aggregates Depth-1 prior applications (`637,816` rows) and bureau history (`671,856` rows) onto `case_id` with zero row fan-out (`250,002` distinct loans), engineers plain-English banking ratios (`dpd10_installment_share`, `annuity_to_credit_ratio`), adds a leak-free cohort window benchmark (`loan_size_vs_week_avg`), and indexes `mart.credit_features` on `(case_id)` and `(week_num, target)`.

---

## 3. Banking Statistics & Real-World Drift Catch

Before training any model, we audited every feature on **Information Value (IV)** and **Population Stability Index (PSI)** across sequential `WEEK_NUM` cohorts:

1. **Shard-Boundary Discovery:** Initial PSI spiked to `12.42` on `has_static_0` and `9.11` on `has_prev_apps`. Grouping coverage by 10-week buckets revealed chronological Parquet sharding: `_0` shards had **100% coverage in Weeks 0–49 (164,372 loans)** and dropped to `0%` at Week 50. Scoping cleanly to Weeks `0–49` eliminated artificial missingness.
2. **Feature Screening (`W0–34` vs. `W35–49`):** Pruned **4 genuinely drifting features** (`PSI > 0.20`, including `cb_payments_sum` at `PSI = 1.10` and `downpmt_to_price_ratio` at `PSI = 0.28`), retaining **16 stable, predictive banking features** (`PSI < 0.16`).
3. **Hypothesis Testing (5,000-Draw Bootstrap):** Borrowers with 1+ prior refused applications defaulted at **4.15% vs. 2.73%**—a statistically significant **+1.42 percentage point lift** (+52% relative risk; 95% CI `[+1.26 pp, +1.58 pp]`, Chi-Square $p = 8.74 	imes 10^{-68}$).

![Shard Coverage Cliff Caught by PSI](charts/p3_01_shard_cliff.png)
![Top 12 Features Ranked by IV and PSI](charts/p3_02_top_features_iv_psi.png)

---

## 4. Out-of-Time Modeling & Calibration Results

Using a strict chronological split (**Train:** `W0–31`, `93,709` loans, `2.75%` default · **Validation/Calibration:** `W32–40`, `33,810` loans, `3.32%` default · **Untouched OOT Test:** `W41–49`, `36,853` loans, `3.82%` default), we evaluated models on Home Credit's official **Gini Stability Metric**:

$$\text{Gini Stability} = \text{mean}(\text{Gini}_w) + 88.0 \cdot \min(0, \text{slope}) - 0.5 \cdot \text{std}(\text{residuals})$$

| Model | Features | OOT ROC-AUC | OOT PR-AUC | Banking KS | Mean Weekly Gini | Drift Slope | Official Gini Stability |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A: Logistic Regression Baseline** | 16 Stable | 0.6941 | 0.0911 | 0.2981 | 0.3872 | +0.00200 | **0.3670** |
| **B: Naive LightGBM (With Drift)** | 20 (incl. 4 PSI > 0.20) | 0.7417 | 0.1154 | 0.3530 | 0.4778 | +0.00724 | **0.4656** |
| **C: Stability LightGBM (Champion)** | **16 Stable + L1/L2** | **0.7452** | **0.1197** | **0.3676** | **0.4836** | **+0.00826** | **0.4718** |

- **Probability Calibration (`W41–49`):** Isotonic Regression fit strictly on `W32–40` closed **70%** of the macro-drift calibration gap (`2.96%` raw mean PD → **`3.56%`** calibrated vs. `3.82%` actual default rate) and improved Brier Score (`0.03543 → 0.03538`).

![Weekly Gini Stability Over Time](charts/p4_02_weekly_gini_stability.png)
![Risk-Adjusted Credit Approval Frontier](charts/p5_02_approval_frontier.png)

---

## 5. Explainable Underwriting API (`azure_ml/score.py`)

The registered model (`credit-risk-pd-stability:1` in Azure ML) exposes a JSON scoring contract combining calibrated PD, Expected Credit Loss, underwriting tier, and TreeSHAP adverse-action reason codes:

```json
{
  "calibrated_pd": 0.1420,
  "expected_loss_usd": 497.00,
  "decision_tier": "AUTO_DECLINE",
  "top_3_adverse_action_reasons": [
    {"feature": "dpd10_installment_share", "risk_impact_shap": 0.412},
    {"feature": "prev_refused_cnt", "risk_impact_shap": 0.289},
    {"feature": "down_payment", "risk_impact_shap": 0.194}
  ]
}
```

![Top 10 Global Credit Default Drivers via SHAP](charts/p5_03_shap_global_drivers.png)

---

## 6. Production Rollout & Known Limitations

- **Champion/Challenger Deployment (`docs/experiment_design.md`):** 4-week shadow mode (zero customer impact) followed by a 10% Challenger traffic split tracking 90-day Early Payment Default (EPD), approval-rate parity, and weekly score PSI (`< 0.10` guardrail).
- **Monthly Recalibration:** Because default rates rose monotonically from `2.75%` (`W0–31`) to `3.82%` (`W41–49`), production deployment requires rolling monthly Isotonic recalibration to keep Expected Loss aligned with macroeconomic cycles.
- **Reject Inference / Selection Bias:** Historical default labels exist only for previously approved applicants. Production scaling should incorporate small controlled exploration slices or reject-inference weighting to prevent selection bias on borderline thin-file segments.

---

## Repository Structure

```text
├── README.md
├── .gitignore
├── requirements.txt
├── sql/
│   ├── 01_init_schemas.sql
│   └── 02_build_credit_feature_store.sql
├── azure_ml/
│   └── score.py
├── docs/
│   └── experiment_design.md
├── notebooks/      # Cleaned Colab notebooks (no credentials/secrets)
└── charts/         # Phase 3, 4 & 5 PNG charts
```

*Data Source: [Home Credit – Credit Risk Model Stability (Kaggle, 2024)](https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability/overview/description).*
