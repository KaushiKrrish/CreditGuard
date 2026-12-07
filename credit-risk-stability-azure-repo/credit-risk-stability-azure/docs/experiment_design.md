# Online Champion / Challenger Launch & Model Risk Governance Spec

## 1. Rollout Strategy
In consumer lending, default labels mature over months rather than seconds. Replacing an underwriting scorecard instantaneously introduces severe tail risk. We therefore specify a two-stage launch:

1. **Stage 1 — Shadow Mode (Weeks 1–4, 0% Live Decisioning):**
   - Route 100% of production applications to the Azure ML endpoint asynchronously.
   - Verify p95 API latency (`< 150 ms`), zero schema/null spikes, and score distribution alignment (`Score PSI < 0.10` vs. `W41–49` benchmark).
2. **Stage 2 — Champion / Challenger Experiment (10% Challenger Split):**
   - **Randomization Unit:** Applicant (`customer_id`) stratified by geography and loan-size bucket to prevent cross-application contamination.
   - **Control (90%):** Existing Logistic Regression underwriting scorecard.
   - **Treatment (10%):** Calibrated Stability LightGBM + 3-tier Expected-Loss policy held at equal target approval rate (`70%`).

## 2. Primary, Early-Read & Guardrail Metrics
- **Primary North-Star Metric:** 90-day Early Payment Default (EPD) rate and 180-day cumulative charge-off rate on approved loans (targeting `>= 30 bps` reduction).
- **Early-Read Leading Indicators (Weeks 2–6):** First Payment Default (FPD) rate and 30-day delinquency rate (`DPD30+`).
- **Hard Guardrails (Auto-Rollback Triggers):**
  - Approval rate deviates by `> ±1.5 pp` from target `70%`
  - Weekly score `PSI > 0.20` or any top-5 SHAP feature `PSI > 0.20`
  - Adverse-action disparate-impact ratio falls below regulatory threshold across protected proxies

## 3. Ongoing Recalibration & Reject Inference
- **Rolling Monthly Recalibration:** Re-fit the lightweight Isotonic Regression layer monthly on the most recent matured cohort to absorb macroeconomic default shifts (motivated by the observed `2.75% → 3.82%` credit-cycle rise across `W0–49`).
- **Reject Inference:** Allocate a small controlled risk-bounded exploration slice (`1–2%` of borderline `MANUAL_REVIEW` applicants) so future retraining datasets observe true outcomes beyond historically approved borrowers.
