-- Phase 2: Multi-Depth Credit Feature Store Stored Procedure (Azure SQL / SSMS)
CREATE OR ALTER PROCEDURE mart.usp_BuildCreditFeatureStore
AS
BEGIN
    SET NOCOUNT ON;

    -- 1. DEPTH-1 AGGREGATION: Prior Loan Applications (637k rows -> 1 row/case)
    DROP TABLE IF EXISTS feat.applprev_agg;

    SELECT
        TRY_CAST(case_id AS BIGINT)                                                     AS case_id,
        COUNT(*)                                                                        AS prev_app_count,
        SUM(CASE WHEN status_219L = 'A' THEN 1 ELSE 0 END)                              AS prev_approved_cnt,
        SUM(CASE WHEN status_219L = 'D' THEN 1 ELSE 0 END)                              AS prev_refused_cnt,
        CAST(SUM(CASE WHEN status_219L = 'A' THEN 1 ELSE 0 END) AS FLOAT)
            / NULLIF(COUNT(*), 0)                                                       AS prev_approval_rate,
        AVG(TRY_CAST(credamount_590A AS FLOAT))                                         AS prev_avg_credit_amount,
        MAX(TRY_CAST(annuity_853A AS FLOAT))                                            AS prev_max_annuity,
        MAX(TRY_CAST(actualdpd_943P AS FLOAT))                                          AS prev_max_dpd,
        SUM(TRY_CAST(outstandingdebt_522A AS FLOAT))                                    AS prev_total_outstanding_debt
    INTO feat.applprev_agg
    FROM stg.applprev_1
    WHERE TRY_CAST(case_id AS BIGINT) IS NOT NULL
    GROUP BY TRY_CAST(case_id AS BIGINT);

    CREATE CLUSTERED INDEX CX_feat_applprev_case_id ON feat.applprev_agg(case_id);

    -- 2. DEPTH-1 AGGREGATION: External Credit Bureau History (671k rows -> 1 row/case)
    DROP TABLE IF EXISTS feat.bureau_agg;

    SELECT
        TRY_CAST(case_id AS BIGINT)                                                     AS case_id,
        COUNT(*)                                                                        AS bureau_record_count,
        SUM(TRY_CAST(debtoutstand_525A AS FLOAT))                                       AS bureau_total_outstanding_debt,
        SUM(TRY_CAST(debtoverdue_47A AS FLOAT))                                         AS bureau_total_overdue_debt,
        MAX(TRY_CAST(dpdmax_139P AS FLOAT))                                             AS bureau_max_dpd,
        MAX(TRY_CAST(overdueamountmax_155A AS FLOAT))                                   AS bureau_max_overdue_amount,
        SUM(TRY_CAST(numberofoverdueinstls_725L AS FLOAT))                              AS bureau_total_overdue_instls,
        SUM(TRY_CAST(debtoverdue_47A AS FLOAT))
            / NULLIF(SUM(TRY_CAST(debtoutstand_525A AS FLOAT)), 0)                      AS bureau_overdue_to_debt_ratio
    INTO feat.bureau_agg
    FROM stg.bureau_a_1
    WHERE TRY_CAST(case_id AS BIGINT) IS NOT NULL
    GROUP BY TRY_CAST(case_id AS BIGINT);

    CREATE CLUSTERED INDEX CX_feat_bureau_case_id ON feat.bureau_agg(case_id);

    -- 3. FINAL ML-READY MART: Join Depth 0 + Depth 1 + Leak-Free Cohort Window
    DROP TABLE IF EXISTS mart.credit_features;

    WITH base_joined AS (
        SELECT
            TRY_CAST(b.case_id AS BIGINT)                                               AS case_id,
            TRY_CAST(b.date_decision AS DATE)                                           AS date_decision,
            TRY_CAST(b.WEEK_NUM AS INT)                                                 AS week_num,
            TRY_CAST(b.target AS TINYINT)                                               AS target,

            CASE WHEN s0.case_id IS NOT NULL THEN 1 ELSE 0 END                          AS has_static_0,
            CASE WHEN cb.case_id IS NOT NULL THEN 1 ELSE 0 END                          AS has_static_cb,
            CASE WHEN ap.case_id IS NOT NULL THEN 1 ELSE 0 END                          AS has_prev_apps,
            CASE WHEN bu.case_id IS NOT NULL THEN 1 ELSE 0 END                          AS has_bureau_hist,

            TRY_CAST(s0.credamount_770A AS FLOAT)                                       AS loan_credit_amount,
            TRY_CAST(s0.annuity_780A AS FLOAT)                                          AS monthly_annuity,
            TRY_CAST(s0.price_1097A AS FLOAT)                                           AS goods_price,
            TRY_CAST(s0.downpmt_116A AS FLOAT)                                          AS down_payment,
            TRY_CAST(s0.currdebt_22A AS FLOAT)                                          AS current_debt,
            TRY_CAST(s0.totaldebt_9A AS FLOAT)                                          AS total_debt,
            TRY_CAST(s0.disbursedcredamount_1113A AS FLOAT)                             AS disbursed_credit_amount,
            TRY_CAST(s0.pmtnum_254L AS FLOAT)                                           AS num_installments,
            TRY_CAST(s0.maxdpdlast3m_392P AS FLOAT)                                     AS max_dpd_last_3m,
            TRY_CAST(s0.maxdpdlast12m_727P AS FLOAT)                                    AS max_dpd_last_12m,
            TRY_CAST(s0.maxdpdlast24m_143P AS FLOAT)                                    AS max_dpd_last_24m,
            TRY_CAST(s0.numinstlswithdpd10_728L AS FLOAT)                               AS cnt_instls_dpd_10plus,
            TRY_CAST(s0.numinstlswithoutdpd_562L AS FLOAT)                              AS cnt_instls_no_dpd,
            TRY_CAST(s0.lastapprcredamount_781A AS FLOAT)                               AS last_approved_amount,
            TRY_CAST(s0.lastrejectcredamount_222A AS FLOAT)                             AS last_rejected_amount,
            TRY_CAST(s0.applicationscnt_867L AS FLOAT)                                  AS prior_applications_cnt,

            TRY_CAST(s0.annuity_780A AS FLOAT)
                / NULLIF(TRY_CAST(s0.credamount_770A AS FLOAT), 0)                      AS annuity_to_credit_ratio,
            TRY_CAST(s0.downpmt_116A AS FLOAT)
                / NULLIF(TRY_CAST(s0.price_1097A AS FLOAT), 0)                          AS downpmt_to_price_ratio,
            TRY_CAST(s0.totaldebt_9A AS FLOAT)
                / NULLIF(TRY_CAST(s0.credamount_770A AS FLOAT), 0)                      AS debt_to_credit_ratio,
            TRY_CAST(s0.numinstlswithdpd10_728L AS FLOAT)
                / NULLIF(
                    ISNULL(TRY_CAST(s0.numinstlswithdpd10_728L AS FLOAT), 0)
                  + ISNULL(TRY_CAST(s0.numinstlswithoutdpd_562L AS FLOAT), 0), 0
                  )                                                                     AS dpd10_installment_share,

            TRY_CAST(cb.pmtaverage_3A AS FLOAT)                                         AS cb_avg_payment,
            TRY_CAST(cb.pmtcount_693L AS FLOAT)                                         AS cb_payment_count,
            TRY_CAST(cb.pmtssum_45A AS FLOAT)                                           AS cb_payments_sum,

            ISNULL(ap.prev_app_count, 0)                                                AS prev_app_count,
            ISNULL(ap.prev_approved_cnt, 0)                                             AS prev_approved_cnt,
            ISNULL(ap.prev_refused_cnt, 0)                                              AS prev_refused_cnt,
            ap.prev_approval_rate,
            ap.prev_avg_credit_amount,
            ap.prev_max_annuity,
            ap.prev_max_dpd,
            ap.prev_total_outstanding_debt,

            ISNULL(bu.bureau_record_count, 0)                                           AS bureau_record_count,
            bu.bureau_total_outstanding_debt,
            bu.bureau_total_overdue_debt,
            bu.bureau_max_dpd,
            bu.bureau_max_overdue_amount,
            bu.bureau_total_overdue_instls,
            bu.bureau_overdue_to_debt_ratio
        FROM stg.base b
        LEFT JOIN stg.static_0    s0 ON TRY_CAST(b.case_id AS BIGINT) = TRY_CAST(s0.case_id AS BIGINT)
        LEFT JOIN stg.static_cb_0 cb ON TRY_CAST(b.case_id AS BIGINT) = TRY_CAST(cb.case_id AS BIGINT)
        LEFT JOIN feat.applprev_agg ap ON TRY_CAST(b.case_id AS BIGINT) = ap.case_id
        LEFT JOIN feat.bureau_agg   bu ON TRY_CAST(b.case_id AS BIGINT) = bu.case_id
    )
    SELECT
        *,
        loan_credit_amount
            / NULLIF(AVG(loan_credit_amount) OVER (PARTITION BY week_num), 0)           AS loan_size_vs_week_avg
    INTO mart.credit_features
    FROM base_joined;

    CREATE UNIQUE CLUSTERED INDEX UX_mart_credit_case_id ON mart.credit_features(case_id);
    CREATE NONCLUSTERED INDEX IX_mart_credit_week_target ON mart.credit_features(week_num, target);
END;
GO

EXEC mart.usp_BuildCreditFeatureStore;
GO
