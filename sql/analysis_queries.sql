-- 1. Flagged transactions per minute, with value at risk
SELECT date_trunc('minute', created_at) AS minute, count(*) AS alerts, sum(amount) AS flagged_amount
FROM fraud_alerts GROUP BY 1 ORDER BY 1 DESC LIMIT 30;

-- 2. Live precision and recall (possible only because the replay carries ground truth)
SELECT count(*) FILTER (WHERE is_flagged AND ground_truth = 1) AS true_positives,
       count(*) FILTER (WHERE is_flagged AND ground_truth = 0) AS false_positives,
       count(*) FILTER (WHERE NOT is_flagged AND ground_truth = 1) AS false_negatives,
       round(count(*) FILTER (WHERE is_flagged AND ground_truth = 1)::numeric
             / nullif(count(*) FILTER (WHERE is_flagged), 0), 4) AS precision,
       round(count(*) FILTER (WHERE is_flagged AND ground_truth = 1)::numeric
             / nullif(count(*) FILTER (WHERE ground_truth = 1), 0), 4) AS recall
FROM transactions;

-- 3. Realised cost under the cost matrix
SELECT 500 * count(*) FILTER (WHERE NOT is_flagged AND ground_truth = 1)
     +  10 * count(*) FILTER (WHERE is_flagged AND ground_truth = 0) AS total_cost_usd
FROM transactions;

-- 4. Which features drive alerts most often (from the SHAP explanations)
SELECT r ->> 'feature' AS feature, count(*) AS times_in_top5,
       round(avg((r ->> 'shap')::numeric), 3) AS avg_shap
FROM fraud_alerts CROSS JOIN LATERAL jsonb_array_elements(top_reasons) AS r
GROUP BY 1 ORDER BY 2 DESC LIMIT 10;

-- 5. Cards with repeated alerts
SELECT card_id, count(*) AS alerts, sum(amount) AS total_amount
FROM fraud_alerts GROUP BY 1 HAVING count(*) > 1 ORDER BY 2 DESC, 3 DESC LIMIT 20;

-- 6. Ledger trial balance (total debits must equal total credits)
SELECT account,
       coalesce(sum(amount) FILTER (WHERE direction = 'DEBIT'), 0)  AS debits,
       coalesce(sum(amount) FILTER (WHERE direction = 'CREDIT'), 0) AS credits
FROM ledger_entries GROUP BY ROLLUP (account) ORDER BY account NULLS LAST;

-- 7. Money held in suspense, awaiting manual review
SELECT count(*) AS held_items, coalesce(sum(amount), 0) AS held_amount
FROM ledger_entries WHERE account = 'fraud_suspense' AND direction = 'CREDIT';

-- 8. Alerts stored but not yet published to Kafka (should be empty)
SELECT transaction_id, created_at FROM fraud_alerts WHERE published_at IS NULL;

-- 9. Drift history
SELECT checked_at, round(confidence_drop_pct::numeric, 3) AS drop_pct,
       round(score_psi::numeric, 4) AS psi, flag_rate, is_alert, reason
FROM drift_log ORDER BY checked_at DESC LIMIT 20;
