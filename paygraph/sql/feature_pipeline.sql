-- Leakage-free temporal feature pipeline for IEEE-CIS style transaction data.
-- All rolling windows use strictly PRECEDING rows (no look-ahead / future leakage).

WITH base AS (
    SELECT
        t.transaction_id,
        t.transaction_ts,
        t.consumer_id,
        t.merchant_id,
        t.card_id,
        t.device_id,
        t.ip_hash,
        t.amount_usd,
        t.segment_bucket,
        t.is_fraud,
        t.label_mature_at
    FROM transactions t
)
SELECT
    b.transaction_id,
    b.transaction_ts,
    b.amount_usd,
    b.segment_bucket,
    -- Consumer velocity over prior 1h / 24h windows
    COUNT(*) OVER (
        PARTITION BY b.consumer_id
        ORDER BY b.transaction_ts
        RANGE BETWEEN INTERVAL '1 hour' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
    ) AS consumer_txns_1h,
    COALESCE(SUM(b.amount_usd) OVER (
        PARTITION BY b.consumer_id
        ORDER BY b.transaction_ts
        RANGE BETWEEN INTERVAL '24 hours' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
    ), 0) AS consumer_spend_24h,
    -- Device sharing & merchant velocity over prior 24h
    COUNT(DISTINCT b.card_id) OVER (
        PARTITION BY b.device_id
        ORDER BY b.transaction_ts
        RANGE BETWEEN INTERVAL '24 hours' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
    ) AS device_distinct_cards_24h,
    COUNT(*) OVER (
        PARTITION BY b.merchant_id
        ORDER BY b.transaction_ts
        RANGE BETWEEN INTERVAL '24 hours' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
    ) AS merchant_txns_24h,
    -- Temporal split label (prevents random K-fold leakage)
    CASE
        WHEN b.transaction_ts < TIMESTAMP '2026-05-01' THEN 'train'
        WHEN b.transaction_ts < TIMESTAMP '2026-06-01' THEN 'val'
        ELSE 'test'
    END AS split
FROM base b
WHERE b.label_mature_at IS NULL OR b.label_mature_at <= CURRENT_TIMESTAMP;
