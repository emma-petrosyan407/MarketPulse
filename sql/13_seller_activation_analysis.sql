-- MarketPulse 2.0
-- Seller Activation & Commercial Value

WITH eligible_deals AS (
    SELECT
        mql_id,
        seller_id,
        origin,
        won_date
    FROM mart.marketing_funnel
    WHERE is_converted
      AND valid_deal_chronology
      AND won_date + INTERVAL '90 days'
          <= TIMESTAMP '2018-09-01'
),
seller_outcomes AS (
    SELECT
        d.mql_id,
        d.seller_id,
        d.origin,
        COUNT(a.order_id) AS orders_90d,
        COALESCE(SUM(a.item_value), 0) AS gmv_90d
    FROM eligible_deals AS d
    LEFT JOIN mart.seller_order_activity AS a
        ON d.seller_id = a.seller_id
        AND a.order_status = 'delivered'
        AND a.order_purchase_timestamp >= d.won_date
        AND a.order_purchase_timestamp
            < d.won_date + INTERVAL '90 days'
    GROUP BY
        d.mql_id,
        d.seller_id,
        d.origin
)
SELECT
    origin,
    COUNT(*) AS eligible_sellers,
    COUNT(*) FILTER (
        WHERE orders_90d > 0
    ) AS activated_sellers,
    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE orders_90d > 0
        ) / COUNT(*), 2
    ) AS activation_pct,
    SUM(orders_90d) AS orders_90d,
    ROUND(SUM(gmv_90d), 2) AS gmv_90d,
    ROUND(AVG(gmv_90d), 2) AS gmv_per_deal
FROM seller_outcomes
GROUP BY origin
ORDER BY gmv_per_deal DESC;
