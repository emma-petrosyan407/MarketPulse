SELECT 'order_summary' AS view_name,
       COUNT(*) AS row_count
FROM mart.order_summary
UNION ALL
SELECT 'seller_order_activity',
       COUNT(*)
FROM mart.seller_order_activity
UNION ALL
SELECT 'marketing_funnel',
       COUNT(*)
FROM mart.marketing_funnel;
SELECT
    COUNT(*) AS total_orders,
    COUNT(DISTINCT order_id) AS unique_orders,
    SUM(item_value) AS total_item_value,
    SUM(freight_value) AS total_freight,
    SUM(payment_value) AS total_payments
FROM mart.order_summary;

