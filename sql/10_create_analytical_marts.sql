-- MarketPulse 2.0
-- Analytical Data Marts

-- 1. Order-level analytical view

CREATE OR REPLACE VIEW mart.order_summary AS
WITH item_agg AS (
    SELECT
        order_id,
        COUNT(*) AS item_count,
        COUNT(DISTINCT seller_id) AS seller_count,
        SUM(price) AS item_value,
        SUM(freight_value) AS freight_value
    FROM core.order_items
    GROUP BY order_id
),
payment_agg AS (
    SELECT
        order_id,
        COUNT(*) AS payment_count,
        SUM(payment_value) AS payment_value
    FROM core.payments
    GROUP BY order_id
)
SELECT
    o.order_id,
    o.customer_id,
    c.customer_unique_id,
    c.customer_state,
    o.order_status,
    o.order_purchase_timestamp,
    o.order_delivered_customer_date,
    o.order_estimated_delivery_date,
    DATE_TRUNC(
        'month', o.order_purchase_timestamp
    )::DATE AS order_month,
    COALESCE(i.item_count, 0) AS item_count,
    COALESCE(i.seller_count, 0) AS seller_count,
    i.item_value,
    i.freight_value,
    COALESCE(p.payment_count, 0) AS payment_count,
    p.payment_value,
    i.order_id IS NOT NULL AS has_items,
    p.order_id IS NOT NULL AS has_payments
FROM core.orders AS o
JOIN core.customers AS c
    ON o.customer_id = c.customer_id
LEFT JOIN item_agg AS i
    ON o.order_id = i.order_id
LEFT JOIN payment_agg AS p
    ON o.order_id = p.order_id;


-- 2. Seller-order analytical view

CREATE OR REPLACE VIEW mart.seller_order_activity AS
SELECT
    i.seller_id,
    i.order_id,
    o.order_status,
    o.order_purchase_timestamp,
    o.order_delivered_customer_date,
    COUNT(*) AS item_count,
    SUM(i.price) AS item_value,
    SUM(i.freight_value) AS freight_value
FROM core.order_items AS i
JOIN core.orders AS o
    ON i.order_id = o.order_id
GROUP BY
    i.seller_id,
    i.order_id,
    o.order_status,
    o.order_purchase_timestamp,
    o.order_delivered_customer_date;


-- 3. Lead-level marketing funnel

CREATE OR REPLACE VIEW mart.marketing_funnel AS
SELECT
    l.mql_id,
    l.first_contact_date,
    l.landing_page_id,
    COALESCE(
        NULLIF(TRIM(l.origin), ''),
        'unknown'
    ) AS origin,
    DATE_TRUNC(
        'month', l.first_contact_date
    )::DATE AS lead_month,
    d.seller_id,
    d.won_date,
    d.business_segment,
    d.lead_type,
    d.lead_behaviour_profile,
    d.business_type,
    d.mql_id IS NOT NULL AS is_converted,
    s.seller_id IS NOT NULL
        AS has_commercial_record,
    CASE
        WHEN d.won_date IS NULL THEN NULL
        ELSE d.won_date::DATE >= l.first_contact_date
    END AS valid_deal_chronology,
    CASE
        WHEN d.won_date::DATE >= l.first_contact_date
        THEN d.won_date::DATE - l.first_contact_date
        ELSE NULL
    END AS days_to_deal
FROM core.marketing_leads AS l
LEFT JOIN core.closed_deals AS d
    ON l.mql_id = d.mql_id
LEFT JOIN core.sellers AS s
    ON d.seller_id = s.seller_id;
