-- MarketPulse
-- Customer Intelligence & Retention Analytics
-- Retrospective Customer Analytical Layer

-- ============================================
-- 1. Order eligibility and data quality
-- ============================================

CREATE OR REPLACE VIEW mart.customer_order_eligibility AS

SELECT
    o.order_id,
    o.customer_id,
    c.customer_unique_id,
    o.order_status,
    o.order_purchase_timestamp AS purchase_at,

    s.item_value::NUMERIC AS gmv_brl,
    s.freight_value::NUMERIC AS freight_brl,
    s.payment_value::NUMERIC AS payment_brl,

    CASE
        WHEN c.customer_unique_id IS NULL
            OR BTRIM(c.customer_unique_id) = ''
            THEN 'missing_customer'

        WHEN o.order_purchase_timestamp IS NULL
            THEN 'missing_purchase_date'

        WHEN o.order_purchase_timestamp >=
            TIMESTAMP '2018-09-01'
            THEN 'outside_observation_window'

        WHEN o.order_status IS DISTINCT FROM 'delivered'
            THEN 'not_delivered'

        WHEN s.order_id IS NULL
            THEN 'missing_order_summary'

        WHEN s.item_value IS NULL
            THEN 'missing_gmv'

        WHEN s.item_value <= 0
            THEN 'nonpositive_gmv'

        ELSE 'eligible'
    END AS eligibility_status

FROM core.orders AS o

LEFT JOIN core.customers AS c
    ON o.customer_id = c.customer_id

LEFT JOIN mart.order_summary AS s
    ON o.order_id = s.order_id;


-- ============================================
-- 2. Customer purchase history
-- ============================================

CREATE OR REPLACE VIEW mart.customer_purchase_history AS

WITH eligible_orders AS (

    SELECT
        order_id,
        customer_unique_id,
        purchase_at,
        gmv_brl,
        freight_brl,
        payment_brl

    FROM mart.customer_order_eligibility

    WHERE eligibility_status = 'eligible'

),

sequenced_orders AS (

    SELECT
        *,

        ROW_NUMBER() OVER (
            PARTITION BY customer_unique_id
            ORDER BY purchase_at, order_id
        ) AS purchase_number,

        MIN(purchase_at) OVER (
            PARTITION BY customer_unique_id
        ) AS first_purchase_at,

        LAG(purchase_at) OVER (
            PARTITION BY customer_unique_id
            ORDER BY purchase_at, order_id
        ) AS previous_purchase_at

    FROM eligible_orders

)

SELECT
    *,

    purchase_at::DATE AS purchase_date,

    DATE_TRUNC(
        'month', first_purchase_at
    )::DATE AS cohort_month,

    DATE_TRUNC(
        'month', purchase_at
    )::DATE AS purchase_month,

    purchase_at::DATE
        - previous_purchase_at::DATE
        AS days_since_previous_purchase,

    purchase_at::DATE
        - first_purchase_at::DATE
        AS days_since_first_purchase,

    purchase_number > 1 AS is_repeat_order,

    purchase_at::DATE > first_purchase_at::DATE
        AS is_after_first_purchase_day

FROM sequenced_orders;


-- ============================================
-- 3. Customer-level profile
-- ============================================

CREATE OR REPLACE VIEW mart.customer_profile AS

WITH customer_metrics AS (

    SELECT
        customer_unique_id,

        MIN(purchase_at) AS first_purchase_at,

        MAX(purchase_at) AS last_purchase_at,

        COUNT(*) AS order_count,

        COUNT(DISTINCT purchase_date)
            AS purchase_days,

        COUNT(*) - 1 AS repeat_order_count,

        COUNT(*) FILTER (
            WHERE is_after_first_purchase_day
        ) AS later_day_order_count,

        SUM(gmv_brl) AS lifetime_observed_gmv_brl,

        AVG(gmv_brl) AS average_order_value_brl,

        SUM(freight_brl) AS observed_freight_brl,

        SUM(payment_brl) AS observed_payments_brl,

        COUNT(payment_brl) AS orders_with_payment_value,

        MAX(gmv_brl) AS largest_order_brl,

        AVG(days_since_previous_purchase)
            AS average_interpurchase_days,

        MIN(purchase_at) FILTER (
            WHERE is_after_first_purchase_day
        ) AS first_later_day_purchase_at

    FROM mart.customer_purchase_history

    GROUP BY customer_unique_id

)

SELECT
    *,

    DATE '2018-08-31' AS snapshot_date,

    DATE_TRUNC(
        'month', first_purchase_at
    )::DATE AS cohort_month,

    DATE '2018-08-31'
        - last_purchase_at::DATE
        AS recency_days,

    last_purchase_at::DATE
        - first_purchase_at::DATE
        AS observed_customer_span_days,

    DATE '2018-08-31'
        - first_purchase_at::DATE
        AS observation_age_days,

    order_count > 1 AS is_repeat_customer,

    purchase_days > 1 AS is_later_day_repeat_customer,

    first_later_day_purchase_at::DATE
        - first_purchase_at::DATE
        AS days_to_later_day_repeat,

    CASE
        WHEN order_count = 1
            THEN 'single_order'

        WHEN purchase_days = 1
            THEN 'same_day_multiple_orders'

        ELSE 'multiple_purchase_days'
    END AS purchase_behaviour

FROM customer_metrics;


-- ============================================
-- 4. Automated reconciliation
-- ============================================

DO $$
DECLARE
    source_orders BIGINT;
    eligibility_rows BIGINT;
    eligible_orders BIGINT;
    history_orders BIGINT;
    profile_orders BIGINT;

    history_gmv NUMERIC;
    profile_gmv NUMERIC;

BEGIN

    SELECT COUNT(*)
    INTO source_orders
    FROM core.orders;

    SELECT COUNT(*)
    INTO eligibility_rows
    FROM mart.customer_order_eligibility;

    IF source_orders <> eligibility_rows THEN
        RAISE EXCEPTION
            'Order eligibility reconciliation failed';
    END IF;

    IF EXISTS (
        SELECT order_id
        FROM mart.customer_order_eligibility
        GROUP BY order_id
        HAVING COUNT(*) > 1
    ) THEN
        RAISE EXCEPTION 'Duplicate orders in eligibility';
    END IF;

    SELECT COUNT(*)
    INTO eligible_orders
    FROM mart.customer_order_eligibility
    WHERE eligibility_status = 'eligible';

    SELECT COUNT(*), SUM(gmv_brl)
    INTO history_orders, history_gmv
    FROM mart.customer_purchase_history;

    SELECT
        SUM(order_count),
        SUM(lifetime_observed_gmv_brl)
    INTO profile_orders, profile_gmv
    FROM mart.customer_profile;

    IF history_orders = 0 THEN
        RAISE EXCEPTION 'Empty purchase history';
    END IF;

    IF eligible_orders <> history_orders
        OR history_orders IS DISTINCT FROM profile_orders
    THEN
        RAISE EXCEPTION
            'Customer order reconciliation failed';
    END IF;

    IF ABS(history_gmv - profile_gmv) > 0.01 THEN
        RAISE EXCEPTION 'Customer GMV mismatch';
    END IF;

    IF EXISTS (

        SELECT customer_unique_id

        FROM mart.customer_profile

        GROUP BY customer_unique_id

        HAVING COUNT(*) > 1

    ) THEN
        RAISE EXCEPTION 'Duplicate customer profiles';
    END IF;

    IF EXISTS (

        SELECT 1

        FROM mart.customer_profile

        WHERE recency_days < 0

           OR observation_age_days < recency_days

           OR purchase_days > order_count

           OR purchase_days < 1

           OR repeat_order_count <> order_count - 1

           OR lifetime_observed_gmv_brl <= 0

           OR is_later_day_repeat_customer
                IS DISTINCT FROM
                (first_later_day_purchase_at IS NOT NULL)

    ) THEN
        RAISE EXCEPTION 'Invalid customer metrics';
    END IF;

    RAISE NOTICE 'PASS: Source order reconciliation';
    RAISE NOTICE 'PASS: Unique order identifiers';
    RAISE NOTICE 'PASS: Customer order reconciliation';
    RAISE NOTICE 'PASS: Customer GMV reconciliation';
    RAISE NOTICE 'PASS: Unique customer profiles';
    RAISE NOTICE 'PASS: Customer metric validation';

END $$;


-- ============================================
-- 5. Customer data quality summary
-- ============================================

SELECT
    eligibility_status,
    COUNT(*) AS orders
FROM mart.customer_order_eligibility
GROUP BY eligibility_status
ORDER BY orders DESC;


-- ============================================
-- 6. Customer Intelligence overview
-- ============================================

SELECT
    COUNT(*) AS unique_customers,

    SUM(order_count) AS total_orders,

    COUNT(*) FILTER (
        WHERE is_repeat_customer
    ) AS repeat_customers,

    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE is_repeat_customer
        ) / NULLIF(COUNT(*), 0),
        2
    ) AS repeat_customer_pct,

    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE is_later_day_repeat_customer
        ) / NULLIF(COUNT(*), 0),
        2
    ) AS later_day_repeat_pct,

    ROUND(
        SUM(lifetime_observed_gmv_brl),
        2
    ) AS total_gmv_brl,

    ROUND(
        SUM(lifetime_observed_gmv_brl)
        / NULLIF(SUM(order_count), 0),
        2
    ) AS overall_aov_brl

FROM mart.customer_profile;


-- ============================================
-- 7. Purchase behaviour distribution
-- ============================================

SELECT
    purchase_behaviour,

    COUNT(*) AS customers,

    SUM(order_count) AS orders,

    ROUND(
        SUM(lifetime_observed_gmv_brl),
        2
    ) AS gmv_brl

FROM mart.customer_profile

GROUP BY purchase_behaviour

ORDER BY customers DESC;

