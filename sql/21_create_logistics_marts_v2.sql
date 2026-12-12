-- MarketPulse | Day 9 | Logistics data contract v2 (snapshot-based validation)
-- Run with psql -X -v ON_ERROR_STOP=1 --single-transaction -f ...
-- Read-only against core; no changes to existing mart.order_summary.
-- Retrospective observation ends before 2018-09-01 (exclusive).
-- Calendar-day SLA: delivery on the promised calendar date is on time.
-- Freight value is recorded freight charged, not carrier cost or profit.

SET TRANSACTION ISOLATION LEVEL REPEATABLE READ;
SET LOCAL statement_timeout = '60s';
SET LOCAL lock_timeout = '10s';
\timing on

CREATE OR REPLACE VIEW mart.logistics_order_profile AS
WITH items AS (
    SELECT order_id, count(*) AS item_rows,
           count(DISTINCT seller_id) AS seller_count,
           count(*) FILTER (WHERE seller_id IS NULL) AS missing_seller_rows
    FROM core.order_items GROUP BY order_id
), reviews AS (
    SELECT order_id, count(*) AS review_rows,
           count(*) FILTER (WHERE review_score BETWEEN 1 AND 5) AS valid_review_rows,
           avg(review_score::numeric) FILTER (WHERE review_score BETWEEN 1 AND 5) AS mean_review_score
    FROM core.reviews GROUP BY order_id
), base AS (
    SELECT o.order_id, o.customer_id, o.order_status,
           o.order_purchase_timestamp AS purchase_at,
           o.order_approved_at AS approved_at,
           o.order_delivered_carrier_date AS carrier_at,
           o.order_delivered_customer_date AS delivered_at,
           o.order_estimated_delivery_date AS promised_at,
           c.customer_state,
           s.item_value AS merchandise_gmv_brl,
           s.freight_value AS freight_charged_brl,
           s.payment_value AS payment_value_brl,
           coalesce(i.item_rows,0) AS item_rows,
           coalesce(i.seller_count,0) AS seller_count,
           coalesce(i.missing_seller_rows,0) AS missing_seller_rows,
           coalesce(r.review_rows,0) AS review_rows,
           coalesce(r.valid_review_rows,0) AS valid_review_rows,
           r.mean_review_score,
           (s.order_id IS NOT NULL) AS has_order_summary
    FROM core.orders o
    LEFT JOIN core.customers c ON c.customer_id = o.customer_id
    LEFT JOIN mart.order_summary s ON s.order_id = o.order_id
    LEFT JOIN items i ON i.order_id = o.order_id
    LEFT JOIN reviews r ON r.order_id = o.order_id
), flags AS (
    SELECT *,
       coalesce(purchase_at < TIMESTAMP '2018-09-01',false) AS in_observation_scope,
       coalesce(order_status = 'delivered' AND purchase_at IS NOT NULL
           AND delivered_at >= purchase_at AND delivered_at < TIMESTAMP '2018-09-01',false) AS observed_valid_delivery,
       coalesce(promised_at::date >= purchase_at::date,false) AS valid_promise,
       coalesce(approved_at < purchase_at,false) AS approval_before_purchase,
       coalesce(carrier_at < approved_at,false) AS carrier_before_approval,
       coalesce(carrier_at < purchase_at,false) AS carrier_before_purchase,
       coalesce(delivered_at < carrier_at,false) AS delivery_before_carrier,
       coalesce(delivered_at < purchase_at,false) AS delivery_before_purchase
    FROM base
), eligibility AS (
    SELECT *, (in_observation_scope AND observed_valid_delivery AND valid_promise) AS sla_eligible,
       coalesce(in_observation_scope AND valid_promise AND promised_at::date < DATE '2018-09-01',false) AS promise_due_in_scope
    FROM flags
)
SELECT *,
    CASE WHEN sla_eligible THEN delivered_at::date - promised_at::date END AS delay_calendar_days,
    CASE WHEN sla_eligible THEN delivered_at::date > promised_at::date END AS is_late,
    CASE WHEN observed_valid_delivery THEN extract(epoch FROM (delivered_at-purchase_at))/86400.0 END AS delivery_elapsed_days,
    CASE WHEN observed_valid_delivery AND approved_at >= purchase_at AND carrier_at >= approved_at
         AND delivered_at >= carrier_at THEN extract(epoch FROM (carrier_at-approved_at))/86400.0 END AS approval_to_carrier_days,
    CASE WHEN observed_valid_delivery AND carrier_at >= purchase_at AND delivered_at >= carrier_at
         THEN extract(epoch FROM (delivered_at-carrier_at))/86400.0 END AS carrier_to_delivery_days,
    CASE WHEN item_rows > 0 AND merchandise_gmv_brl > 0 AND freight_charged_brl >= 0
         THEN freight_charged_brl::numeric / merchandise_gmv_brl::numeric END AS freight_to_gmv_ratio
FROM eligibility;

COMMENT ON VIEW mart.logistics_order_profile IS
'One row per core order; final-status retrospective data, not a point-in-time predictive feature table. SLA among valid deliveries observed before 2018-09-01; unresolved orders excluded from this rate and reported separately. Freight charged is not carrier cost.';

-- Cache both query results once for the checks below. Temporary tables vanish
-- at commit/rollback; the published view remains live and unchanged.
\echo 'Building temporary logistics validation snapshot'
CREATE TEMP TABLE mp_logistics_validation ON COMMIT DROP AS
SELECT * FROM mart.logistics_order_profile;
CREATE UNIQUE INDEX ON mp_logistics_validation(order_id);
ANALYZE mp_logistics_validation;

\echo 'Building temporary financial validation snapshot'
CREATE TEMP TABLE mp_financial_validation ON COMMIT DROP AS
SELECT order_id, item_value, freight_value, payment_value FROM mart.order_summary;
CREATE UNIQUE INDEX ON mp_financial_validation(order_id);
ANALYZE mp_financial_validation;

-- Hard invariants: failures roll back the entire script when invoked as instructed.
DO $$
DECLARE n_core bigint; n_mart bigint; n_unique bigint;
BEGIN
    SELECT count(*) INTO n_core FROM core.orders;
    SELECT count(*), count(DISTINCT order_id) INTO n_mart,n_unique FROM pg_temp.mp_logistics_validation;
    IF n_core = 0 OR n_core <> n_mart OR n_mart <> n_unique THEN
        RAISE EXCEPTION 'Order grain violation: core %, mart %, distinct %',n_core,n_mart,n_unique;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_temp.mp_logistics_validation
        WHERE (sla_eligible AND (is_late IS NULL OR delay_calendar_days IS NULL))
           OR (NOT sla_eligible AND (is_late IS NOT NULL OR delay_calendar_days IS NOT NULL))
           OR (sla_eligible AND is_late IS DISTINCT FROM (delay_calendar_days > 0))
           OR delivery_elapsed_days < 0 OR approval_to_carrier_days < 0 OR carrier_to_delivery_days < 0
           OR valid_review_rows > review_rows OR seller_count > item_rows) THEN
        RAISE EXCEPTION 'Logistics metric invariant violated';
    END IF;
    IF EXISTS (
        SELECT 1 FROM pg_temp.mp_logistics_validation l LEFT JOIN pg_temp.mp_financial_validation s USING (order_id)
        WHERE l.has_order_summary IS DISTINCT FROM (s.order_id IS NOT NULL)
           OR l.merchandise_gmv_brl IS DISTINCT FROM s.item_value
           OR l.freight_charged_brl IS DISTINCT FROM s.freight_value
           OR l.payment_value_brl IS DISTINCT FROM s.payment_value
    ) THEN RAISE EXCEPTION 'Financial reconciliation failed'; END IF;
    RAISE NOTICE 'PASS: order grain, metric invariants, financial reconciliation';
END $$;

-- Coverage and denominator audit. Keep unresolved / missing cases visible.
SELECT count(*) AS all_orders,
       count(*) FILTER (WHERE in_observation_scope) AS scope_orders,
       count(*) FILTER (WHERE in_observation_scope AND order_status='delivered') AS scope_delivered_status,
       count(*) FILTER (WHERE observed_valid_delivery) AS observed_valid_deliveries,
       count(*) FILTER (WHERE sla_eligible) AS sla_eligible_orders,
       count(*) FILTER (WHERE promise_due_in_scope AND NOT observed_valid_delivery) AS due_without_valid_observed_delivery,
       count(*) FILTER (WHERE in_observation_scope AND NOT valid_promise) AS invalid_or_missing_promise,
       count(*) FILTER (WHERE in_observation_scope AND review_rows>1) AS multiple_review_orders,
       count(*) FILTER (WHERE in_observation_scope AND seller_count>1) AS multi_seller_orders
FROM pg_temp.mp_logistics_validation;

SELECT count(*) FILTER (WHERE approval_before_purchase) AS approval_before_purchase,
       count(*) FILTER (WHERE carrier_before_approval) AS carrier_before_approval,
       count(*) FILTER (WHERE carrier_before_purchase) AS carrier_before_purchase,
       count(*) FILTER (WHERE delivery_before_carrier) AS delivery_before_carrier,
       count(*) FILTER (WHERE delivery_before_purchase) AS delivery_before_purchase,
       count(*) FILTER (WHERE in_observation_scope AND item_rows=0) AS scope_without_items,
       count(*) FILTER (WHERE in_observation_scope AND NOT has_order_summary) AS scope_without_summary
FROM pg_temp.mp_logistics_validation;

SELECT count(*) AS sla_orders, count(*) FILTER (WHERE is_late) AS late_orders,
       round(100.0*count(*) FILTER (WHERE is_late)/nullif(count(*),0),4) AS late_pct,
       round(avg(delivery_elapsed_days)::numeric,3) AS mean_delivery_days,
       round(avg(delay_calendar_days)::numeric,3) AS mean_signed_delay_days,
       round(avg(delay_calendar_days) FILTER (WHERE is_late),3) AS mean_late_days
FROM pg_temp.mp_logistics_validation WHERE sla_eligible;

\echo 'LOGISTICS VALIDATION COMPLETED (transaction commits after script)'
