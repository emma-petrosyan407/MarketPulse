-- MarketPulse
-- Regional Economic Intelligence

-- 1. Common commercial data layer

CREATE OR REPLACE VIEW mart.regional_trade_items AS
SELECT
    EXTRACT(YEAR FROM o.order_purchase_timestamp)::INT AS year,
    o.order_id,
    i.order_item_id,
    c.customer_unique_id,
    c.customer_state AS buyer_state,
    s.seller_state AS seller_state,
    i.seller_id,
    i.price AS item_value,
    i.freight_value,
    o.order_purchase_timestamp,
    o.order_delivered_customer_date,
    o.order_estimated_delivery_date
FROM core.orders AS o
JOIN core.customers AS c
    ON o.customer_id = c.customer_id
JOIN core.order_items AS i
    ON o.order_id = i.order_id
JOIN core.sellers AS s
    ON i.seller_id = s.seller_id
WHERE o.order_status = 'delivered'
    AND o.order_purchase_timestamp >= DATE '2016-01-01'
    AND o.order_purchase_timestamp < DATE '2019-01-01';

-- 2. Regional demand

CREATE OR REPLACE VIEW mart.regional_demand AS
WITH order_level AS (
    SELECT
        year,
        buyer_state AS state,
        order_id,
        customer_unique_id,
        SUM(item_value) AS gmv,
        SUM(freight_value) AS freight,
        order_purchase_timestamp AS purchased_at,
        order_delivered_customer_date AS delivered_at,
        order_estimated_delivery_date AS estimated_at
    FROM mart.regional_trade_items
    GROUP BY
        year, buyer_state, order_id,
        customer_unique_id,
        order_purchase_timestamp,
        order_delivered_customer_date,
        order_estimated_delivery_date
),
validated AS (
    SELECT *,
        delivered_at IS NOT NULL
        AND estimated_at IS NOT NULL
        AND delivered_at >= purchased_at
        AND estimated_at::DATE >= purchased_at::DATE
        AS valid_delivery
    FROM order_level
)
SELECT
    year,
    state,
    COUNT(*) AS orders,
    COUNT(DISTINCT customer_unique_id) AS buyers,
    SUM(gmv) AS demand_gmv,
    SUM(freight) AS freight_value,
    ROUND(AVG(gmv), 2) AS average_order_value,
    COUNT(*) FILTER (
        WHERE valid_delivery
    ) AS valid_delivery_orders,
    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE valid_delivery
                AND delivered_at::DATE > estimated_at::DATE
        ) / NULLIF(
            COUNT(*) FILTER (WHERE valid_delivery), 0
        ), 2
    ) AS late_delivery_pct,
    ROUND(
        100.0 * SUM(freight)
        / NULLIF(SUM(gmv), 0), 2
    ) AS freight_to_gmv_pct
FROM validated
GROUP BY year, state;

-- 3. Regional supply

CREATE OR REPLACE VIEW mart.regional_supply AS
SELECT
    year,
    seller_state AS state,
    COUNT(DISTINCT seller_id) AS active_sellers,
    SUM(item_value) AS supply_gmv,
    ROUND(
        SUM(item_value)
        / NULLIF(COUNT(DISTINCT seller_id), 0),
        2
    ) AS gmv_per_seller,
    COALESCE(
        SUM(item_value) FILTER (
            WHERE buyer_state <> seller_state
        ), 0
    ) AS outbound_gmv
FROM mart.regional_trade_items
GROUP BY year, seller_state;

-- 4. Interstate trade flows

CREATE OR REPLACE VIEW mart.regional_trade_flows AS
SELECT
    year,
    seller_state,
    buyer_state,
    COUNT(DISTINCT order_id) AS orders,
    COUNT(DISTINCT seller_id) AS sellers,
    SUM(item_value) AS gmv,
    SUM(freight_value) AS freight
FROM mart.regional_trade_items
GROUP BY year, seller_state, buyer_state;

-- 5. Integrated regional performance

CREATE OR REPLACE VIEW mart.regional_performance AS
SELECT
    e.year,
    e.state,
    e.state_name,
    e.population,
    e.gdp_brl,
    e.gdp_per_capita_brl,
    COALESCE(d.orders, 0) AS orders,
    COALESCE(d.buyers, 0) AS buyers,
    COALESCE(d.demand_gmv, 0) AS demand_gmv,
    COALESCE(s.active_sellers, 0) AS active_sellers,
    COALESCE(s.supply_gmv, 0) AS supply_gmv,
    d.average_order_value,
    d.valid_delivery_orders,
    d.late_delivery_pct,
    d.freight_to_gmv_pct,
    s.gmv_per_seller,
    ROUND(
        COALESCE(d.demand_gmv, 0) / e.population,
        4
    ) AS gmv_per_capita,
    ROUND(
        100000.0 * COALESCE(d.orders, 0)
        / e.population, 2
    ) AS orders_per_100k,
    ROUND(
        100000.0 * COALESCE(s.active_sellers, 0)
        / e.population, 2
    ) AS sellers_per_100k,
    ROUND(
        100.0 * s.outbound_gmv
        / NULLIF(s.supply_gmv, 0), 2
    ) AS outbound_gmv_pct
FROM core.regional_economics AS e
LEFT JOIN mart.regional_demand AS d
    ON e.state = d.state AND e.year = d.year
LEFT JOIN mart.regional_supply AS s
    ON e.state = s.state AND e.year = s.year;
