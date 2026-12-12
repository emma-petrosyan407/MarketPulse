-- MarketPulse 2.0
-- Marketing Channel Performance
-- Wilson confidence intervals

WITH channel_stats AS (
    SELECT
        origin,
        COUNT(*) AS leads,
        COUNT(*) FILTER (
            WHERE is_converted
        ) AS deals,
        COUNT(*) FILTER (
            WHERE days_to_deal BETWEEN 0 AND 90
        ) AS deals_90d
    FROM mart.marketing_funnel
    WHERE first_contact_date <= DATE '2018-11-14' - 90
    GROUP BY origin
),
rates AS (
    SELECT
        *,
        deals::NUMERIC / leads AS p_all,
        deals_90d::NUMERIC / leads AS p,
        1.96::NUMERIC AS z
    FROM channel_stats
),
wilson AS (
    SELECT
        *,
        (p + z*z/(2*leads))
        / (1 + z*z/leads) AS center,
        z * SQRT(
            p*(1-p)/leads
            + z*z/(4*leads*leads)
        ) / (1 + z*z/leads) AS margin
    FROM rates
)
SELECT
    origin,
    leads,
    deals,
    deals_90d,
    ROUND(p_all * 100, 2) AS conv_all_pct,
    ROUND(p * 100, 2) AS conv_90d_pct,
    ROUND(
        GREATEST(0, center-margin)*100, 2
    ) AS ci_lower,
    ROUND(
        LEAST(1, center+margin)*100, 2
    ) AS ci_upper
FROM wilson
ORDER BY conv_90d_pct DESC;
