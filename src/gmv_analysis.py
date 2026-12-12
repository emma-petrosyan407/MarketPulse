# MarketPulse 2.1
# GMV Distribution and Bootstrap Analysis

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import skew

from src.database import get_connection


REPORTS = Path("reports")
N_BOOTSTRAP = 10000
RANDOM_SEED = 42


def get_seller_data():

    with get_connection() as conn:
        with conn.cursor() as cur:

            cur.execute("""
                SELECT
                    d.mql_id,
                    d.seller_id,
                    d.origin,
                    COUNT(a.order_id) AS orders_90d,
                    COALESCE(SUM(a.item_value), 0) AS gmv_90d
                FROM mart.marketing_funnel AS d
                LEFT JOIN mart.seller_order_activity AS a
                    ON d.seller_id = a.seller_id
                    AND a.order_status = 'delivered'
                    AND a.order_purchase_timestamp >= d.won_date
                    AND a.order_purchase_timestamp
                        < d.won_date + INTERVAL '90 days'
                WHERE d.is_converted
                    AND d.valid_deal_chronology
                    AND d.won_date + INTERVAL '90 days'
                        <= TIMESTAMP '2018-09-01'
                GROUP BY
                    d.mql_id,
                    d.seller_id,
                    d.origin
            """)

            return cur.fetchall()


def gini(values):

    x = np.sort(np.asarray(values, dtype=float))

    if np.any(x < 0):
        raise ValueError("Negative GMV values")

    if x.sum() == 0:
        return None

    n = len(x)
    ranks = np.arange(1, n + 1)

    return float(
        2 * np.sum(ranks * x) / (n * x.sum())
        - (n + 1) / n
    )


def distribution_metrics(values):

    x = np.asarray(values, dtype=float)

    n = len(x)
    top_n = max(1, int(np.ceil(n * 0.1)))
    positive = x[x > 0]

    return {
        "sellers": n,
        "total_gmv": float(x.sum()),
        "mean_gmv": float(x.mean()),
        "median_gmv": float(np.median(x)),
        "median_positive_gmv": (
            float(np.median(positive))
            if len(positive) else None
        ),
        "std_gmv": (
            float(x.std(ddof=1))
            if n > 1 else None
        ),
        "p90": float(np.percentile(x, 90)),
        "p99": float(np.percentile(x, 99)),
        "max_gmv": float(x.max()),
        "zero_gmv_pct": float(
            100 * np.mean(x == 0)
        ),
        "skewness": (
            float(skew(x, bias=False))
            if n >= 3 and np.ptp(x) > 0
            else None
        ),
        "gini": gini(x),
        "top_10_pct_share": (
            float(
                100 * np.sort(x)[-top_n:].sum()
                / x.sum()
            )
            if x.sum() > 0 else None
        )
    }


def bootstrap_mean(values, rng):

    x = np.asarray(values, dtype=float)

    samples = rng.choice(
        x,
        size=(N_BOOTSTRAP, len(x)),
        replace=True
    )

    return samples.mean(axis=1)


def confidence_interval(samples):

    lower, upper = np.percentile(
        samples, [2.5, 97.5]
    )

    return [float(lower), float(upper)]


def run_analysis():

    rng = np.random.default_rng(RANDOM_SEED)

    rows = get_seller_data()

    seller_ids = [row[1] for row in rows]

    if None in seller_ids:
        raise ValueError("Missing seller identifiers")

    if len(set(seller_ids)) != len(rows):
        raise ValueError("Duplicate seller identifiers")

    all_values = np.array(
        [float(row[4]) for row in rows]
    )

    if not np.all(np.isfinite(all_values)):
        raise ValueError("Invalid GMV values")

    if np.any(all_values < 0):
        raise ValueError("Negative GMV values")

    groups = {}

    for mql_id, seller_id, origin, orders, gmv in rows:

        groups.setdefault(
            origin, []
        ).append(float(gmv))

    overall = distribution_metrics(all_values)

    overall["mean_gmv_ci_95"] = (
        confidence_interval(
            bootstrap_mean(all_values, rng)
        )
    )

    channel_results = []

    for origin, values in sorted(groups.items()):

        metrics = distribution_metrics(values)

        metrics["origin"] = origin

        # Avoid reporting unstable bootstrap
        # estimates for very small groups.

        if len(values) >= 30:

            lower, upper = confidence_interval(
                bootstrap_mean(values, rng)
            )

        else:

            lower, upper = None, None

        metrics["mean_ci_lower"] = lower
        metrics["mean_ci_upper"] = upper

        channel_results.append(metrics)

    paid = np.asarray(groups["paid_search"])
    organic = np.asarray(groups["organic_search"])

    difference_samples = (
        bootstrap_mean(paid, rng)
        - bootstrap_mean(organic, rng)
    )

    comparison = {
        "paid_sellers": len(paid),
        "organic_sellers": len(organic),
        "paid_mean_gmv": float(paid.mean()),
        "organic_mean_gmv": float(organic.mean()),
        "difference_brl": float(
            paid.mean() - organic.mean()
        ),
        "difference_ci_95": confidence_interval(
            difference_samples
        )
    }

    REPORTS.mkdir(exist_ok=True)

    report = {
        "bootstrap_iterations": N_BOOTSTRAP,
        "random_seed": RANDOM_SEED,
        "overall_distribution": overall,
        "paid_vs_organic": comparison
    }

    with open(
        REPORTS / "gmv_distribution.json",
        "w", encoding="utf-8"
    ) as f:

        json.dump(
            report, f, indent=4,
            allow_nan=False
        )

    with open(
        REPORTS / "gmv_channel_analysis.csv",
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(channel_results[0])
        )

        writer.writeheader()
        writer.writerows(channel_results)

    print("=" * 50)
    print("OVERALL GMV DISTRIBUTION")

    for key, value in overall.items():
        print(f"{key}: {value}")

    print("-" * 50)
    print("PAID SEARCH VS ORGANIC SEARCH")

    for key, value in comparison.items():
        print(f"{key}: {value}")

    print("-" * 50)
    print("Bootstrap iterations:", N_BOOTSTRAP)
    print("GMV ANALYSIS COMPLETED")


if __name__ == "__main__":
    run_analysis()
