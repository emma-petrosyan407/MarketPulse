# MarketPulse
# Marketing Channel Commercial Value

from pathlib import Path

import numpy as np
import pandas as pd

from src.gmv_distribution import load_data


REPORTS = Path("reports")
N_BOOTSTRAP = 5000
SEED = 42

PRIMARY_HORIZON = 60
MIN_GROUP_SIZE = 20
MIN_MONTHLY_CHANNEL_SIZE = 5

CHANNEL_A = "paid_search"
CHANNEL_B = "organic_search"


def prepare_data():

    df, common = load_data()

    for data in [df, common]:

        data["origin"] = (
            data["origin"]
            .fillna("unknown")
            .astype(str)
            .str.strip()
            .replace("", "unknown")
        )

        data["cohort_month"] = (
            pd.to_datetime(data["won_date"])
            .dt.to_period("M")
            .astype(str)
        )

    return df, common


def summarize_group(group):

    x = group["gmv_brl"].to_numpy(dtype=float)
    positive = x[x > 0]

    n = len(x)
    total = x.sum()

    activation = len(positive) / n

    conditional_mean = (
        positive.mean()
        if len(positive) else np.nan
    )

    reconstructed = (
        activation * conditional_mean
        if len(positive) else 0
    )

    np.testing.assert_allclose(
        reconstructed,
        x.mean(),
        atol=1e-8
    )

    return {
        "sellers": n,
        "active_sellers": len(positive),
        "activation_pct": 100 * activation,
        "total_gmv": total,
        "mean_gmv": x.mean(),
        "median_gmv": np.median(x),
        "conditional_mean_gmv": conditional_mean,
        "conditional_median_gmv": (
            np.median(positive)
            if len(positive) else np.nan
        ),
        "largest_seller_share_pct": (
            100 * x.max() / total
            if total > 0 else np.nan
        ),
        "mean_without_largest": (
            (total - x.max()) / (n - 1)
            if n > 1 else np.nan
        ),
        "small_sample": n < MIN_GROUP_SIZE
    }


def group_analysis(df, dimensions):

    rows = []

    for keys, group in df.groupby(dimensions):

        if not isinstance(keys, tuple):
            keys = (keys,)

        rows.append({
            **dict(zip(dimensions, keys)),
            **summarize_group(group)
        })

    return pd.DataFrame(rows)


def prepare_comparison(sample):

    sample = sample[
        sample["origin"].isin(
            [CHANNEL_A, CHANNEL_B]
        )
    ].copy()

    blocks = []
    coverage = []

    for month, cohort in sample.groupby("cohort_month"):

        a = cohort.loc[
            cohort["origin"] == CHANNEL_A,
            "gmv_brl"
        ].to_numpy(dtype=float)

        b = cohort.loc[
            cohort["origin"] == CHANNEL_B,
            "gmv_brl"
        ].to_numpy(dtype=float)

        usable = (
            len(a) >= MIN_MONTHLY_CHANNEL_SIZE
            and len(b) >= MIN_MONTHLY_CHANNEL_SIZE
        )

        coverage.append({
            "cohort_month": month,
            "paid_sellers": len(a),
            "organic_sellers": len(b),
            "usable": usable
        })

        if usable:

            blocks.append({
                "month": month,
                "a": a,
                "b": b,
                "size": len(a) + len(b)
            })

    coverage = pd.DataFrame(coverage)

    coverage.to_csv(
        REPORTS / "channel_comparison_coverage.csv",
        index=False
    )

    if not blocks:
        raise ValueError("No comparable monthly cohorts")

    total_size = sum(
        b["size"] for b in blocks
    )

    for block in blocks:

        block["weight"] = (
            block["size"] / total_size
        )

    return blocks, coverage


def standardized_bootstrap(blocks):

    rng = np.random.default_rng(SEED)

    all_values = np.concatenate([
        values
        for block in blocks
        for values in [block["a"], block["b"]]
    ])

    positive = all_values[all_values > 0]

    if len(positive) == 0:
        raise ValueError("No positive GMV")

    cap = np.quantile(positive, .99)

    results = []

    for scenario in ["original", "winsorized_p99"]:

        mean_a = 0.0
        mean_b = 0.0

        boot_diff = np.zeros(N_BOOTSTRAP)

        for block in blocks:

            a = block["a"].copy()
            b = block["b"].copy()
            weight = block["weight"]

            if scenario == "winsorized_p99":

                a = np.minimum(a, cap)
                b = np.minimum(b, cap)

            mean_a += weight * a.mean()
            mean_b += weight * b.mean()

            draw_a = rng.choice(
                a,
                size=(N_BOOTSTRAP, len(a)),
                replace=True
            ).mean(axis=1)

            draw_b = rng.choice(
                b,
                size=(N_BOOTSTRAP, len(b)),
                replace=True
            ).mean(axis=1)

            boot_diff += (
                weight * (draw_a - draw_b)
            )

        lower, upper = np.quantile(
            boot_diff, [.025, .975]
        )

        results.append({
            "horizon": PRIMARY_HORIZON,
            "scenario": scenario,
            "paid_mean_gmv": mean_a,
            "organic_mean_gmv": mean_b,
            "difference_brl": mean_a - mean_b,
            "ci_lower": lower,
            "ci_upper": upper,
            "matched_months": len(blocks),
            "paid_sellers": sum(
                len(b["a"]) for b in blocks
            ),
            "organic_sellers": sum(
                len(b["b"]) for b in blocks
            ),
            "winsor_cap_brl": (
                cap
                if scenario == "winsorized_p99"
                else np.nan
            ),
            "bootstrap_iterations": N_BOOTSTRAP
        })

    return pd.DataFrame(results)


def run_analysis():

    df, common = prepare_data()

    full = group_analysis(
        df,
        ["horizon_days", "origin"]
    )

    matched = group_analysis(
        common,
        ["horizon_days", "origin"]
    )

    cohorts = group_analysis(
        df,
        ["horizon_days", "origin", "cohort_month"]
    )

    full.to_csv(
        REPORTS / "channel_commercial_summary.csv",
        index=False
    )

    matched.to_csv(
        REPORTS / "channel_commercial_matched.csv",
        index=False
    )

    cohorts.to_csv(
        REPORTS / "channel_commercial_cohorts.csv",
        index=False
    )

    sample = df[
        df["horizon_days"] == PRIMARY_HORIZON
    ]

    blocks, coverage = prepare_comparison(sample)

    comparison = standardized_bootstrap(blocks)

    comparison.to_csv(
        REPORTS / "channel_gmv_bootstrap.csv",
        index=False
    )

    primary = full[
        full["horizon_days"] == PRIMARY_HORIZON
    ].sort_values(
        "mean_gmv", ascending=False
    )

    print("=" * 60)
    print("60-DAY CHANNEL COMMERCIAL VALUE")

    print(primary[[
        "origin",
        "sellers",
        "activation_pct",
        "conditional_mean_gmv",
        "mean_gmv"
    ]].round(2).to_string(index=False))

    print("-" * 60)
    print("CHANNEL CONCENTRATION AND SENSITIVITY")

    print(primary[[
        "origin",
        "sellers",
        "largest_seller_share_pct",
        "mean_without_largest",
        "small_sample"
    ]].round(2).to_string(index=False))

    print("-" * 60)
    print("PAID VS ORGANIC: COHORT COVERAGE")

    print(
        coverage.to_string(index=False)
    )

    print("-" * 60)
    print("COHORT-STANDARDIZED GMV COMPARISON")

    print(comparison[[
        "scenario",
        "paid_mean_gmv",
        "organic_mean_gmv",
        "difference_brl",
        "ci_lower",
        "ci_upper"
    ]].round(2).to_string(index=False))

    print("-" * 60)
    print("Matched months:", len(blocks))
    print("Bootstrap iterations:", N_BOOTSTRAP)
    print("CHANNEL COMMERCIAL ANALYSIS COMPLETED")


if __name__ == "__main__":
    run_analysis()
