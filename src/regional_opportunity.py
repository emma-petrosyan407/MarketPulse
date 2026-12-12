# MarketPulse
# Regional Opportunity Index

import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


REPORTS = Path("reports")
SOURCE = REPORTS / "regional_performance_2017.csv"

SCENARIOS = {
    "baseline": (0.4, 0.2, 0.4),
    "demand_driven": (0.6, 0.2, 0.2),
    "economy_driven": (0.2, 0.6, 0.2),
    "supply_expansion": (0.2, 0.2, 0.6)
}

COMPONENTS = [
    "demand_score",
    "economic_score",
    "supply_opportunity_score"
]


def percentile_score(series):

    if len(series) < 2:
        raise ValueError("Insufficient observations")

    ranks = series.rank(method="average")

    return 100 * (ranks - 1) / (len(series) - 1)


def prepare_data():

    df = pd.read_csv(SOURCE)

    if len(df) != 27:
        raise ValueError("Unexpected regional coverage")

    if df["state"].duplicated().any():
        raise ValueError("Duplicate regions")

    if set(df["year"]) != {2017}:
        raise ValueError("Unexpected year")

    columns = [
        "demand_gmv",
        "gdp_per_capita_brl",
        "local_supply_pct",
        "orders"
    ]

    for col in columns:
        df[col] = pd.to_numeric(
            df[col], errors="raise"
        )

    required = [
        "demand_gmv",
        "gdp_per_capita_brl",
        "orders"
    ]

    if not np.isfinite(df[required]).all().all():
        raise ValueError("Invalid regional indicators")

    if (df["gdp_per_capita_brl"] <= 0).any():
        raise ValueError("Invalid GDP")

    if (df[["orders", "demand_gmv"]] < 0).any().any():
        raise ValueError("Negative demand indicators")

    eligible = (
        (df["demand_gmv"] > 0)
        & (df["orders"] > 0)
    )

    excluded = df.loc[
        ~eligible, "state"
    ].tolist()

    df = df.loc[eligible].copy()

    if not np.isfinite(df["local_supply_pct"]).all():
        raise ValueError("Missing local supply indicators")

    if not df["local_supply_pct"].between(
        -0.000001, 100.000001
    ).all():
        raise ValueError("Invalid local supply share")

    df["local_supply_pct"] = (
        df["local_supply_pct"].clip(0, 100)
    )

    df["external_supply_pct"] = (
        100 - df["local_supply_pct"]
    )

    df["demand_score"] = percentile_score(
        df["demand_gmv"]
    )

    df["economic_score"] = percentile_score(
        df["gdp_per_capita_brl"]
    )

    df["supply_opportunity_score"] = percentile_score(
        df["external_supply_pct"]
    )

    print("PASS: Regional data validation")
    print("PASS: Component normalization")
    print("Eligible regions:", len(df))
    print("Excluded regions:", excluded)

    return df, excluded


def calculate_ranking(df, weights):

    weights = np.asarray(weights, dtype=float)

    if (
        len(weights) != 3
        or (weights < 0).any()
        or not np.isclose(weights.sum(), 1)
    ):
        raise ValueError("Invalid scenario weights")

    result = df.copy()

    result["opportunity_index"] = (
        result[COMPONENTS].to_numpy() @ weights
    )

    result = result.sort_values(
        ["opportunity_index", "state"],
        ascending=[False, True]
    ).reset_index(drop=True)

    result["rank"] = np.arange(
        1, len(result) + 1
    )

    return result


def sensitivity_analysis(df):

    results = []

    for a, b, c in product(range(1, 8), repeat=3):

        if a + b + c != 10:
            continue

        weights = (a / 10, b / 10, c / 10)

        ranking = calculate_ranking(
            df, weights
        )

        for _, row in ranking.iterrows():

            results.append({
                "state": row["state"],
                "demand_weight": weights[0],
                "economic_weight": weights[1],
                "supply_weight": weights[2],
                "score": float(row["opportunity_index"]),
                "rank": int(row["rank"])
            })

    return pd.DataFrame(results)


def summarize_sensitivity(sensitivity):

    summary = sensitivity.groupby(
        "state"
    ).agg(
        mean_rank=("rank", "mean"),
        best_rank=("rank", "min"),
        worst_rank=("rank", "max"),
        score_std=("score", "std"),
        scenarios=("rank", "size"),
        top_5_frequency=(
            "rank",
            lambda x: 100 * (x <= 5).mean()
        )
    ).reset_index()

    return summary


def run_analysis():

    df, excluded = prepare_data()

    rankings = []

    for name, weights in SCENARIOS.items():

        ranking = calculate_ranking(
            df, weights
        )

        ranking["scenario"] = name

        rankings.append(ranking)

    all_rankings = pd.concat(
        rankings, ignore_index=True
    )

    sensitivity = sensitivity_analysis(df)

    stability = summarize_sensitivity(
        sensitivity
    )

    baseline = all_rankings[
        all_rankings["scenario"] == "baseline"
    ].copy()

    baseline = baseline.merge(
        stability,
        on="state",
        validate="one_to_one"
    )

    # Additional screening for thin observations.
    # This is a managerial threshold, not a statistical test.

    screened = baseline[
        baseline["orders"] >= 100
    ].copy()

    scenario_count = int(
        sensitivity[
            [
                "demand_weight",
                "economic_weight",
                "supply_weight"
            ]
        ].drop_duplicates().shape[0]
    )

    if len(sensitivity) != scenario_count * len(df):
        raise ValueError("Incomplete sensitivity analysis")

    if not baseline["opportunity_index"].between(
        0, 100
    ).all():
        raise ValueError("Invalid index range")

    REPORTS.mkdir(exist_ok=True)

    baseline.to_csv(
        REPORTS / "regional_opportunity_ranking.csv",
        index=False
    )

    all_rankings.to_csv(
        REPORTS / "regional_opportunity_scenarios.csv",
        index=False
    )

    sensitivity.to_csv(
        REPORTS / "regional_opportunity_sensitivity.csv",
        index=False
    )

    screened.to_csv(
        REPORTS / "regional_opportunity_screened.csv",
        index=False
    )

    report = {
        "year": 2017,
        "method": "Weighted percentile ranking",
        "eligible_regions": int(len(df)),
        "excluded_regions": excluded,
        "baseline_weights": SCENARIOS["baseline"],
        "named_scenarios": SCENARIOS,
        "sensitivity_scenarios": scenario_count,
        "minimum_orders_screen": 100,
        "screened_regions": int(len(screened)),
        "baseline_top_5": (
            baseline.head(5)["state"].tolist()
        ),
        "screened_top_5": (
            screened.head(5)["state"].tolist()
        ),
        "most_stable_top_5": (
            stability.sort_values(
                ["top_5_frequency", "mean_rank", "state"],
                ascending=[False, True, True]
            ).head(5)["state"].tolist()
        )
    }

    with open(
        REPORTS / "regional_opportunity.json",
        "w", encoding="utf-8"
    ) as f:

        json.dump(report, f, indent=4, allow_nan=False)

    print("=" * 50)
    print("REGIONAL OPPORTUNITY INDEX")

    for key, value in report.items():
        print(f"{key}: {value}")

    print("-" * 50)
    print("BASELINE TOP 10")

    columns = [
        "rank",
        "state",
        "opportunity_index",
        "orders",
        "top_5_frequency"
    ]

    print(
        baseline[columns].head(10)
        .round(2).to_string(index=False)
    )

    print("-" * 50)
    print("REGIONAL OPPORTUNITY ANALYSIS COMPLETED")


if __name__ == "__main__":
    run_analysis()
