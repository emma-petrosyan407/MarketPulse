# MarketPulse
# Commercial Model Readiness and Ranking

from pathlib import Path

import numpy as np
import pandas as pd

from src.gmv_prediction_diagnostics import (
    load_predictions,
    REFERENCE
)

from src.prediction_error_analysis import selection_weights


REPORTS = Path("reports")

MIN_RMSE_SKILL = 0.02
MAX_ABSOLUTE_BIAS = 15.0
MIN_TEST_MONTHS = 3

EXPERIMENTAL_MODELS = {
    "segment_mean_experimental",
    "two_part_gamma_extended",
    "two_part_smearing_extended"
}

CONTROL_MODELS = {
    "zero_baseline",
    "historical_mean",
    "historical_median",
    "two_part_constant"
}


def read_report(name):

    return pd.read_csv(REPORTS / name)


def build_readiness():

    comparison = read_report(
        "gmv_two_part_comparison.csv"
    )

    bootstrap = read_report(
        "gmv_bootstrap_intervals.csv"
    )

    sensitivity = read_report(
        "gmv_outlier_sensitivity.csv"
    )

    monthly = read_report(
        "gmv_errors_by_cohort.csv"
    )

    keys = ["horizon", "model"]

    intervals = bootstrap.loc[
        bootstrap["metric"] == "rmse_gain_brl",
        keys + ["ci_lower", "ci_upper"]
    ]

    robust = sensitivity.pivot(
        index=keys,
        columns="scenario",
        values="rmse_skill_score"
    ).reset_index()

    robust = robust.rename(columns={
        "original": "skill_original",
        "without_largest": "skill_without_largest",
        "without_top_1pct_active": "skill_without_top_1pct"
    })

    monthly["beats_baseline"] = (
        monthly["rmse_gain_brl"] > 0
    )

    stability = monthly.groupby(keys).agg(
        test_months=("test_month", "nunique"),
        winning_months=("beats_baseline", "sum")
    ).reset_index()

    reference = comparison.loc[
        comparison["model"] == REFERENCE,
        ["horizon", "monthly_aggregate_wape_pct"]
    ].rename(columns={
        "monthly_aggregate_wape_pct":
        "baseline_monthly_wape"
    })

    result = comparison.merge(
        intervals,
        on=keys,
        how="left",
        validate="one_to_one"
    )

    result = result.merge(
        robust,
        on=keys,
        validate="one_to_one"
    )

    result = result.merge(
        stability,
        on=keys,
        validate="one_to_one"
    )

    result = result.merge(
        reference,
        on="horizon",
        validate="many_to_one"
    )

    if len(result) != len(comparison):
        raise ValueError("Incomplete readiness coverage")

    np.testing.assert_allclose(
        result["rmse_skill_score"],
        result["skill_original"],
        atol=1e-8,
        equal_nan=True
    )

    np.testing.assert_array_equal(
        result["folds"],
        result["test_months"]
    )

    result["gate_rmse"] = (
        result["rmse_skill_score"] >= MIN_RMSE_SKILL
    )

    result["gate_bootstrap"] = (
        result["ci_lower"] > 0
    )

    result["gate_robustness"] = (
        (result["skill_without_largest"] > 0)
        & (result["skill_without_top_1pct"] > 0)
    )

    result["gate_bias"] = (
        result["aggregate_bias_pct"].abs()
        <= MAX_ABSOLUTE_BIAS
    )

    result["gate_monthly_wape"] = (
        result["monthly_aggregate_wape_pct"]
        < result["baseline_monthly_wape"]
    )

    result["gate_temporal"] = (
        (result["test_months"] >= MIN_TEST_MONTHS)
        & (
            result["winning_months"]
            > result["test_months"] / 2
        )
    )

    result["gate_no_extended_features"] = (
        ~result["model"].isin(EXPERIMENTAL_MODELS)
    )

    gates = [
        "gate_rmse",
        "gate_bootstrap",
        "gate_robustness",
        "gate_bias",
        "gate_monthly_wape",
        "gate_temporal",
        "gate_no_extended_features"
    ]

    result["passed_gates"] = (
        result[gates].sum(axis=1)
    )

    result["failed_gates"] = result.apply(
        lambda row: "; ".join(
            gate for gate in gates
            if not row[gate]
        ),
        axis=1
    )

    result["research_status"] = np.where(
        result[gates].all(axis=1),
        "candidate_for_independent_validation",
        "research_only"
    )

    result.loc[
        result["model"].isin(CONTROL_MODELS),
        "research_status"
    ] = "benchmark"

    # No fresh holdout or intervention experiment.
    result["production_approved"] = False

    return result


def commercial_ranking():

    df = load_predictions()

    rows = []

    for (horizon, model, month), group in df.groupby(
        ["horizon", "model", "test_month"]
    ):

        actual = group["gmv_brl"].to_numpy(dtype=float)

        predicted = group[
            "predicted_gmv"
        ].to_numpy(dtype=float)

        weights = selection_weights(
            predicted, "top"
        )

        selected = weights.sum()

        captured = np.sum(weights * actual)

        random_expected = (
            selected / len(group)
        ) * actual.sum()

        rows.append({
            "horizon": horizon,
            "model": model,
            "test_month": month,
            "sellers": len(group),
            "selected": selected,
            "captured_gmv": captured,
            "random_expected_gmv": random_expected,
            "total_gmv": actual.sum()
        })

    folds = pd.DataFrame(rows)

    summary = folds.groupby(
        ["horizon", "model"]
    ).agg(
        test_months=("test_month", "nunique"),
        sellers=("sellers", "sum"),
        selected=("selected", "sum"),
        captured_gmv=("captured_gmv", "sum"),
        random_expected_gmv=("random_expected_gmv", "sum"),
        total_gmv=("total_gmv", "sum")
    ).reset_index()

    summary["gmv_capture_pct"] = (
        100 * summary["captured_gmv"]
        / summary["total_gmv"].replace(0, np.nan)
    )

    summary["gmv_lift"] = (
        summary["captured_gmv"]
        / summary["random_expected_gmv"].replace(0, np.nan)
    )

    baseline = summary.loc[
        summary["model"] == REFERENCE,
        "gmv_lift"
    ].dropna()

    np.testing.assert_allclose(
        baseline,
        1.0,
        atol=1e-8
    )

    return folds, summary


def run_analysis():

    readiness = build_readiness()

    ranking_folds, ranking = commercial_ranking()

    readiness.to_csv(
        REPORTS / "gmv_model_readiness.csv",
        index=False
    )

    ranking.to_csv(
        REPORTS / "gmv_commercial_ranking.csv",
        index=False
    )

    ranking_folds.to_csv(
        REPORTS / "gmv_commercial_ranking_folds.csv",
        index=False
    )

    print("=" * 60)
    print("60-DAY COMMERCIAL READINESS")

    sample = readiness.loc[
        readiness["horizon"] == 60
    ].sort_values(
        "passed_gates",
        ascending=False
    )

    print(sample[[
        "model",
        "passed_gates",
        "rmse_skill_score",
        "aggregate_bias_pct"
    ]].round(4).to_string(index=False))

    print("-" * 60)
    print("60-DAY COMMERCIAL RANKING")

    sample = ranking.loc[
        ranking["horizon"] == 60
    ].sort_values(
        "gmv_lift",
        ascending=False
    )

    print(sample[[
        "model",
        "gmv_capture_pct",
        "gmv_lift"
    ]].round(4).to_string(index=False))

    print("=" * 60)
    print("READINESS STATUS: ALL HORIZONS")

    print(
        readiness.groupby([
            "horizon",
            "research_status"
        ]).size().to_string()
    )

    print(
        "Research candidates:",
        int(readiness["research_status"].eq(
            "candidate_for_independent_validation"
        ).sum())
    )

    print(
        "Production approved:",
        int(readiness["production_approved"].sum())
    )

    print("=" * 60)
    print("GMV MODEL READINESS ANALYSIS COMPLETED")


if __name__ == "__main__":
    run_analysis()
