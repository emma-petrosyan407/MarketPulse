# MarketPulse
# Predictive Error and Business Ranking Analysis

from pathlib import Path

import numpy as np
import pandas as pd

from src.model_calibration import load_predictions


REPORTS = Path("reports")
TOP_FRACTION = 0.20
MIN_GROUP_SIZE = 20


def prepare_data():

    df = load_predictions()

    df["origin"] = (
        df["origin"]
        .fillna("unknown")
        .astype(str)
    )

    keys = [
        "seller_id",
        "horizon",
        "test_month"
    ]

    baseline = df.loc[
        df["model"] == "naive_baseline",
        keys + ["probability", "origin"]
    ].rename(columns={
        "probability": "baseline_probability",
        "origin": "baseline_origin"
    })

    df = df.merge(
        baseline,
        on=keys,
        how="left",
        validate="many_to_one"
    )

    if df["baseline_probability"].isna().any():
        raise ValueError("Missing baseline predictions")

    if not df["origin"].eq(
        df["baseline_origin"]
    ).all():
        raise ValueError("Inconsistent marketing origins")

    df["prediction_error"] = (
        df["probability"] - df["activated"]
    )

    df["squared_error"] = (
        df["prediction_error"] ** 2
    )

    df["baseline_error"] = (
        df["baseline_probability"]
        - df["activated"]
    ) ** 2

    df["brier_gain"] = (
        df["baseline_error"]
        - df["squared_error"]
    )

    print("PASS: Paired prediction alignment")

    return df


def group_error_analysis(df, dimension):

    result = df.groupby(
        ["horizon", "model", dimension]
    ).agg(
        observations=("activated", "size"),
        activations=("activated", "sum"),
        actual_rate=("activated", "mean"),
        mean_prediction=("probability", "mean"),
        bias=("prediction_error", "mean"),
        brier_score=("squared_error", "mean"),
        baseline_brier=("baseline_error", "mean"),
        brier_gain=("brier_gain", "mean")
    ).reset_index()

    result["bias_pp"] = (
        100 * result["bias"]
    )

    result["small_sample"] = (
        result["observations"] < MIN_GROUP_SIZE
    )

    return result


def selection_weights(probabilities, direction):

    p = np.asarray(
        probabilities, dtype=float
    )

    n = len(p)

    k = max(
        1, int(np.ceil(n * TOP_FRACTION))
    )

    scores = p if direction == "top" else -p

    threshold = np.sort(scores)[-k]

    above = scores > threshold
    tied = scores == threshold

    weights = above.astype(float)

    remaining = k - above.sum()

    weights[tied] = remaining / tied.sum()

    if not np.isclose(weights.sum(), k):
        raise ValueError("Selection size mismatch")

    return weights


def ranking_analysis(df):

    rows = []

    for (horizon, model, month), group in df.groupby(
        ["horizon", "model", "test_month"]
    ):

        y = group["activated"].to_numpy()
        p = group["probability"].to_numpy()

        for direction in ["top", "bottom"]:

            weights = selection_weights(
                p, direction
            )

            selected = weights.sum()

            selected_events = (
                weights * y
            ).sum()

            rows.append({
                "horizon": horizon,
                "model": model,
                "test_month": month,
                "direction": direction,
                "population": len(group),
                "selected": selected,
                "selected_activations": selected_events,
                "selected_nonactivations": (
                    selected - selected_events
                ),
                "random_expected_activations": (
                    selected * y.mean()
                ),
                "random_expected_nonactivations": (
                    selected * (1 - y.mean())
                ),
                "total_activations": y.sum()
            })

    folds = pd.DataFrame(rows)

    summary = folds.groupby(
        ["horizon", "model", "direction"]
    ).agg(
        months=("test_month", "size"),
        population=("population", "sum"),
        selected=("selected", "sum"),
        selected_activations=(
            "selected_activations", "sum"
        ),
        selected_nonactivations=(
            "selected_nonactivations", "sum"
        ),
        random_expected_activations=(
            "random_expected_activations", "sum"
        ),
        random_expected_nonactivations=(
            "random_expected_nonactivations", "sum"
        ),
        total_activations=("total_activations", "sum")
    ).reset_index()

    summary["selected_activation_rate"] = (
        summary["selected_activations"]
        / summary["selected"]
    )

    summary["activation_lift"] = (
        summary["selected_activations"]
        / summary[
            "random_expected_activations"
        ].replace(0, np.nan)
    )

    summary["nonactivation_lift"] = (
        summary["selected_nonactivations"]
        / summary[
            "random_expected_nonactivations"
        ].replace(0, np.nan)
    )

    summary["activation_capture_pct"] = (
        100 * summary["selected_activations"]
        / summary["total_activations"].replace(0, np.nan)
    )

    return folds, summary


def run_analysis():

    df = prepare_data()

    channels = group_error_analysis(
        df, "origin"
    )

    cohorts = group_error_analysis(
        df, "test_month"
    )

    ranking_folds, ranking = ranking_analysis(df)

    baseline = ranking[
        ranking["model"] == "naive_baseline"
    ]

    np.testing.assert_allclose(
        baseline["activation_lift"].dropna(),
        1.0,
        atol=1e-10
    )

    np.testing.assert_allclose(
        baseline["nonactivation_lift"].dropna(),
        1.0,
        atol=1e-10
    )

    print("PASS: Random selection reconciliation")

    channels.to_csv(
        REPORTS / "prediction_errors_by_channel.csv",
        index=False
    )

    cohorts.to_csv(
        REPORTS / "prediction_errors_by_cohort.csv",
        index=False
    )

    ranking_folds.to_csv(
        REPORTS / "prediction_ranking_folds.csv",
        index=False
    )

    ranking.to_csv(
        REPORTS / "prediction_ranking_summary.csv",
        index=False
    )

    print("=" * 60)
    print("EXTENDED LOGISTIC: MONTHLY ERRORS")

    sample = cohorts[
        cohorts["model"] == "extended_logistic"
    ]

    print(sample[[
        "horizon",
        "test_month",
        "observations",
        "bias_pp",
        "brier_gain"
    ]].round(4).to_string(index=False))

    print("-" * 60)
    print("60-DAY CHANNEL ERROR ANALYSIS")

    sample = channels[
        (channels["horizon"] == 60)
        & (
            channels["model"]
            == "extended_logistic"
        )
        & (~channels["small_sample"])
    ]

    print(sample[[
        "origin",
        "observations",
        "actual_rate",
        "mean_prediction",
        "brier_gain"
    ]].round(4).to_string(index=False))

    print("-" * 60)
    print("TOP 20 PERCENT: ACTIVATION LIFT")

    sample = ranking[
        ranking["direction"] == "top"
    ]

    print(sample.pivot(
        index="model",
        columns="horizon",
        values="activation_lift"
    ).round(3).to_string())

    print("-" * 60)
    print("BOTTOM 20 PERCENT: NONACTIVATION LIFT")

    sample = ranking[
        ranking["direction"] == "bottom"
    ]

    print(sample.pivot(
        index="model",
        columns="horizon",
        values="nonactivation_lift"
    ).round(3).to_string())

    print("=" * 60)
    print("PREDICTION ERROR ANALYSIS COMPLETED")


if __name__ == "__main__":
    run_analysis()
