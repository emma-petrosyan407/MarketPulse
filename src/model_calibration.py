# MarketPulse
# Out-of-Sample Probability Calibration

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from statsmodels.stats.proportion import proportion_confint


REPORTS = Path("reports")
FIGURES = REPORTS / "figures"

SOURCE = REPORTS / "walk_forward_predictions.csv"
COMPARISON = REPORTS / "walk_forward_model_comparison.csv"

HORIZONS = [30, 60, 90]
N_BINS = 5


def load_predictions():

    df = pd.read_csv(SOURCE)

    keys = ["seller_id", "horizon", "model"]

    if df[keys].isna().any().any():
        raise ValueError("Missing observation keys")

    if df.duplicated(keys).any():
        raise ValueError("Duplicate predictions")

    if not df["activated"].isin([0, 1]).all():
        raise ValueError("Invalid target")

    if not df["probability"].between(0, 1).all():
        raise ValueError("Invalid probabilities")

    if set(df["horizon"]) != set(HORIZONS):
        raise ValueError("Invalid horizons")

    models = set(df["model"])

    if len(models) != 6 or "naive_baseline" not in models:
        raise ValueError("Unexpected model coverage")

    for horizon, sample in df.groupby("horizon"):

        if set(sample["model"]) != models:
            raise ValueError("Incomplete model coverage")

        baseline = sample[
            sample["model"] == "naive_baseline"
        ].set_index("seller_id").sort_index()

        for model, group in sample.groupby("model"):

            current = group.set_index(
                "seller_id"
            ).sort_index()

            pd.testing.assert_frame_equal(
                baseline[["activated", "test_month"]],
                current[["activated", "test_month"]]
            )

    print("PASS: Prediction alignment")
    print("PASS: Probability validation")

    return df


def calibration_bins(group):

    group = group.copy()

    group["bin"] = np.minimum(
        (group["probability"] * N_BINS).astype(int),
        N_BINS - 1
    )

    rows = []

    for bin_id, sample in group.groupby("bin"):

        n = len(sample)
        events = int(sample["activated"].sum())

        predicted = sample["probability"].mean()
        observed = events / n

        lower, upper = proportion_confint(
            count=events,
            nobs=n,
            alpha=0.05,
            method="wilson"
        )

        rows.append({
            "bin": int(bin_id),
            "bin_lower": bin_id / N_BINS,
            "bin_upper": (bin_id + 1) / N_BINS,
            "observations": n,
            "events": events,
            "mean_prediction": predicted,
            "observed_rate": observed,
            "ci_lower": lower,
            "ci_upper": upper,
            "absolute_error": abs(predicted - observed)
        })

    return pd.DataFrame(rows)


def run_calibration():

    df = load_predictions()

    summary_rows = []
    all_bins = []
    monthly_rows = []

    for (horizon, model), group in df.groupby(
        ["horizon", "model"]
    ):

        bins = calibration_bins(group)

        ece = np.average(
            bins["absolute_error"],
            weights=bins["observations"]
        )

        actual = group["activated"].mean()
        predicted = group["probability"].mean()

        summary_rows.append({
            "horizon": horizon,
            "model": model,
            "observations": len(group),
            "actual_rate": actual,
            "mean_prediction": predicted,
            "calibration_bias_pp": (
                100 * (predicted - actual)
            ),
            "ece": ece,
            "occupied_bins": len(bins)
        })

        bins["horizon"] = horizon
        bins["model"] = model

        all_bins.append(bins)

        for month, cohort in group.groupby("test_month"):

            monthly_rows.append({
                "horizon": horizon,
                "model": model,
                "test_month": month,
                "observations": len(cohort),
                "actual_rate": cohort["activated"].mean(),
                "mean_prediction": cohort["probability"].mean(),
                "calibration_bias_pp": 100 * (
                    cohort["probability"].mean()
                    - cohort["activated"].mean()
                )
            })

    summary = pd.DataFrame(summary_rows)

    bins = pd.concat(
        all_bins, ignore_index=True
    )

    monthly = pd.DataFrame(monthly_rows)

    summary.to_csv(
        REPORTS / "model_calibration_summary.csv",
        index=False
    )

    bins.to_csv(
        REPORTS / "model_calibration_bins.csv",
        index=False
    )

    monthly.to_csv(
        REPORTS / "model_calibration_monthly.csv",
        index=False
    )

    return summary, bins


def create_figures(bins):

    FIGURES.mkdir(parents=True, exist_ok=True)

    for horizon in HORIZONS:

        fig, ax = plt.subplots(figsize=(9, 7))

        ax.plot(
            [0, 1], [0, 1],
            linestyle="--",
            color="gray",
            label="Perfect calibration"
        )

        sample = bins[bins["horizon"] == horizon]

        for model, group in sample.groupby("model"):

            group = group.sort_values("mean_prediction")

            ax.plot(
                group["mean_prediction"],
                group["observed_rate"],
                marker="o",
                label=model
            )

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed activation rate")

        ax.set_title(
            f"MarketPulse | {horizon}-day calibration"
        )

        ax.grid(alpha=0.2)
        ax.legend(fontsize=9)

        fig.tight_layout()

        fig.savefig(
            FIGURES / f"calibration_{horizon}d.png",
            dpi=200
        )

        plt.close(fig)


def print_results(summary):

    comparison = pd.read_csv(COMPARISON)

    for horizon in HORIZONS:

        print("=" * 50)
        print(f"MODEL COMPARISON: {horizon} DAYS")

        sample = comparison[
            comparison["horizon"] == horizon
        ]

        print(
            sample[[
                "model",
                "mean_roc_auc",
                "brier_score",
                "brier_skill_score"
            ]].round(4).to_string(index=False)
        )

        print("-" * 50)
        print("CALIBRATION")

        sample = summary[
            summary["horizon"] == horizon
        ]

        print(
            sample[[
                "model",
                "actual_rate",
                "mean_prediction",
                "calibration_bias_pp",
                "ece"
            ]].round(4).to_string(index=False)
        )


def main():

    summary, bins = run_calibration()

    create_figures(bins)

    print_results(summary)

    print("=" * 50)
    print("MODEL CALIBRATION COMPLETED")


if __name__ == "__main__":
    main()
