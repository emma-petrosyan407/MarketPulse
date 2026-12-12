# MarketPulse
# Predictive Model Diagnostics

from pathlib import Path

import pandas as pd

from src.activation_prediction import (
    prepare_data,
    temporal_split,
    EXTENDED_CATEGORICAL
)


REPORTS = Path("reports")


def run_diagnostics():

    df = prepare_data()

    train, gap, test = temporal_split(df)

    print("=" * 50)
    print("SAMPLE DIAGNOSTICS")

    sample_rows = []

    for name, sample in [
        ("train", train),
        ("gap", gap),
        ("test", test)
    ]:

        sample_rows.append({
            "sample": name,
            "sellers": len(sample),
            "activated": int(
                sample["activated"].sum()
            ),
            "activation_pct": (
                100 * sample["activated"].mean()
            ),
            "median_days_to_deal": (
                sample["days_to_deal"].median()
            )
        })

    samples = pd.DataFrame(sample_rows)

    print(samples.round(2).to_string(index=False))

    print("-" * 50)
    print("MONTHLY ACTIVATION DYNAMICS")

    df["month"] = (
        df["won_date"].dt.to_period("M")
        .astype(str)
    )

    monthly = df.groupby("month").agg(
        sellers=("seller_id", "size"),
        activated=("activated", "sum"),
        activation_rate=("activated", "mean")
    ).reset_index()

    monthly["activation_pct"] = (
        monthly["activation_rate"] * 100
    )

    print(monthly.round(2).to_string(index=False))

    print("-" * 50)
    print("CATEGORICAL FEATURE DRIFT")

    drift_rows = []

    for col in EXTENDED_CATEGORICAL:

        train_dist = train[col].value_counts(
            normalize=True
        )

        test_dist = test[col].value_counts(
            normalize=True
        )

        comparison = pd.concat(
            [train_dist, test_dist],
            axis=1
        ).fillna(0)

        comparison.columns = ["train", "test"]

        tvd = (
            0.5
            * (comparison["train"]
               - comparison["test"]).abs().sum()
        )

        unseen = ~test[col].isin(train[col])

        drift_rows.append({
            "feature": col,
            "train_categories": train[col].nunique(),
            "test_categories": test[col].nunique(),
            "train_unknown_pct": (
                100 * train[col].eq("unknown").mean()
            ),
            "test_unknown_pct": (
                100 * test[col].eq("unknown").mean()
            ),
            "unseen_test_pct": 100 * unseen.mean(),
            "total_variation_distance": float(tvd)
        })

    drift = pd.DataFrame(drift_rows)

    print(drift.round(4).to_string(index=False))

    REPORTS.mkdir(exist_ok=True)

    samples.to_csv(
        REPORTS / "prediction_sample_diagnostics.csv",
        index=False
    )

    monthly.to_csv(
        REPORTS / "prediction_monthly_dynamics.csv",
        index=False
    )

    drift.to_csv(
        REPORTS / "prediction_feature_drift.csv",
        index=False
    )

    print("-" * 50)
    print("PREDICTION DIAGNOSTICS COMPLETED")


if __name__ == "__main__":
    run_diagnostics()
