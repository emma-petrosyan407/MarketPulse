# MarketPulse
# Commercial Feature Engineering and Baseline Models

from pathlib import Path

import numpy as np
import pandas as pd


REPORTS = Path("reports")
SOURCE = REPORTS / "seller_commercial_dataset.csv"
CALENDAR = REPORTS / "walk_forward_calendar.csv"

CUTOFF = pd.Timestamp("2018-09-01")
HORIZONS = [30, 60, 90]
SHRINKAGE_ALPHA = 20

CORE_NUMERIC = ["log_days_to_deal"]
CORE_CATEGORICAL = ["origin"]

EXTENDED_CATEGORICAL = [
    "origin",
    "business_segment",
    "business_type",
    "lead_type"
]


def load_data():

    df = pd.read_csv(
        SOURCE,
        parse_dates=[
            "won_date",
            "label_maturity_date"
        ],
        dtype={"seller_id": str}
    )

    keys = ["seller_id", "horizon_days"]

    if df[keys].isna().any().any():
        raise ValueError("Missing observation keys")

    if df.duplicated(keys).any():
        raise ValueError("Duplicate observations")

    if set(df["horizon_days"]) != set(HORIZONS):
        raise ValueError("Unexpected horizons")

    if not np.isfinite(df["gmv_brl"]).all():
        raise ValueError("Invalid GMV")

    if (df["gmv_brl"] < 0).any():
        raise ValueError("Negative GMV")

    if not df["activated"].eq(
        (df["gmv_brl"] > 0).astype(int)
    ).all():
        raise ValueError("Target inconsistency")

    dates = [
        "won_date",
        "label_maturity_date"
    ]

    if df[dates].isna().any().any():
        raise ValueError("Missing dates")

    expected = (
        df["won_date"]
        + pd.to_timedelta(
            df["horizon_days"], unit="D"
        )
    )

    if not expected.eq(
        df["label_maturity_date"]
    ).all():
        raise ValueError("Invalid maturity dates")

    if not df["label_maturity_date"].le(CUTOFF).all():
        raise ValueError("Incomplete observation window")

    if not np.isfinite(
        df["log_days_to_deal"]
    ).all():
        raise ValueError("Invalid numeric feature")

    if (df["log_days_to_deal"] < 0).any():
        raise ValueError("Negative log deal duration")

    for col in EXTENDED_CATEGORICAL:

        df[col] = (
            df[col].fillna("unknown")
            .astype(str)
            .str.strip()
            .replace("", "unknown")
        )

    df["cohort_month"] = (
        (df["won_date"].dt.year - 2017) * 12
        + df["won_date"].dt.month
    )

    print("PASS: Commercial dataset validation")

    return df


def temporal_folds(df):

    calendar = pd.read_csv(CALENDAR)

    if calendar.duplicated(
        ["horizon", "test_month"]
    ).any():
        raise ValueError("Duplicate calendar rows")

    calendar = calendar[
        calendar["usable"].eq(True)
    ]

    if calendar.empty:
        raise ValueError("No validation folds")

    for row in calendar.itertuples(index=False):

        horizon = int(row.horizon)

        start = pd.Timestamp(row.test_month)
        end = start + pd.DateOffset(months=1)

        sample = df[
            df["horizon_days"] == horizon
        ]

        train = sample[
            sample["label_maturity_date"] <= start
        ].copy()

        test = sample[
            (sample["won_date"] >= start)
            & (sample["won_date"] < end)
        ].copy()

        if len(train) != row.train_n:
            raise ValueError("Train size mismatch")

        if len(test) != row.test_n:
            raise ValueError("Test size mismatch")

        if train.empty or test.empty:
            raise ValueError("Empty validation fold")

        if (
            end + pd.Timedelta(days=horizon)
            > CUTOFF
        ):
            raise ValueError("Incomplete test window")

        if set(train["seller_id"]) & set(test["seller_id"]):
            raise ValueError("Seller overlap")

        if (
            train["label_maturity_date"].max()
            > test["won_date"].min()
        ):
            raise ValueError("Temporal leakage")

        yield (
            horizon,
            start.strftime("%Y-%m"),
            train,
            test
        )


def feature_diagnostics(train, test):

    rows = []

    for col in EXTENDED_CATEGORICAL:

        rows.append({
            "feature": col,
            "train_categories": train[col].nunique(),
            "test_categories": test[col].nunique(),
            "train_unknown_pct": (
                100 * train[col].eq("unknown").mean()
            ),
            "test_unknown_pct": (
                100 * test[col].eq("unknown").mean()
            ),
            "unseen_test_pct": (
                100 * (~test[col].isin(train[col])).mean()
            )
        })

    return rows


def smoothed_group_mean(train, test, column):

    global_mean = train["gmv_brl"].mean()

    groups = train.groupby(column)["gmv_brl"].agg(
        ["sum", "count"]
    )

    estimates = (
        groups["sum"]
        + SHRINKAGE_ALPHA * global_mean
    ) / (
        groups["count"]
        + SHRINKAGE_ALPHA
    )

    return (
        test[column]
        .map(estimates)
        .fillna(global_mean)
        .to_numpy(dtype=float)
    )


def baseline_predictions(train, test):

    n = len(test)

    return {
        "zero_baseline": np.zeros(n),

        "historical_mean": np.full(
            n, train["gmv_brl"].mean()
        ),

        "historical_median": np.full(
            n, train["gmv_brl"].median()
        ),

        "channel_mean": smoothed_group_mean(
            train, test, "origin"
        ),

        "segment_mean_experimental": (
            smoothed_group_mean(
                train, test, "business_segment"
            )
        )
    }


def evaluate(y, prediction):

    y = np.asarray(y, dtype=float)

    p = np.asarray(prediction, dtype=float)

    if not np.isfinite(p).all():
        raise ValueError("Invalid predictions")

    if (p < 0).any():
        raise ValueError("Negative predictions")

    errors = p - y

    actual_total = y.sum()
    predicted_total = p.sum()

    return {
        "observations": len(y),

        "actual_total": actual_total,

        "predicted_total": predicted_total,

        "mae": np.abs(errors).mean(),

        "rmse": np.sqrt(
            np.mean(errors ** 2)
        ),

        "wape_pct": (
            100 * np.abs(errors).sum() / actual_total
            if actual_total > 0 else np.nan
        ),

        "mean_bias_brl": errors.mean(),

        "aggregate_bias_pct": (
            100 * (predicted_total - actual_total)
            / actual_total
            if actual_total > 0 else np.nan
        )
    }


def run_analysis():

    df = load_data()

    metrics = []
    predictions = []
    diagnostics = []
    fold_rows = []

    for horizon, month, train, test in temporal_folds(df):

        fold_rows.append({
            "horizon": horizon,
            "test_month": month,
            "train_n": len(train),
            "train_positive": int(train["activated"].sum()),
            "test_n": len(test),
            "test_positive": int(test["activated"].sum()),
            "train_mean_gmv": train["gmv_brl"].mean(),
            "test_mean_gmv": test["gmv_brl"].mean()
        })

        for row in feature_diagnostics(train, test):

            diagnostics.append({
                "horizon": horizon,
                "test_month": month,
                **row
            })

        y = test["gmv_brl"].to_numpy()

        for model, p in baseline_predictions(
            train, test
        ).items():

            metrics.append({
                "horizon": horizon,
                "test_month": month,
                "model": model,
                **evaluate(y, p)
            })

            output = test[[
                "seller_id",
                "won_date",
                "origin",
                "activated",
                "gmv_brl"
            ]].copy()

            output["horizon"] = horizon
            output["test_month"] = month
            output["model"] = model
            output["predicted_gmv"] = p

            predictions.append(output)

        print(
            f"PASS: {horizon}d | {month} | "
            f"Train={len(train)} | Test={len(test)}"
        )

    if not predictions:
        raise ValueError("No baseline predictions")

    predictions = pd.concat(
        predictions,
        ignore_index=True
    )

    if predictions.duplicated([
        "seller_id", "horizon", "model"
    ]).any():
        raise ValueError("Duplicate test predictions")

    summary = []

    for (horizon, model), group in predictions.groupby(
        ["horizon", "model"]
    ):

        summary.append({
            "horizon": horizon,
            "model": model,
            "folds": group["test_month"].nunique(),
            **evaluate(
                group["gmv_brl"],
                group["predicted_gmv"]
            )
        })

    summary = pd.DataFrame(summary)

    reference = summary.loc[
        summary["model"] == "historical_mean",
        ["horizon", "rmse"]
    ].rename(columns={
        "rmse": "reference_rmse"
    })

    summary = summary.merge(
        reference,
        on="horizon",
        validate="many_to_one"
    )

    summary["rmse_skill_score"] = (
        1 - summary["rmse"]
        / summary["reference_rmse"].replace(0, np.nan)
    )

    pd.DataFrame(metrics).to_csv(
        REPORTS / "gmv_baseline_fold_metrics.csv",
        index=False
    )

    predictions.to_csv(
        REPORTS / "gmv_baseline_predictions.csv",
        index=False
    )

    pd.DataFrame(diagnostics).to_csv(
        REPORTS / "gmv_feature_diagnostics.csv",
        index=False
    )

    pd.DataFrame(fold_rows).to_csv(
        REPORTS / "gmv_validation_folds.csv",
        index=False
    )

    summary.to_csv(
        REPORTS / "gmv_baseline_comparison.csv",
        index=False
    )

    print("=" * 60)
    print("GMV VALIDATION FOLDS")

    print(
        pd.DataFrame(fold_rows)
        .round(2)
        .to_string(index=False)
    )

    columns = [
        "model",
        "mae",
        "rmse",
        "wape_pct",
        "aggregate_bias_pct"
    ]

    for horizon in HORIZONS:

        print("-" * 60)
        print(f"BASELINE COMPARISON: {horizon} DAYS")

        sample = summary[
            summary["horizon"] == horizon
        ]

        print(
            sample[columns]
            .round(2)
            .to_string(index=False)
        )

    print("=" * 60)
    print("GMV BASELINE ANALYSIS COMPLETED")


if __name__ == "__main__":
    run_analysis()
