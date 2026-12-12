# MarketPulse
# Multi-Horizon Walk-Forward Model Comparison

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss
)


REPORTS = Path("reports")
SOURCE = REPORTS / "activation_horizon_dataset.csv"

CUTOFF = pd.Timestamp("2018-09-01")
HORIZONS = [30, 60, 90]
SEED = 42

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
        ]
    )

    if df.duplicated(
        ["seller_id", "horizon_days"]
    ).any():
        raise ValueError("Duplicate observations")

    if df["seller_id"].isna().any():
        raise ValueError("Missing seller identifiers")

    if not df["activated"].isin([0, 1]).all():
        raise ValueError("Invalid target")

    if set(df["horizon_days"]) != set(HORIZONS):
        raise ValueError("Unexpected horizons")

    if df[
        ["won_date", "label_maturity_date"]
    ].isna().any().any():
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
        raise ValueError("Unmatured observations")

    if not np.isfinite(df["log_days_to_deal"]).all():
        raise ValueError("Invalid numeric feature")

    df["cohort_month"] = (
        (df["won_date"].dt.year - 2017) * 12
        + df["won_date"].dt.month
    )

    for col in EXTENDED_CATEGORICAL:
        df[col] = df[col].fillna("unknown").astype(str)

    return df


def make_pipeline(numeric, categorical, estimator):

    preprocessing = ColumnTransformer([
        (
            "numeric",
            StandardScaler(),
            numeric
        ),
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=10,
                sparse_output=False
            ),
            categorical
        )
    ])

    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", estimator)
    ])


def build_models():

    return {
        "core_logistic": make_pipeline(
            CORE_NUMERIC,
            CORE_CATEGORICAL,
            LogisticRegression(
                C=1.0,
                max_iter=1000
            )
        ),

        "temporal_logistic": make_pipeline(
            CORE_NUMERIC + ["cohort_month"],
            CORE_CATEGORICAL,
            LogisticRegression(
                C=1.0,
                max_iter=1000
            )
        ),

        "extended_logistic": make_pipeline(
            CORE_NUMERIC,
            EXTENDED_CATEGORICAL,
            LogisticRegression(
                C=1.0,
                max_iter=1000
            )
        ),

        "random_forest": make_pipeline(
            CORE_NUMERIC,
            CORE_CATEGORICAL,
            RandomForestClassifier(
                n_estimators=200,
                max_depth=3,
                min_samples_leaf=10,
                random_state=SEED,
                n_jobs=-1
            )
        ),

        "gradient_boosting": make_pipeline(
            CORE_NUMERIC,
            CORE_CATEGORICAL,
            GradientBoostingClassifier(
                n_estimators=50,
                learning_rate=0.05,
                max_depth=2,
                min_samples_leaf=15,
                random_state=SEED
            )
        )
    }


def evaluate(y, probabilities):

    both_classes = y.nunique() == 2

    return {
        "roc_auc": (
            roc_auc_score(y, probabilities)
            if both_classes else np.nan
        ),
        "average_precision": (
            average_precision_score(y, probabilities)
            if both_classes else np.nan
        ),
        "brier_score": brier_score_loss(
            y, probabilities
        ),
        "log_loss": log_loss(
            y, probabilities, labels=[0, 1]
        )
    }


def run_validation():

    df = load_data()

    metrics = []
    predictions = []
    calendar = []

    for horizon in HORIZONS:

        sample = df[
            df["horizon_days"] == horizon
        ].copy()

        for start in pd.date_range(
            "2018-02-01",
            "2018-08-01",
            freq="MS"
        ):

            end = start + pd.DateOffset(months=1)

            train = sample[
                sample["label_maturity_date"] <= start
            ].copy()

            test = sample[
                (sample["won_date"] >= start)
                & (sample["won_date"] < end)
            ].copy()

            complete_window = (
                end + pd.Timedelta(days=horizon)
                <= CUTOFF
            )

            y_train = train["activated"]
            y_test = test["activated"]

            train_pos = int(y_train.sum())
            train_neg = len(train) - train_pos

            usable = (
                complete_window
                and len(train) >= 30
                and len(test) >= 30
                and min(train_pos, train_neg) >= 10
            )

            month = start.strftime("%Y-%m")

            calendar.append({
                "horizon": horizon,
                "test_month": month,
                "train_n": len(train),
                "test_n": len(test),
                "train_positive": train_pos,
                "complete_window": complete_window,
                "usable": usable
            })

            if not usable:
                continue

            if (
                train["label_maturity_date"].max()
                > test["won_date"].min()
            ):
                raise ValueError("Temporal leakage")

            if set(train["seller_id"]) & set(test["seller_id"]):
                raise ValueError("Seller overlap")

            probabilities = {
                "naive_baseline": np.full(
                    len(test),
                    y_train.mean()
                )
            }

            for name, model in build_models().items():

                model.fit(train, y_train)

                probabilities[name] = (
                    model.predict_proba(test)[:, 1]
                )

            for name, probability in probabilities.items():

                result = evaluate(
                    y_test, probability
                )

                metrics.append({
                    "horizon": horizon,
                    "test_month": month,
                    "model": name,
                    "train_n": len(train),
                    "test_n": len(test),
                    "test_positive": int(y_test.sum()),
                    "actual_rate": y_test.mean(),
                    "mean_prediction": probability.mean(),
                    **result
                })

                output = test[[
                    "seller_id",
                    "won_date",
                    "origin",
                    "activated"
                ]].copy()

                output["horizon"] = horizon
                output["test_month"] = month
                output["model"] = name
                output["probability"] = probability

                predictions.append(output)

            print(
                f"PASS: {horizon}d | {month} | "
                f"Train={len(train)} | Test={len(test)}"
            )

    if not metrics:
        raise ValueError("No usable validation folds")

    metrics = pd.DataFrame(metrics)

    predictions = pd.concat(
        predictions,
        ignore_index=True
    )

    if predictions.duplicated([
        "seller_id", "horizon", "model"
    ]).any():
        raise ValueError("Duplicate test predictions")

    summary = metrics.groupby(
        ["horizon", "model"]
    ).agg(
        folds=("test_month", "size"),
        auc_folds=("roc_auc", "count"),
        test_sellers=("test_n", "sum"),
        mean_roc_auc=("roc_auc", "mean"),
        mean_average_precision=(
            "average_precision", "mean"
        )
    ).reset_index()

    pooled = []

    for (horizon, model), group in predictions.groupby(
        ["horizon", "model"]
    ):

        pooled.append({
            "horizon": horizon,
            "model": model,
            "brier_score": brier_score_loss(
                group["activated"],
                group["probability"]
            ),
            "log_loss": log_loss(
                group["activated"],
                group["probability"],
                labels=[0, 1]
            ),
            "actual_rate": group["activated"].mean(),
            "mean_prediction": group["probability"].mean()
        })

    summary = summary.merge(
        pd.DataFrame(pooled),
        on=["horizon", "model"],
        validate="one_to_one"
    )

    baselines = summary.loc[
        summary["model"] == "naive_baseline",
        ["horizon", "brier_score"]
    ].rename(columns={
        "brier_score": "baseline_brier"
    })

    summary = summary.merge(
        baselines,
        on="horizon",
        validate="many_to_one"
    )

    summary["brier_skill_score"] = (
        1 - summary["brier_score"]
        / summary["baseline_brier"]
    )

    REPORTS.mkdir(exist_ok=True)

    metrics.to_csv(
        REPORTS / "walk_forward_fold_metrics.csv",
        index=False
    )

    predictions.to_csv(
        REPORTS / "walk_forward_predictions.csv",
        index=False
    )

    summary.to_csv(
        REPORTS / "walk_forward_model_comparison.csv",
        index=False
    )

    pd.DataFrame(calendar).to_csv(
        REPORTS / "walk_forward_calendar.csv",
        index=False
    )

    columns = [
        "model",
        "folds",
        "test_sellers",
        "mean_roc_auc",
        "brier_score",
        "brier_skill_score",
        "log_loss"
    ]

    for horizon in HORIZONS:

        print("=" * 60)
        print(f"MODEL COMPARISON: {horizon} DAYS")

        result = summary[
            summary["horizon"] == horizon
        ]

        print(
            result[columns]
            .round(4)
            .to_string(index=False)
        )

    print("=" * 60)
    print("WALK-FORWARD VALIDATION COMPLETED")


if __name__ == "__main__":
    run_validation()
