# MarketPulse
# Advanced Seller Activation Prediction

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss
)

from src.database import get_connection


REPORTS = Path("reports")

SPLIT_DATE = pd.Timestamp("2018-05-01")
OBSERVATION_END = pd.Timestamp("2018-09-01")
HORIZON = pd.Timedelta(days=90)

NUMERIC = [
    "log_days_to_deal",
    "cohort_month"
]

BASIC_CATEGORICAL = [
    "origin"
]

EXTENDED_CATEGORICAL = [
    "origin",
    "business_segment",
    "business_type",
    "lead_type",
    "lead_behaviour_profile"
]


def get_data():

    with get_connection() as conn:
        with conn.cursor() as cur:

            cur.execute("""
                SELECT
                    d.seller_id,
                    d.origin,
                    d.won_date,
                    d.days_to_deal,
                    c.business_segment,
                    c.business_type,
                    c.lead_type,
                    c.lead_behaviour_profile,
                    CASE WHEN EXISTS (
                        SELECT 1
                        FROM core.order_items i
                        JOIN core.orders o
                            ON i.order_id = o.order_id
                        WHERE i.seller_id = d.seller_id
                            AND i.price > 0
                            AND o.order_status = 'delivered'
                            AND o.order_purchase_timestamp
                                >= d.won_date
                            AND o.order_delivered_customer_date
                                >= o.order_purchase_timestamp
                            AND o.order_delivered_customer_date
                                < d.won_date + INTERVAL '90 days'
                    )
                    THEN 1 ELSE 0 END AS activated
                FROM mart.marketing_funnel d
                JOIN core.closed_deals c
                    ON d.mql_id = c.mql_id
                WHERE d.is_converted
                    AND d.valid_deal_chronology
                    AND d.won_date + INTERVAL '90 days'
                        <= TIMESTAMP '2018-09-01'
                ORDER BY d.won_date, d.seller_id
            """)

            return pd.DataFrame(
                cur.fetchall(),
                columns=[
                    col.name for col in cur.description
                ]
            )


def prepare_data():

    df = get_data()

    if len(df) != 666:
        raise ValueError("Unexpected sample size")

    if df["seller_id"].isna().any():
        raise ValueError("Missing seller identifiers")

    if df["seller_id"].duplicated().any():
        raise ValueError("Duplicate sellers")

    df["won_date"] = pd.to_datetime(
        df["won_date"]
    )

    df["days_to_deal"] = pd.to_numeric(
        df["days_to_deal"],
        errors="raise"
    )

    if not np.isfinite(df["days_to_deal"]).all():
        raise ValueError("Invalid deal duration")

    if (df["days_to_deal"] < 0).any():
        raise ValueError("Negative deal duration")

    if df["won_date"].isna().any():
        raise ValueError("Missing deal dates")

    if not df["activated"].isin([0, 1]).all():
        raise ValueError("Invalid target")

    df["log_days_to_deal"] = np.log1p(
        df["days_to_deal"]
    )

    df["cohort_month"] = (
        (df["won_date"].dt.year - 2017) * 12
        + df["won_date"].dt.month
    )

    for col in EXTENDED_CATEGORICAL:

        df[col] = (
            df[col]
            .fillna("unknown")
            .astype(str)
            .str.strip()
            .replace("", "unknown")
        )

    df["label_maturity_date"] = (
        df["won_date"] + HORIZON
    )

    return df


def temporal_split(df):

    train = df[
        df["label_maturity_date"] <= SPLIT_DATE
    ].copy()

    test = df[
        (df["won_date"] >= SPLIT_DATE)
        & (
            df["label_maturity_date"]
            <= OBSERVATION_END
        )
    ].copy()

    gap = df[
        (df["won_date"] < SPLIT_DATE)
        & (
            df["label_maturity_date"]
            > SPLIT_DATE
        )
    ].copy()

    if len(train) + len(test) + len(gap) != len(df):
        raise ValueError("Split reconciliation failed")

    for name, sample in [
        ("train", train),
        ("test", test)
    ]:

        if len(sample) < 30:
            raise ValueError(
                f"Insufficient sample: {name}"
            )

        if sample["activated"].nunique() != 2:
            raise ValueError(
                f"Missing target class: {name}"
            )

    if set(train["seller_id"]) & set(test["seller_id"]):
        raise ValueError("Train-test overlap")

    if (
        train["label_maturity_date"].max()
        > test["won_date"].min()
    ):
        raise ValueError("Temporal leakage detected")

    print("PASS: Temporal split")
    print("PASS: Label maturity")
    print("PASS: No seller overlap")

    return train, gap, test


def build_model(categorical):

    preprocessing = ColumnTransformer([
        (
            "numeric",
            StandardScaler(),
            NUMERIC
        ),
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=10
            ),
            categorical
        )
    ])

    return Pipeline([
        ("preprocessing", preprocessing),
        (
            "classifier",
            LogisticRegression(
                C=1.0,
                max_iter=1000
            )
        )
    ])


def evaluate(y, probabilities):

    return {
        "roc_auc": float(
            roc_auc_score(y, probabilities)
        ),
        "average_precision": float(
            average_precision_score(y, probabilities)
        ),
        "brier_score": float(
            brier_score_loss(y, probabilities)
        ),
        "log_loss": float(
            log_loss(y, probabilities, labels=[0, 1])
        )
    }


def describe_sample(df):

    return {
        "sellers": int(len(df)),
        "activated": int(df["activated"].sum()),
        "activation_rate": float(
            df["activated"].mean()
        ),
        "first_deal": str(df["won_date"].min()),
        "last_deal": str(df["won_date"].max())
    }


def run_analysis():

    df = prepare_data()

    train, gap, test = temporal_split(df)

    y_train = train["activated"]
    y_test = test["activated"]

    baseline_rate = float(y_train.mean())

    baseline_predictions = np.full(
        len(test),
        baseline_rate
    )

    results = {
        "naive_baseline": evaluate(
            y_test, baseline_predictions
        )
    }

    predictions = test[[
        "seller_id",
        "won_date",
        "activated"
    ]].copy()

    predictions["naive_baseline"] = (
        baseline_predictions
    )

    for name, categorical in [
        ("basic_logistic", BASIC_CATEGORICAL),
        ("extended_logistic", EXTENDED_CATEGORICAL)
    ]:

        model = build_model(categorical)

        model.fit(train, y_train)

        probability = model.predict_proba(test)[:, 1]

        results[name] = evaluate(
            y_test, probability
        )

        predictions[name] = probability

        print(f"PASS: {name}")

    report = {
        "target": "Positive sale delivered within 90 days",
        "split_date": str(SPLIT_DATE.date()),
        "observation_end": str(OBSERVATION_END.date()),
        "horizon_days": 90,
        "train": describe_sample(train),
        "test": describe_sample(test),
        "gap_sellers": int(len(gap)),
        "regularization_c": 1.0,
        "test_metrics": results
    }

    REPORTS.mkdir(exist_ok=True)

    pd.DataFrame(results).T.to_csv(
        REPORTS / "activation_prediction_metrics.csv",
        index_label="model"
    )

    predictions.to_csv(
        REPORTS / "activation_test_predictions.csv",
        index=False
    )

    with open(
        REPORTS / "activation_prediction.json",
        "w", encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=4,
            allow_nan=False
        )

    print("=" * 50)
    print("TEMPORAL VALIDATION")

    print("Train:", report["train"])
    print("Test:", report["test"])
    print("Gap sellers:", len(gap))

    print("-" * 50)
    print("OUT-OF-SAMPLE MODEL COMPARISON")

    print(
        pd.DataFrame(results).T
        .round(4)
        .to_string()
    )

    print("-" * 50)
    print("ACTIVATION PREDICTION COMPLETED")


if __name__ == "__main__":
    run_analysis()
