# MarketPulse
# Multi-Horizon Activation Research

from pathlib import Path

import numpy as np
import pandas as pd

from src.database import get_connection
from src.activation_prediction import prepare_data


REPORTS = Path("reports")
HORIZONS = [30, 60, 90]
CUTOFF = pd.Timestamp("2018-09-01")


def get_activation_data():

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
                    (
                        SELECT MIN(
                            o.order_delivered_customer_date
                        )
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
                                < TIMESTAMP '2018-09-01'
                    ) AS first_delivery
                FROM mart.marketing_funnel d
                JOIN core.closed_deals c
                    ON d.mql_id = c.mql_id
                WHERE d.is_converted
                    AND d.valid_deal_chronology
                    AND d.won_date
                        < TIMESTAMP '2018-09-01'
                ORDER BY d.won_date, d.seller_id
            """)

            df = pd.DataFrame(
                cur.fetchall(),
                columns=[
                    col.name for col in cur.description
                ]
            )

    if df.empty:
        raise ValueError("Empty activation dataset")

    if df["seller_id"].isna().any():
        raise ValueError("Missing seller identifiers")

    if df["seller_id"].duplicated().any():
        raise ValueError("Duplicate sellers")

    df["won_date"] = pd.to_datetime(df["won_date"])

    df["first_delivery"] = pd.to_datetime(
        df["first_delivery"]
    )

    df["days_to_deal"] = pd.to_numeric(
        df["days_to_deal"], errors="raise"
    )

    if df["won_date"].isna().any():
        raise ValueError("Missing deal dates")

    if not np.isfinite(df["days_to_deal"]).all():
        raise ValueError("Invalid deal duration")

    if (df["days_to_deal"] < 0).any():
        raise ValueError("Negative deal duration")

    df["log_days_to_deal"] = np.log1p(
        df["days_to_deal"]
    )

    for col in [
        "origin",
        "business_segment",
        "business_type",
        "lead_type"
    ]:

        df[col] = (
            df[col].fillna("unknown")
            .astype(str)
            .str.strip()
            .replace("", "unknown")
        )

    return df


def make_horizon_sample(df, horizon):

    sample = df.copy()

    sample["label_maturity_date"] = (
        sample["won_date"]
        + pd.Timedelta(days=horizon)
    )

    sample = sample[
        sample["label_maturity_date"] <= CUTOFF
    ].copy()

    sample["activated"] = (
        sample["first_delivery"].notna()
        & (
            sample["first_delivery"]
            < sample["label_maturity_date"]
        )
    ).astype(int)

    sample["horizon_days"] = horizon

    return sample


def validate_previous_target(sample):

    previous = prepare_data()

    current_labels = (
        sample.set_index("seller_id")["activated"]
        .sort_index()
    )

    previous_labels = (
        previous.set_index("seller_id")["activated"]
        .sort_index()
    )

    pd.testing.assert_series_equal(
        current_labels,
        previous_labels,
        check_dtype=False
    )

    print("PASS: Previous 90-day target reconciliation")


def build_validation_calendar(sample, horizon):

    rows = []

    for start in pd.date_range(
        "2018-02-01",
        "2018-08-01",
        freq="MS"
    ):

        end = start + pd.DateOffset(months=1)

        train = sample[
            sample["label_maturity_date"] <= start
        ]

        test = sample[
            (sample["won_date"] >= start)
            & (sample["won_date"] < end)
        ]

        train_pos = int(train["activated"].sum())
        test_pos = int(test["activated"].sum())

        train_neg = len(train) - train_pos
        test_neg = len(test) - test_pos

        complete_window = (
            end + pd.Timedelta(days=horizon)
            <= CUTOFF
        )

        usable = (
            complete_window
            and len(train) >= 30
            and len(test) >= 30
            and min(
                train_pos, train_neg,
                test_pos, test_neg
            ) >= 10
        )

        if set(train["seller_id"]) & set(test["seller_id"]):
            raise ValueError("Train-test overlap")

        if len(train) and len(test):

            if (
                train["label_maturity_date"].max()
                > test["won_date"].min()
            ):
                raise ValueError("Temporal leakage")

        rows.append({
            "horizon": horizon,
            "test_month": start.strftime("%Y-%m"),
            "train_n": len(train),
            "train_pos": train_pos,
            "train_neg": train_neg,
            "test_n": len(test),
            "test_pos": test_pos,
            "test_neg": test_neg,
            "complete_test_window": complete_window,
            "usable": usable
        })

    return pd.DataFrame(rows)


def run_analysis():

    df = get_activation_data()

    summaries = []
    calendars = []
    samples = []

    for horizon in HORIZONS:

        sample = make_horizon_sample(df, horizon)

        if sample.empty:
            raise ValueError("Empty horizon sample")

        if horizon == 90:
            validate_previous_target(sample)

        calendar = build_validation_calendar(
            sample, horizon
        )

        calendars.append(calendar)
        samples.append(sample)

        summaries.append({
            "horizon": horizon,
            "sellers": len(sample),
            "activated": int(sample["activated"].sum()),
            "activation_pct": (
                100 * sample["activated"].mean()
            ),
            "usable_folds": int(
                calendar["usable"].sum()
            )
        })

    summary = pd.DataFrame(summaries)

    calendar = pd.concat(
        calendars, ignore_index=True
    )

    REPORTS.mkdir(exist_ok=True)

    summary.to_csv(
        REPORTS / "activation_horizon_summary.csv",
        index=False
    )

    calendar.to_csv(
        REPORTS / "activation_validation_calendar.csv",
        index=False
    )

    # Outcome dates are deliberately excluded.
    # This file contains features and matured targets.

    model_columns = [
        "seller_id",
        "won_date",
        "label_maturity_date",
        "horizon_days",
        "activated",
        "origin",
        "log_days_to_deal",
        "business_segment",
        "business_type",
        "lead_type"
    ]

    pd.concat(
        samples, ignore_index=True
    )[model_columns].to_csv(
        REPORTS / "activation_horizon_dataset.csv",
        index=False
    )

    print("=" * 50)
    print("MULTI-HORIZON ACTIVATION SUMMARY")
    print(summary.round(2).to_string(index=False))

    print("-" * 50)
    print("USABLE VALIDATION FOLDS")

    columns = [
        "horizon",
        "test_month",
        "train_n",
        "train_pos",
        "test_n",
        "test_pos"
    ]

    print(
        calendar.loc[calendar["usable"], columns]
        .to_string(index=False)
    )

    print("-" * 50)
    print("ACTIVATION HORIZON ANALYSIS COMPLETED")


if __name__ == "__main__":
    run_analysis()
