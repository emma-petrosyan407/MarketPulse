# MarketPulse
# Seller Commercial Intelligence
# Multi-Horizon Commercial Dataset

from pathlib import Path

import numpy as np
import pandas as pd

from src.database import get_connection


REPORTS = Path("reports")
SOURCE = REPORTS / "activation_horizon_dataset.csv"

HORIZONS = [30, 60, 90]


def extract_commercial_data():

    with get_connection() as conn:
        with conn.cursor() as cur:

            cur.execute("""
                SELECT
                    d.seller_id,
                    d.won_date,

                    COALESCE(s.gmv_30, 0) AS gmv_30,
                    COALESCE(s.gmv_60, 0) AS gmv_60,
                    COALESCE(s.gmv_90, 0) AS gmv_90

                FROM mart.marketing_funnel d

                LEFT JOIN LATERAL (

                    SELECT

                        SUM(i.price) FILTER (
                            WHERE
                                o.order_delivered_customer_date
                                < d.won_date + INTERVAL '30 days'
                        ) AS gmv_30,

                        SUM(i.price) FILTER (
                            WHERE
                                o.order_delivered_customer_date
                                < d.won_date + INTERVAL '60 days'
                        ) AS gmv_60,

                        SUM(i.price) FILTER (
                            WHERE
                                o.order_delivered_customer_date
                                < d.won_date + INTERVAL '90 days'
                        ) AS gmv_90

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

                        AND o.order_delivered_customer_date
                            < TIMESTAMP '2018-09-01'

                ) s ON TRUE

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
        raise ValueError("Empty commercial dataset")

    if df["seller_id"].isna().any():
        raise ValueError("Missing seller identifiers")

    if df["seller_id"].duplicated().any():
        raise ValueError("Duplicate sellers")

    df["won_date"] = pd.to_datetime(
        df["won_date"]
    )

    columns = [
        "gmv_30",
        "gmv_60",
        "gmv_90"
    ]

    for col in columns:

        df[col] = pd.to_numeric(
            df[col], errors="raise"
        )

    if not np.isfinite(df[columns]).all().all():
        raise ValueError("Invalid GMV values")

    if (df[columns] < 0).any().any():
        raise ValueError("Negative GMV")

    monotonic = (
        (df["gmv_30"] <= df["gmv_60"])
        & (df["gmv_60"] <= df["gmv_90"])
    )

    if not monotonic.all():
        raise ValueError("GMV horizon inconsistency")

    print("PASS: Commercial data extraction")
    print("PASS: Nonnegative GMV")
    print("PASS: Horizon monotonicity")

    return df


def build_dataset():

    reference = pd.read_csv(
        SOURCE,
        parse_dates=[
            "won_date",
            "label_maturity_date"
        ],
        dtype={"seller_id": str}
    )

    keys = [
        "seller_id",
        "horizon_days"
    ]

    if reference[keys].isna().any().any():
        raise ValueError("Missing reference keys")

    if reference.duplicated(keys).any():
        raise ValueError("Duplicate reference rows")

    if set(reference["horizon_days"]) != set(HORIZONS):
        raise ValueError("Unexpected horizons")

    if not reference["activated"].isin([0, 1]).all():
        raise ValueError("Invalid activation target")

    if not reference["label_maturity_date"].le(
        pd.Timestamp("2018-09-01")
    ).all():
        raise ValueError("Incomplete observation window")

    commercial = extract_commercial_data()

    long = commercial.melt(
        id_vars=[
            "seller_id",
            "won_date"
        ],
        value_vars=[
            "gmv_30",
            "gmv_60",
            "gmv_90"
        ],
        var_name="horizon",
        value_name="gmv_brl"
    )

    long["horizon_days"] = (
        long["horizon"]
        .str.replace("gmv_", "", regex=False)
        .astype(int)
    )

    long = long.rename(
        columns={
            "won_date": "commercial_won_date"
        }
    )

    dataset = reference.merge(
        long[
            keys + [
                "gmv_brl",
                "commercial_won_date"
            ]
        ],
        on=keys,
        how="left",
        validate="one_to_one"
    )

    if len(dataset) != len(reference):
        raise ValueError("Row reconciliation failed")

    if dataset["gmv_brl"].isna().any():
        raise ValueError("Unmatched commercial observations")

    if not dataset["won_date"].eq(
        dataset["commercial_won_date"]
    ).all():
        raise ValueError("Deal date inconsistency")

    actual_activation = (
        dataset["gmv_brl"] > 0
    ).astype(int)

    if not actual_activation.eq(
        dataset["activated"]
    ).all():
        raise ValueError(
            "Activation and GMV target mismatch"
        )

    dataset = dataset.drop(
        columns=["commercial_won_date"]
    )

    print("PASS: Seller-horizon reconciliation")
    print("PASS: Deal date reconciliation")
    print("PASS: Activation target reconciliation")

    return dataset


def summarize_dataset(dataset):

    rows = []

    for horizon, sample in dataset.groupby(
        "horizon_days"
    ):

        positive = sample.loc[
            sample["gmv_brl"] > 0,
            "gmv_brl"
        ]

        n = len(sample)

        rows.append({
            "horizon": horizon,
            "sellers": n,
            "active_sellers": len(positive),
            "zero_gmv_sellers": n - len(positive),
            "activation_pct": (
                100 * len(positive) / n
            ),
            "total_gmv": sample["gmv_brl"].sum(),
            "mean_gmv": sample["gmv_brl"].mean(),
            "median_gmv": sample["gmv_brl"].median(),
            "conditional_mean_gmv": positive.mean(),
            "conditional_median_gmv": positive.median(),
            "max_gmv": sample["gmv_brl"].max()
        })

    result = pd.DataFrame(rows)

    reconstructed = (
        result["activation_pct"] / 100
        * result["conditional_mean_gmv"]
    )

    np.testing.assert_allclose(
        reconstructed,
        result["mean_gmv"],
        atol=1e-8
    )

    print("PASS: Two-part GMV identity")

    return result


def main():

    dataset = build_dataset()

    summary = summarize_dataset(dataset)

    REPORTS.mkdir(exist_ok=True)

    dataset.to_csv(
        REPORTS / "seller_commercial_dataset.csv",
        index=False
    )

    summary.to_csv(
        REPORTS / "seller_commercial_summary.csv",
        index=False
    )

    print("=" * 60)
    print("SELLER COMMERCIAL DATASET")

    print("Total observations:", len(dataset))

    print(
        "Unique sellers:",
        dataset["seller_id"].nunique()
    )

    print("-" * 60)
    print("ACTIVATION SUMMARY")

    print(summary[[
        "horizon",
        "sellers",
        "active_sellers",
        "zero_gmv_sellers",
        "activation_pct"
    ]].round(2).to_string(index=False))

    print("-" * 60)
    print("GMV SUMMARY (BRL)")

    print(summary[[
        "horizon",
        "total_gmv",
        "mean_gmv",
        "conditional_mean_gmv",
        "conditional_median_gmv",
        "max_gmv"
    ]].round(2).to_string(index=False))

    print("=" * 60)
    print("SELLER COMMERCIAL DATASET COMPLETED")


if __name__ == "__main__":
    main()
