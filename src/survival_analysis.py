# MarketPulse 2.1
# Seller Activation Survival Analysis

import json
from pathlib import Path

import numpy as np
import pandas as pd

from statsmodels.duration.survfunc import (
    SurvfuncRight,
    survdiff
)

from src.database import get_connection


REPORTS = Path("reports")
HORIZON = 90
CHECKPOINTS = [30, 60, 90]


def get_survival_data():

    with get_connection() as conn:
        with conn.cursor() as cur:

            cur.execute("""
                WITH sellers AS (
                    SELECT
                        seller_id,
                        COALESCE(origin, 'unknown') AS origin,
                        won_date,
                        LEAST(
                            won_date + INTERVAL '90 days',
                            TIMESTAMP '2018-09-01'
                        ) AS end_date,
                        won_date + INTERVAL '90 days'
                            <= TIMESTAMP '2018-09-01'
                            AS full_followup
                    FROM mart.marketing_funnel
                    WHERE is_converted
                        AND valid_deal_chronology
                        AND won_date
                            < TIMESTAMP '2018-09-01'
                ),
                events AS (
                    SELECT
                        s.seller_id,
                        s.origin,
                        s.won_date,
                        s.end_date,
                        s.full_followup,
                        MIN(a.order_purchase_timestamp)
                            AS first_sale
                    FROM sellers AS s
                    LEFT JOIN mart.seller_order_activity AS a
                        ON s.seller_id = a.seller_id
                        AND a.order_status = 'delivered'
                        AND a.item_value > 0
                        AND a.order_purchase_timestamp
                            >= s.won_date
                        AND a.order_purchase_timestamp
                            < s.end_date
                    GROUP BY
                        s.seller_id,
                        s.origin,
                        s.won_date,
                        s.end_date,
                        s.full_followup
                )
                SELECT
                    seller_id,
                    origin,
                    full_followup,
                    EXTRACT(EPOCH FROM (
                        COALESCE(first_sale, end_date)
                        - won_date
                    )) / 86400.0 AS duration,
                    CASE WHEN first_sale IS NULL
                        THEN 0 ELSE 1
                    END AS event
                FROM events
                ORDER BY seller_id
            """)

            rows = cur.fetchall()

    return pd.DataFrame(
        rows,
        columns=[
            "seller_id",
            "origin",
            "full_followup",
            "duration",
            "event"
        ]
    )


def validate_data(df):

    if df.empty:
        raise ValueError("Empty sample")

    if df["seller_id"].isna().any():
        raise ValueError("Missing seller identifiers")

    if df["seller_id"].duplicated().any():
        raise ValueError("Duplicate sellers")

    df["duration"] = df["duration"].astype(float)

    if not np.isfinite(df["duration"]).all():
        raise ValueError("Invalid duration")

    if not df["duration"].between(0, HORIZON).all():
        raise ValueError("Duration outside horizon")

    if not df["event"].isin([0, 1]).all():
        raise ValueError("Invalid event")


def activation_probability(km, duration, day):

    idx = np.searchsorted(
        km.surv_times,
        day,
        side="right"
    ) - 1

    survival = (
        float(km.surv_prob[idx])
        if idx >= 0 else 1.0
    )

    if day > duration.max() and survival > 0:
        return None

    return 1 - survival


def analyze_group(df, name, cohort):

    duration = df["duration"].to_numpy()
    event = df["event"].to_numpy(dtype=int)

    km = SurvfuncRight(duration, event)

    summary = {
        "cohort": cohort,
        "channel": name,
        "sellers": int(len(df)),
        "events": int(event.sum()),
        "censored": int(len(df) - event.sum()),
        "partial_followup": int(
            (~df["full_followup"]).sum()
        )
    }

    for day in CHECKPOINTS:

        probability = activation_probability(
            km, duration, day
        )

        summary[f"activation_{day}d_pct"] = (
            100 * probability
            if probability is not None else None
        )

        summary[f"at_risk_{day}d"] = int(
            (duration >= day).sum()
        )

    median_times = km.surv_times[
        km.surv_prob <= 0.5
    ]

    summary["median_activation_days"] = (
        float(median_times[0])
        if len(median_times) else None
    )

    curve = pd.DataFrame({
        "cohort": cohort,
        "channel": name,
        "day": km.surv_times,
        "survival_probability": km.surv_prob,
        "activation_probability": 1 - km.surv_prob
    })

    return summary, curve


def compare_paid_organic(df):

    subset = df[
        df["origin"].isin([
            "paid_search",
            "organic_search"
        ])
    ].copy()

    groups = (
        subset["origin"] == "paid_search"
    ).astype(int)

    statistic, p_value = survdiff(
        subset["duration"].to_numpy(),
        subset["event"].to_numpy(),
        groups.to_numpy()
    )

    return {
        "chi_square": float(statistic),
        "degrees_of_freedom": 1,
        "p_value": float(p_value),
        "sample_size": int(len(subset))
    }


def run_analysis():

    df = get_survival_data()
    validate_data(df)

    mature = df[df["full_followup"]].copy()

    if len(mature) != 666:
        raise ValueError(
            "Full-followup sample differs from "
            "previous activation model"
        )

    if mature["event"].sum() != 288:
        raise ValueError(
            "Activation count differs from "
            "previous activation model"
        )

    summaries = []
    curves = []
    comparisons = {}

    for cohort, data in [
        ("full_90d", mature),
        ("extended", df)
    ]:

        summary, curve = analyze_group(
            data, "all", cohort
        )

        summaries.append(summary)
        curves.append(curve)

        for name, group in data.groupby("origin"):

            summary, curve = analyze_group(
                group, name, cohort
            )

            summaries.append(summary)
            curves.append(curve)

        comparisons[cohort] = (
            compare_paid_organic(data)
        )

    REPORTS.mkdir(exist_ok=True)

    pd.DataFrame(summaries).to_csv(
        REPORTS / "survival_channel_analysis.csv",
        index=False
    )

    pd.concat(curves, ignore_index=True).to_csv(
        REPORTS / "survival_curves.csv",
        index=False
    )

    report = {
        "observation_cutoff": "2018-09-01",
        "horizon_days": HORIZON,
        "extended_sample": int(len(df)),
        "full_followup_sample": int(len(mature)),
        "partial_followup_sample": int(
            len(df) - len(mature)
        ),
        "observed_events": int(df["event"].sum()),
        "paid_vs_organic_logrank": comparisons
    }

    with open(
        REPORTS / "survival_analysis.json",
        "w", encoding="utf-8"
    ) as f:

        json.dump(
            report, f, indent=4,
            allow_nan=False
        )

    print("=" * 50)
    print("SELLER ACTIVATION SURVIVAL ANALYSIS")

    for key, value in report.items():
        print(f"{key}: {value}")

    result = pd.DataFrame(summaries)

    columns = [
        "cohort",
        "channel",
        "sellers",
        "activation_30d_pct",
        "activation_60d_pct",
        "activation_90d_pct",
        "median_activation_days"
    ]

    print(result[columns].round(2).to_string(index=False))

    print("-" * 50)
    print("SURVIVAL ANALYSIS COMPLETED")


if __name__ == "__main__":
    run_analysis()
