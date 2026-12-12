# MarketPulse 2.1
# Seller Activation Econometric Model

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from scipy.stats import rankdata, fisher_exact
from src.database import get_connection


REPORTS = Path("reports")


def get_model_data():

    with get_connection() as conn:
        with conn.cursor() as cur:

            cur.execute("""
                SELECT
                    d.seller_id,
                    d.origin,
                    d.won_date,
                    d.days_to_deal,
                    COALESCE(SUM(a.item_value), 0) AS gmv_90d
                FROM mart.marketing_funnel AS d
                LEFT JOIN mart.seller_order_activity AS a
                    ON d.seller_id = a.seller_id
                    AND a.order_status = 'delivered'
                    AND a.order_purchase_timestamp >= d.won_date
                    AND a.order_purchase_timestamp
                        < d.won_date + INTERVAL '90 days'
                WHERE d.is_converted
                    AND d.valid_deal_chronology
                    AND d.won_date + INTERVAL '90 days'
                        <= TIMESTAMP '2018-09-01'
                GROUP BY
                    d.seller_id,
                    d.origin,
                    d.won_date,
                    d.days_to_deal
            """)

            rows = cur.fetchall()

    return pd.DataFrame(
        rows,
        columns=[
            "seller_id",
            "origin",
            "won_date",
            "days_to_deal",
            "gmv_90d"
        ]
    )


def prepare_data(df):

    df = df.copy()

    if len(df) != 666:
        raise ValueError("Unexpected sample size")

    if df["seller_id"].isna().any():
        raise ValueError("Missing seller identifiers")

    if df["seller_id"].duplicated().any():
        raise ValueError("Duplicate sellers")

    df["gmv_90d"] = df["gmv_90d"].astype(float)

    if not np.isfinite(df["gmv_90d"]).all():
        raise ValueError("Invalid GMV")

    if (df["gmv_90d"] < 0).any():
        raise ValueError("Negative GMV")

    df["activated"] = (
        df["gmv_90d"] > 0
    ).astype(int)

    df["origin"] = df["origin"].fillna("unknown")

    counts = df["origin"].value_counts()

    rare_channels = counts[
        counts < 30
    ].index

    df["channel"] = df["origin"].where(
        ~df["origin"].isin(rare_channels),
        "other_small_channels"
    )

    df["days_to_deal"] = pd.to_numeric(
        df["days_to_deal"],
        errors="raise"
    )

    if df["days_to_deal"].isna().any():
        raise ValueError("Missing deal duration")

    if (df["days_to_deal"] < 0).any():
        raise ValueError("Invalid deal duration")

    df["log_days_to_deal"] = np.log1p(
        df["days_to_deal"]
    )

    df["won_date"] = pd.to_datetime(
        df["won_date"]
    )

    if df["won_date"].isna().any():
        raise ValueError("Missing deal dates")

    df["cohort_month"] = (
        df["won_date"].dt.year * 12
        + df["won_date"].dt.month
    )

    df["cohort_month"] -= (
        df["cohort_month"].min()
    )

    return df


def roc_auc(y, probabilities):

    y = np.asarray(y)
    ranks = rankdata(probabilities)

    n_positive = int(y.sum())
    n_negative = len(y) - n_positive

    return float(
        (
            ranks[y == 1].sum()
            - n_positive * (n_positive + 1) / 2
        )
        / (n_positive * n_negative)
    )


def run_analysis():

    df = prepare_data(get_model_data())

    formula = (
        "activated ~ "
        "C(channel, Treatment(reference='organic_search'))"
        " + log_days_to_deal + cohort_month"
    )

    model = smf.logit(
        formula=formula,
        data=df
    ).fit(
        disp=False,
        maxiter=200,
        cov_type="HC1"
    )

    if not model.mle_retvals["converged"]:
        raise RuntimeError("Model did not converge")

    ci = model.conf_int()

    coefficients = pd.DataFrame({
        "coefficient": model.params,
        "std_error": model.bse,
        "p_value": model.pvalues,
        "odds_ratio": np.exp(model.params),
        "or_ci_lower": np.exp(ci[0]),
        "or_ci_upper": np.exp(ci[1])
    })

    coefficients.index.name = "variable"

    probabilities = model.predict(df)

    # Standardized model-based probabilities
    # using the same covariate distribution.

    paid_data = df.copy()
    organic_data = df.copy()

    paid_data["channel"] = "paid_search"
    organic_data["channel"] = "organic_search"

    paid_prob = float(
        model.predict(paid_data).mean()
    )

    organic_prob = float(
        model.predict(organic_data).mean()
    )

    # Unadjusted comparison

    paid = df.loc[
        df["origin"] == "paid_search",
        "activated"
    ]

    organic = df.loc[
        df["origin"] == "organic_search",
        "activated"
    ]

    raw_or, raw_p = fisher_exact([
        [int(paid.sum()), int(len(paid) - paid.sum())],
        [
            int(organic.sum()),
            int(len(organic) - organic.sum())
        ]
    ])

    report = {
        "sample_size": int(len(df)),
        "activated_sellers": int(
            df["activated"].sum()
        ),
        "activation_rate": float(
            df["activated"].mean()
        ),
        "converged": True,
        "pseudo_r2": float(model.prsquared),
        "aic": float(model.aic),
        "in_sample_roc_auc": roc_auc(
            df["activated"],
            probabilities
        ),
        "in_sample_brier": float(
            np.mean(
                (df["activated"] - probabilities) ** 2
            )
        ),
        "unadjusted_paid_vs_organic": {
            "odds_ratio": float(raw_or),
            "p_value": float(raw_p)
        },
        "adjusted_paid_probability": paid_prob,
        "adjusted_organic_probability": organic_prob,
        "adjusted_difference_pp": (
            100 * (paid_prob - organic_prob)
        )
    }

    REPORTS.mkdir(exist_ok=True)

    coefficients.to_csv(
        REPORTS / "activation_coefficients.csv"
    )

    with open(
        REPORTS / "activation_model.json",
        "w", encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=4,
            allow_nan=False
        )

    with open(
        REPORTS / "activation_model_summary.txt",
        "w", encoding="utf-8"
    ) as f:

        f.write(model.summary().as_text())

    print(model.summary())

    print("-" * 50)
    print("ACTIVATION MODEL RESULTS")

    for key, value in report.items():
        print(f"{key}: {value}")

    print("ACTIVATION MODEL COMPLETED")


if __name__ == "__main__":
    run_analysis()
