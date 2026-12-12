# MarketPulse | Customer Intelligence

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.database import get_connection


REPORTS = Path("reports")
FIGURES = REPORTS / "figures"

SNAPSHOT = pd.Timestamp("2018-08-31")
HORIZONS = [30, 60, 90, 180]


def load_purchase_history():

    query = """
        SELECT
            order_id,
            customer_unique_id,
            purchase_at,
            purchase_number,
            gmv_brl::DOUBLE PRECISION AS gmv_brl,
            freight_brl::DOUBLE PRECISION AS freight_brl,
            payment_brl::DOUBLE PRECISION AS payment_brl
        FROM mart.customer_purchase_history
        ORDER BY customer_unique_id, purchase_at, order_id
    """

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query)

            df = pd.DataFrame(
                cur.fetchall(),
                columns=[c[0] for c in cur.description]
            )

    df["purchase_at"] = pd.to_datetime(df["purchase_at"])
    df["purchase_date"] = df["purchase_at"].dt.normalize()

    return df


def validate_history(df):

    assert not df.empty

    required = [
        "order_id",
        "customer_unique_id",
        "purchase_at",
        "purchase_number",
        "gmv_brl"
    ]

    assert not df[required].isna().any().any()
    assert df["order_id"].is_unique
    assert np.isfinite(df["gmv_brl"]).all()
    assert (df["gmv_brl"] > 0).all()
    assert (df["purchase_date"] <= SNAPSHOT).all()

    sequence = df.groupby("customer_unique_id").cumcount() + 1

    np.testing.assert_array_equal(
        df["purchase_number"], sequence
    )

    print("PASS: Purchase history validation")
    print("PASS: Unique orders and purchase sequence")
    print("PASS: Observation window")


def build_customer_profiles(df):

    profiles = df.groupby("customer_unique_id").agg(
        first_purchase=("purchase_date", "min"),
        last_purchase=("purchase_date", "max"),
        order_count=("order_id", "size"),
        purchase_days=("purchase_date", "nunique"),
        observed_gmv_brl=("gmv_brl", "sum"),
        average_order_value_brl=("gmv_brl", "mean")
    ).reset_index()

    df = df.merge(
        profiles[["customer_unique_id", "first_purchase"]],
        on="customer_unique_id",
        validate="many_to_one"
    )

    later = df.loc[
        df["purchase_date"] > df["first_purchase"]
    ]

    first_repeat = later.groupby(
        "customer_unique_id"
    )["purchase_date"].min().rename("first_later_purchase")

    profiles = profiles.merge(
        first_repeat,
        on="customer_unique_id",
        how="left",
        validate="one_to_one"
    )

    profiles["recency_days"] = (
        SNAPSHOT - profiles["last_purchase"]
    ).dt.days

    profiles["observation_age_days"] = (
        SNAPSHOT - profiles["first_purchase"]
    ).dt.days

    profiles["days_to_repeat"] = (
        profiles["first_later_purchase"]
        - profiles["first_purchase"]
    ).dt.days

    profiles["is_repeat_customer"] = profiles["order_count"] > 1

    profiles["is_later_day_repeat"] = profiles["purchase_days"] > 1

    profiles["cohort_month"] = (
        profiles["first_purchase"].dt.to_period("M")
    )

    profiles["purchase_behaviour"] = np.select(
        [
            profiles["order_count"].eq(1),
            profiles["purchase_days"].eq(1)
        ],
        [
            "single_order",
            "same_day_multiple_orders"
        ],
        default="multiple_purchase_days"
    )

    assert profiles["customer_unique_id"].is_unique
    assert profiles["order_count"].sum() == len(df)
    assert (profiles["recency_days"] >= 0).all()

    np.testing.assert_allclose(
        profiles["observed_gmv_brl"].sum(),
        df["gmv_brl"].sum(),
        atol=0.01,
        rtol=0
    )

    np.testing.assert_array_equal(
        profiles["is_later_day_repeat"],
        profiles["days_to_repeat"].notna()
    )

    print("PASS: Customer profile reconciliation")
    print("PASS: GMV reconciliation")

    return df, profiles


def customer_kpis(df, profiles):

    total_gmv = df["gmv_brl"].sum()

    repeat_gmv = df.loc[
        df["purchase_number"] > 1, "gmv_brl"
    ].sum()

    later_gmv = df.loc[
        df["purchase_date"] > df["first_purchase"],
        "gmv_brl"
    ].sum()

    repeat_customer_gmv = profiles.loc[
        profiles["is_repeat_customer"],
        "observed_gmv_brl"
    ].sum()

    metrics = {
        "unique_customers": len(profiles),
        "total_orders": len(df),
        "total_gmv_brl": total_gmv,
        "repeat_customers": profiles["is_repeat_customer"].sum(),
        "later_day_repeat_customers": profiles["is_later_day_repeat"].sum(),
        "repeat_purchase_rate_pct": profiles["is_repeat_customer"].mean() * 100,
        "later_day_repeat_rate_pct": profiles["is_later_day_repeat"].mean() * 100,
        "average_order_value_brl": total_gmv / len(df),
        "orders_per_customer": len(df) / len(profiles),
        "gmv_per_customer_brl": total_gmv / len(profiles),
        "repeat_order_gmv_brl": repeat_gmv,
        "repeat_order_gmv_share_pct": 100 * repeat_gmv / total_gmv,
        "later_day_gmv_share_pct": 100 * later_gmv / total_gmv,
        "repeat_customer_total_gmv_share_pct":
            100 * repeat_customer_gmv / total_gmv
    }

    return pd.DataFrame(
        list(metrics.items()),
        columns=["metric", "value"]
    )


def behaviour_summary(profiles):

    result = profiles.groupby(
        "purchase_behaviour", as_index=False
    ).agg(
        customers=("customer_unique_id", "size"),
        orders=("order_count", "sum"),
        gmv_brl=("observed_gmv_brl", "sum")
    )

    result["customer_share_pct"] = (
        100 * result["customers"] / result["customers"].sum()
    )

    result["gmv_share_pct"] = (
        100 * result["gmv_brl"] / result["gmv_brl"].sum()
    )

    return result


def cohort_retention(df, profiles):

    df = df.copy()

    df["cohort_month"] = (
        df["first_purchase"].dt.to_period("M")
    )

    df["month_number"] = (
        12 * (
            df["purchase_date"].dt.year
            - df["first_purchase"].dt.year
        )
        + df["purchase_date"].dt.month
        - df["first_purchase"].dt.month
    )

    sizes = profiles.groupby("cohort_month").size()

    active = df.groupby([
        "cohort_month", "month_number"
    ])["customer_unique_id"].nunique().unstack()

    last_month = SNAPSHOT.to_period("M")

    max_age = last_month.ordinal - sizes.index.min().ordinal

    active = active.reindex(
        index=sizes.index,
        columns=range(max_age + 1)
    ).fillna(0)

    retention = active.div(sizes, axis=0) * 100

    for cohort in retention.index:

        available = last_month.ordinal - cohort.ordinal

        retention.loc[
            cohort, retention.columns > available
        ] = np.nan

        active.loc[
            cohort, active.columns > available
        ] = np.nan

    np.testing.assert_allclose(retention[0], 100)

    observed = retention.to_numpy()
    observed = observed[np.isfinite(observed)]

    assert ((observed >= 0) & (observed <= 100)).all()
    assert sizes.sum() == len(profiles)

    print("PASS: Cohort reconciliation")
    print("PASS: Retention bounds")

    return retention, active, sizes


def fixed_horizon_retention(profiles):

    rows = []
    cohort_rows = []

    for horizon in HORIZONS:

        eligible = profiles.loc[
            profiles["observation_age_days"] >= horizon
        ].copy()

        eligible["returned"] = eligible["days_to_repeat"].le(horizon)

        n = len(eligible)
        returned = int(eligible["returned"].sum())

        rows.append({
            "horizon_days": horizon,
            "eligible_customers": n,
            "repeat_customers": returned,
            "repeat_rate_pct": 100 * returned / n if n else np.nan
        })

        for cohort, group in eligible.groupby("cohort_month"):

            cohort_rows.append({
                "cohort_month": str(cohort),
                "horizon_days": horizon,
                "eligible_customers": len(group),
                "repeat_customers": int(group["returned"].sum()),
                "repeat_rate_pct": group["returned"].mean() * 100
            })

    return pd.DataFrame(rows), pd.DataFrame(cohort_rows)


def create_figures(retention, horizons):

    FIGURES.mkdir(parents=True, exist_ok=True)

    sample = retention.loc[
        retention.index >= pd.Period("2017-01", freq="M")
    ].iloc[:, 1:13]

    if not sample.empty:

        values = sample.to_numpy(dtype=float)

        cmap = plt.get_cmap("YlGn").copy()
        cmap.set_bad("#eeeeee")

        finite = values[np.isfinite(values)]

        vmax = max(
            float(finite.max()) if finite.size else 0,
            1.0
        )

        fig, ax = plt.subplots(figsize=(13, 9))

        image = ax.imshow(
            np.ma.masked_invalid(values),
            aspect="auto",
            cmap=cmap,
            vmin=0,
            vmax=vmax
        )

        ax.set_xticks(
            range(len(sample.columns)),
            labels=[f"M{i}" for i in sample.columns]
        )

        ax.set_yticks(
            range(len(sample.index)),
            labels=sample.index.astype(str)
        )

        for i in range(len(sample.index)):
            for j in range(len(sample.columns)):

                if np.isfinite(values[i, j]):

                    ax.text(
                        j, i,
                        f"{values[i, j]:.1f}%",
                        ha="center",
                        va="center",
                        fontsize=7
                    )

        ax.set_title("MarketPulse | Monthly Customer Retention")
        ax.set_xlabel("Months since first observed purchase")
        ax.set_ylabel("Customer cohort")

        fig.colorbar(image, ax=ax, label="Retention (%)")
        fig.tight_layout()

        fig.savefig(
            FIGURES / "customer_retention_heatmap.png",
            dpi=200
        )

        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        horizons["horizon_days"].astype(str),
        horizons["repeat_rate_pct"]
    )

    ax.set_title("MarketPulse | Fixed-Horizon Repeat Purchases")
    ax.set_xlabel("Observation horizon (days)")
    ax.set_ylabel("Later-day repeat rate (%)")
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        FIGURES / "customer_repeat_horizons.png",
        dpi=200
    )

    plt.close(fig)


def main():

    REPORTS.mkdir(exist_ok=True)

    df = load_purchase_history()

    validate_history(df)

    df, profiles = build_customer_profiles(df)

    kpis = customer_kpis(df, profiles)
    behaviour = behaviour_summary(profiles)

    retention, counts, sizes = cohort_retention(
        df, profiles
    )

    horizons, cohort_horizons = fixed_horizon_retention(
        profiles
    )

    outputs = {
        "customer_kpis.csv": kpis,
        "customer_behaviour_summary.csv": behaviour,
        "customer_profiles.csv": profiles,
        "customer_repeat_horizons.csv": horizons,
        "customer_cohort_fixed_horizons.csv": cohort_horizons
    }

    for name, result in outputs.items():
        result.to_csv(REPORTS / name, index=False)

    retention.to_csv(
        REPORTS / "customer_retention_matrix.csv"
    )

    counts.to_csv(
        REPORTS / "customer_cohort_active_counts.csv"
    )

    sizes.rename("cohort_size").to_csv(
        REPORTS / "customer_cohort_sizes.csv"
    )

    create_figures(retention, horizons)

    print("=" * 60)
    print("CUSTOMER INTELLIGENCE SUMMARY")
    print(kpis.round(4).to_string(index=False))

    print("-" * 60)
    print("CUSTOMER BEHAVIOUR")
    print(behaviour.round(2).to_string(index=False))

    print("-" * 60)
    print("FIXED-HORIZON RETENTION")
    print(horizons.round(4).to_string(index=False))

    print("-" * 60)
    print("MONTHLY RETENTION")
    print(retention.iloc[:, :7].round(2).tail(12).to_string())

    print("=" * 60)
    print("Observation end:", SNAPSHOT.date())
    print("Customer cohorts:", len(sizes))
    print("PASS: Customer and cohort reconciliation")
    print("CUSTOMER ANALYTICS COMPLETED")


if __name__ == "__main__":
    main()
