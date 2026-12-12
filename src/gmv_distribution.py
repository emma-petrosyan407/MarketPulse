# MarketPulse
# GMV Distribution and Seller Concentration

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPORTS = Path("reports")
FIGURES = REPORTS / "figures"

SOURCE = REPORTS / "seller_commercial_dataset.csv"
HORIZONS = [30, 60, 90]


def load_data():

    df = pd.read_csv(
        SOURCE,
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
        raise ValueError("Activation inconsistency")

    wide = df.pivot(
        index="seller_id",
        columns="horizon_days",
        values="gmv_brl"
    )

    common_ids = wide.dropna(
        subset=HORIZONS
    ).index

    common = df[
        df["seller_id"].isin(common_ids)
    ].copy()

    matched = wide.loc[common_ids]

    if matched.empty:
        raise ValueError("Empty matched cohort")

    monotonic = (
        (matched[30] <= matched[60])
        & (matched[60] <= matched[90])
    )

    if not monotonic.all():
        raise ValueError("Horizon monotonicity failed")

    print("PASS: Dataset validation")
    print("PASS: Matched cohort validation")
    print("Matched sellers:", len(common_ids))

    return df, common


def lorenz_curve(values):

    x = np.sort(
        np.asarray(values, dtype=float)
    )

    if len(x) == 0 or x.sum() <= 0:
        raise ValueError("Undefined Lorenz curve")

    population = np.linspace(
        0, 1, len(x) + 1
    )

    cumulative = np.concatenate([
        [0.0],
        np.cumsum(x) / x.sum()
    ])

    return population, cumulative


def gini_coefficient(values):

    x = np.sort(
        np.asarray(values, dtype=float)
    )

    n = len(x)

    if n == 0 or x.sum() <= 0:
        return np.nan

    ranks = np.arange(1, n + 1)

    gini = (
        2 * np.sum(ranks * x)
        / (n * x.sum())
        - (n + 1) / n
    )

    return float(np.clip(gini, 0, 1))


def top_share(values, fraction):

    x = np.sort(
        np.asarray(values, dtype=float)
    )

    k = max(
        1, int(np.ceil(len(x) * fraction))
    )

    return x[-k:].sum() / x.sum()


def summarize(sample):

    x = sample["gmv_brl"].to_numpy()
    positive = x[x > 0]

    if len(positive) == 0:
        raise ValueError("No positive GMV")

    total = x.sum()

    shares = positive / total
    hhi = np.sum(shares ** 2)

    q25, q50, q75, q90, q95, q99 = (
        np.quantile(
            positive,
            [.25, .50, .75, .90, .95, .99]
        )
    )

    iqr = q75 - q25

    upper_fence = q75 + 1.5 * iqr

    return {
        "sellers": len(x),
        "active_sellers": len(positive),
        "zero_pct": 100 * (x == 0).mean(),
        "total_gmv": total,
        "mean_gmv": x.mean(),
        "positive_mean": positive.mean(),
        "positive_std": np.std(positive, ddof=1),
        "positive_skewness": pd.Series(positive).skew(),
        "positive_p25": q25,
        "positive_median": q50,
        "positive_p75": q75,
        "positive_p90": q90,
        "positive_p95": q95,
        "positive_p99": q99,
        "positive_iqr": iqr,
        "iqr_upper_fence": upper_fence,
        "iqr_outliers": int(
            (positive > upper_fence).sum()
        ),
        "max_gmv": positive.max(),
        "gini_all": gini_coefficient(x),
        "gini_active": gini_coefficient(positive),
        "hhi": hhi,
        "effective_sellers": 1 / hhi,
        "largest_seller_share_pct": (
            100 * positive.max() / total
        ),
        "top_1pct_active_share": (
            100 * top_share(positive, .01)
        ),
        "top_5pct_active_share": (
            100 * top_share(positive, .05)
        ),
        "top_10pct_active_share": (
            100 * top_share(positive, .10)
        ),
        "mean_without_largest": (
            (total - x.max()) / (len(x) - 1)
            if len(x) > 1 else np.nan
        ),
        "mean_winsorized_p99": (
            np.minimum(x, q99).mean()
        )
    }


def create_figures(common):

    FIGURES.mkdir(parents=True, exist_ok=True)

    for horizon in HORIZONS:

        x = common.loc[
            common["horizon_days"] == horizon,
            "gmv_brl"
        ].to_numpy()

        positive = x[x > 0]

        # Positive GMV distribution
        fig, ax = plt.subplots(figsize=(9, 6))

        ax.hist(
            np.log10(positive),
            bins=20,
            edgecolor="white"
        )

        ax.set_title(
            f"MarketPulse | Positive GMV | {horizon} days"
        )

        ax.set_xlabel("log10(GMV in BRL)")
        ax.set_ylabel("Active sellers")
        ax.grid(axis="y", alpha=.2)

        fig.tight_layout()

        fig.savefig(
            FIGURES / f"gmv_distribution_{horizon}d.png",
            dpi=200
        )

        plt.close(fig)

        # Lorenz curves
        fig, ax = plt.subplots(figsize=(8, 7))

        ax.plot(
            [0, 1], [0, 1],
            linestyle="--",
            color="gray",
            label="Perfect equality"
        )

        for name, values in [
            ("All sellers", x),
            ("Active sellers", positive)
        ]:

            population, cumulative = lorenz_curve(values)

            gini = gini_coefficient(values)

            ax.plot(
                population,
                cumulative,
                linewidth=2,
                label=f"{name} | Gini={gini:.3f}"
            )

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        ax.set_title(
            f"MarketPulse | Lorenz Curve | {horizon} days"
        )

        ax.set_xlabel("Cumulative share of sellers")
        ax.set_ylabel("Cumulative share of GMV")

        ax.legend()
        ax.grid(alpha=.2)

        fig.tight_layout()

        fig.savefig(
            FIGURES / f"gmv_lorenz_{horizon}d.png",
            dpi=200
        )

        plt.close(fig)


def run_analysis():

    df, common = load_data()

    rows = []

    for cohort_name, data in [
        ("full", df),
        ("matched", common)
    ]:

        for horizon, sample in data.groupby(
            "horizon_days"
        ):

            rows.append({
                "cohort": cohort_name,
                "horizon": horizon,
                **summarize(sample)
            })

    result = pd.DataFrame(rows)

    if not result["gini_all"].between(0, 1).all():
        raise ValueError("Invalid Gini")

    if not (
        result["effective_sellers"]
        <= result["active_sellers"] + 1e-8
    ).all():
        raise ValueError("Invalid effective seller count")

    result.to_csv(
        REPORTS / "gmv_distribution_summary.csv",
        index=False
    )

    create_figures(common)

    matched = result[
        result["cohort"] == "matched"
    ]

    print("=" * 60)
    print("MATCHED COHORT: GMV DYNAMICS")

    print(matched[[
        "horizon",
        "sellers",
        "active_sellers",
        "total_gmv",
        "mean_gmv"
    ]].round(2).to_string(index=False))

    print("-" * 60)
    print("GMV CONCENTRATION: MATCHED COHORT")

    print(matched[[
        "horizon",
        "gini_all",
        "gini_active",
        "hhi",
        "effective_sellers"
    ]].round(4).to_string(index=False))

    print("-" * 60)
    print("TOP SELLER CONCENTRATION (%)")

    print(matched[[
        "horizon",
        "largest_seller_share_pct",
        "top_1pct_active_share",
        "top_5pct_active_share",
        "top_10pct_active_share"
    ]].round(2).to_string(index=False))

    print("-" * 60)
    print("OUTLIER SENSITIVITY")

    print(matched[[
        "horizon",
        "mean_gmv",
        "mean_without_largest",
        "mean_winsorized_p99",
        "positive_skewness"
    ]].round(2).to_string(index=False))

    print("=" * 60)
    print("GMV DISTRIBUTION ANALYSIS COMPLETED")


if __name__ == "__main__":
    run_analysis()
