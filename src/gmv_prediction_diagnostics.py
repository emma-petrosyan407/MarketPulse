# MarketPulse
# GMV Prediction Diagnostics and Uncertainty

from pathlib import Path

import numpy as np
import pandas as pd

from src.gmv_baselines import evaluate


REPORTS = Path("reports")

REFERENCE = "historical_mean"
PRIMARY_HORIZON = 60

N_BOOTSTRAP = 3000
SEED = 42
MIN_GROUP_SIZE = 20


def load_predictions():

    df = pd.read_csv(
        REPORTS / "gmv_two_part_predictions.csv",
        dtype={"seller_id": str, "test_month": str}
    )

    keys = [
        "horizon",
        "test_month",
        "seller_id"
    ]

    required = keys + [
        "model",
        "gmv_brl",
        "predicted_gmv"
    ]

    if df[required].isna().any().any():
        raise ValueError("Missing prediction values")

    if df.duplicated(keys + ["model"]).any():
        raise ValueError("Duplicate predictions")

    values = df[[
        "gmv_brl", "predicted_gmv"
    ]].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Invalid GMV values")

    if (values < 0).any():
        raise ValueError("Negative GMV values")

    if not df.groupby(keys)["gmv_brl"].nunique().eq(1).all():
        raise ValueError("Inconsistent actual GMV")

    df["origin"] = df["origin"].fillna("unknown")

    if not df.groupby(keys)["origin"].nunique().eq(1).all():
        raise ValueError("Inconsistent marketing channel")

    if set(df["horizon"]) != {30, 60, 90}:
        raise ValueError("Incomplete horizon coverage")

    models = set(df["model"])

    if len(models) != 16 or REFERENCE not in models:
        raise ValueError("Unexpected model coverage")

    print("PASS: Prediction dataset validation")

    return df


def prepare_paired_data(sample):

    keys = ["test_month", "seller_id"]

    wide = sample.pivot(
        index=keys,
        columns="model",
        values="predicted_gmv"
    ).sort_index()

    if wide.isna().any().any():
        raise ValueError("Incomplete paired predictions")

    if len(wide.columns) != 16:
        raise ValueError("Incomplete model coverage")

    actual = sample.loc[
        sample["model"] == REFERENCE
    ].set_index(keys).loc[wide.index]

    y = actual["gmv_brl"].to_numpy(dtype=float)

    p = wide.to_numpy(dtype=float)

    models = list(wide.columns)

    months = wide.index.get_level_values(
        "test_month"
    ).to_numpy()

    return y, p, models, months


def paired_bootstrap(
    horizon, y, p, models, months, rng
):

    reference_index = models.index(REFERENCE)

    squared = (p - y[:, None]) ** 2

    absolute = np.abs(
        p - y[:, None]
    )

    boot_squared = np.zeros(
        (N_BOOTSTRAP, len(models))
    )

    boot_absolute = np.zeros_like(
        boot_squared
    )

    for month in np.unique(months):

        mask = months == month

        n = int(mask.sum())

        # Bootstrap observation frequencies.
        # Identical samples for all models.

        weights = rng.multinomial(
            n,
            np.full(n, 1 / n),
            size=N_BOOTSTRAP
        )

        boot_squared += weights @ squared[mask]

        boot_absolute += weights @ absolute[mask]

    boot_rmse = np.sqrt(
        boot_squared / len(y)
    )

    boot_mae = boot_absolute / len(y)

    point_rmse = np.sqrt(
        squared.mean(axis=0)
    )

    point_mae = absolute.mean(axis=0)

    results = []

    for metric, point, draws in [
        ("rmse_gain_brl", point_rmse, boot_rmse),
        ("mae_gain_brl", point_mae, boot_mae)
    ]:

        for i, model in enumerate(models):

            if model in [
                REFERENCE, "two_part_constant"
            ]:
                continue

            gains = (
                draws[:, reference_index]
                - draws[:, i]
            )

            estimate = (
                point[reference_index]
                - point[i]
            )

            lower, upper = np.quantile(
                gains, [.025, .975]
            )

            if lower > 0:
                conclusion = "improvement"

            elif upper < 0:
                conclusion = "deterioration"

            else:
                conclusion = "inconclusive"

            results.append({
                "horizon": horizon,
                "model": model,
                "metric": metric,
                "estimate": estimate,
                "ci_lower": lower,
                "ci_upper": upper,
                "conclusion": conclusion,
                "test_sellers": len(y),
                "test_months": len(np.unique(months)),
                "bootstrap_iterations": N_BOOTSTRAP
            })

    return results


def outlier_sensitivity(
    horizon, y, p, models
):

    n_positive = int((y > 0).sum())

    if n_positive == 0:
        raise ValueError("No positive test GMV")

    # Actual GMV is used only for retrospective
    # sensitivity analysis, never for training.

    order = np.argsort(
        -y, kind="stable"
    )

    k = max(
        1, int(np.ceil(n_positive * .01))
    )

    full = np.ones(
        len(y), dtype=bool
    )

    without_largest = full.copy()
    without_largest[order[0]] = False

    without_top = full.copy()
    without_top[order[:k]] = False

    reference_index = models.index(REFERENCE)

    results = []

    for scenario, mask in [
        ("original", full),
        ("without_largest", without_largest),
        ("without_top_1pct_active", without_top)
    ]:

        if not mask.any():
            raise ValueError("Empty sensitivity sample")

        reference_metrics = evaluate(
            y[mask],
            p[mask, reference_index]
        )

        reference_rmse = reference_metrics["rmse"]

        for i, model in enumerate(models):

            metrics = evaluate(
                y[mask],
                p[mask, i]
            )

            skill = (
                1 - metrics["rmse"] / reference_rmse
                if reference_rmse > 0
                else np.nan
            )

            results.append({
                "horizon": horizon,
                "model": model,
                "scenario": scenario,
                "removed_sellers": int((~mask).sum()),
                "removed_gmv": y[~mask].sum(),
                "rmse_skill_score": skill,
                **metrics
            })

    return results


def subgroup_errors(df, dimension):

    rows = []

    for keys, group in df.groupby(
        ["horizon", "model", dimension]
    ):

        horizon, model, subgroup = keys

        metrics = evaluate(
            group["gmv_brl"],
            group["predicted_gmv"]
        )

        rows.append({
            "horizon": horizon,
            "model": model,
            dimension: subgroup,
            "active_sellers": int(
                (group["gmv_brl"] > 0).sum()
            ),
            "small_sample": (
                len(group) < MIN_GROUP_SIZE
            ),
            **metrics
        })

    result = pd.DataFrame(rows)

    keys = ["horizon", dimension]

    baseline = result.loc[
        result["model"] == REFERENCE,
        keys + ["rmse", "mae"]
    ].rename(columns={
        "rmse": "baseline_rmse",
        "mae": "baseline_mae"
    })

    result = result.merge(
        baseline,
        on=keys,
        validate="many_to_one"
    )

    result["rmse_gain_brl"] = (
        result["baseline_rmse"]
        - result["rmse"]
    )

    result["mae_gain_brl"] = (
        result["baseline_mae"]
        - result["mae"]
    )

    return result


def run_analysis():

    df = load_predictions()

    comparison = pd.read_csv(
        REPORTS / "gmv_two_part_comparison.csv"
    )

    rng = np.random.default_rng(SEED)

    bootstrap_rows = []
    sensitivity_rows = []

    for horizon, sample in df.groupby("horizon"):

        y, p, models, months = (
            prepare_paired_data(sample)
        )

        reference = comparison.loc[
            comparison["horizon"] == horizon
        ].set_index("model").loc[models]

        rmse = np.sqrt(
            ((p - y[:, None]) ** 2).mean(axis=0)
        )

        mae = np.abs(
            p - y[:, None]
        ).mean(axis=0)

        np.testing.assert_allclose(
            rmse,
            reference["rmse"].to_numpy(),
            atol=1e-8
        )

        np.testing.assert_allclose(
            mae,
            reference["mae"].to_numpy(),
            atol=1e-8
        )

        np.testing.assert_allclose(
            p[:, models.index("two_part_constant")],
            p[:, models.index(REFERENCE)],
            atol=1e-8
        )

        bootstrap_rows.extend(
            paired_bootstrap(
                horizon, y, p, models, months, rng
            )
        )

        sensitivity_rows.extend(
            outlier_sensitivity(
                horizon, y, p, models
            )
        )

        print(
            f"PASS: {horizon}d | "
            f"Sellers={len(y)} | "
            f"Models={len(models)}"
        )

    bootstrap = pd.DataFrame(bootstrap_rows)

    sensitivity = pd.DataFrame(
        sensitivity_rows
    )

    channels = subgroup_errors(
        df, "origin"
    )

    monthly = subgroup_errors(
        df, "test_month"
    )

    bootstrap.to_csv(
        REPORTS / "gmv_bootstrap_intervals.csv",
        index=False
    )

    sensitivity.to_csv(
        REPORTS / "gmv_outlier_sensitivity.csv",
        index=False
    )

    channels.to_csv(
        REPORTS / "gmv_errors_by_channel.csv",
        index=False
    )

    monthly.to_csv(
        REPORTS / "gmv_errors_by_cohort.csv",
        index=False
    )

    print("=" * 60)
    print("TOP MODELS BY RMSE")

    columns = [
        "model",
        "rmse",
        "rmse_skill_score",
        "aggregate_bias_pct",
        "monthly_aggregate_wape_pct"
    ]

    for horizon in [30, 90, 60]:

        sample = comparison.loc[
            comparison["horizon"] == horizon
        ].sort_values("rmse")

        print(f"\nHORIZON: {horizon} DAYS")

        print(
            sample[columns].head(5)
            .round(4).to_string(index=False)
        )

    print("=" * 60)
    print("60-DAY PAIRED BOOTSTRAP: RMSE GAIN")

    sample = bootstrap.loc[
        (bootstrap["horizon"] == PRIMARY_HORIZON)
        & (bootstrap["metric"] == "rmse_gain_brl")
    ].sort_values(
        "estimate", ascending=False
    )

    print(sample[[
        "model",
        "estimate",
        "ci_lower",
        "ci_upper",
        "conclusion"
    ]].round(4).to_string(index=False))

    print("=" * 60)
    print("60-DAY OUTLIER SENSITIVITY")

    sample = sensitivity.loc[
        sensitivity["horizon"] == PRIMARY_HORIZON
    ]

    print(sample.pivot(
        index="model",
        columns="scenario",
        values="rmse_skill_score"
    ).round(4).to_string())

    print("=" * 60)
    print("BOOTSTRAP CONCLUSIONS")

    print(
        bootstrap.groupby([
            "metric", "conclusion"
        ]).size().to_string()
    )

    print("Bootstrap iterations:", N_BOOTSTRAP)
    print("GMV PREDICTION DIAGNOSTICS COMPLETED")


if __name__ == "__main__":
    run_analysis()
