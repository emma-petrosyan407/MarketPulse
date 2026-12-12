# MarketPulse
# Paired Bootstrap of Predictive Performance

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import rankdata

from src.model_calibration import load_predictions


REPORTS = Path("reports")
N_BOOTSTRAP = 3000
SEED = 42

METRICS = [
    "brier_gain",
    "auc_gain",
    "logloss_gain"
]


def prepare_blocks(df):

    wide = df.pivot(
        index=[
            "test_month",
            "seller_id",
            "activated"
        ],
        columns="model",
        values="probability"
    ).reset_index()

    models = ["naive_baseline"] + sorted(
        set(df["model"]) - {"naive_baseline"}
    )

    if wide[models].isna().any().any():
        raise ValueError("Incomplete paired predictions")

    blocks = []

    for month, group in wide.groupby("test_month"):

        y = group["activated"].to_numpy(dtype=int)

        p = group[models].to_numpy(dtype=float)

        blocks.append({
            "month": month,
            "y": y,
            "p": p,
            "auc_eligible": len(np.unique(y)) == 2
        })

    return models, blocks


def calculate_metrics(blocks):

    brier_parts = []
    logloss_parts = []
    auc_parts = []

    auc_complete = True

    for block in blocks:

        y = block["y"]
        p = block["p"]

        brier_parts.append(
            (p - y[:, None]) ** 2
        )

        eps = np.finfo(float).eps

        clipped = np.clip(
            p, eps, 1 - eps
        )

        logloss_parts.append(
            -y[:, None] * np.log(clipped)
            - (1 - y[:, None]) * np.log1p(-clipped)
        )

        if block["auc_eligible"]:

            n_pos = int(y.sum())
            n_neg = len(y) - n_pos

            if min(n_pos, n_neg) == 0:

                auc_complete = False

            else:

                ranks = rankdata(
                    p,
                    axis=0,
                    method="average"
                )

                auc = (
                    ranks[y == 1].sum(axis=0)
                    - n_pos * (n_pos + 1) / 2
                ) / (n_pos * n_neg)

                auc_parts.append(auc)

    brier = np.concatenate(
        brier_parts, axis=0
    ).mean(axis=0)

    logloss = np.concatenate(
        logloss_parts, axis=0
    ).mean(axis=0)

    if auc_complete and auc_parts:

        auc = np.mean(
            auc_parts, axis=0
        )

    else:

        auc = np.full(
            len(brier), np.nan
        )

    return np.stack([
        brier[0] - brier,
        auc - auc[0],
        logloss[0] - logloss
    ])


def bootstrap(blocks, rng):

    draws = []

    for _ in range(N_BOOTSTRAP):

        sampled = []

        for block in blocks:

            n = len(block["y"])

            indices = rng.integers(
                0, n, size=n
            )

            sampled.append({
                "month": block["month"],
                "y": block["y"][indices],
                "p": block["p"][indices],
                "auc_eligible": block["auc_eligible"]
            })

        draws.append(
            calculate_metrics(sampled)
        )

    return np.stack(draws)


def validate_point_estimates(
    horizon, models, point
):

    source = pd.read_csv(
        REPORTS / "walk_forward_model_comparison.csv"
    )

    source = source[
        source["horizon"] == horizon
    ].set_index("model").loc[models]

    expected = np.stack([
        source["brier_score"].iloc[0]
        - source["brier_score"].to_numpy(),

        source["mean_roc_auc"].to_numpy()
        - source["mean_roc_auc"].iloc[0],

        source["log_loss"].iloc[0]
        - source["log_loss"].to_numpy()
    ])

    np.testing.assert_allclose(
        point,
        expected,
        atol=1e-8,
        equal_nan=True
    )


def run_analysis():

    df = load_predictions()

    rng = np.random.default_rng(SEED)

    results = []

    for horizon, sample in df.groupby("horizon"):

        models, blocks = prepare_blocks(sample)

        point = calculate_metrics(blocks)

        validate_point_estimates(
            horizon, models, point
        )

        draws = bootstrap(blocks, rng)

        for metric_i, metric in enumerate(METRICS):

            for model_i, model in enumerate(models):

                if model == "naive_baseline":
                    continue

                values = draws[
                    :, metric_i, model_i
                ]

                values = values[
                    np.isfinite(values)
                ]

                estimate = point[
                    metric_i, model_i
                ]

                if (
                    len(values) < 0.95 * N_BOOTSTRAP
                    or not np.isfinite(estimate)
                ):

                    lower = np.nan
                    upper = np.nan
                    conclusion = "insufficient_draws"

                else:

                    lower, upper = np.quantile(
                        values, [0.025, 0.975]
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
                    "valid_draws": len(values),
                    "test_months": len(blocks),
                    "test_sellers": sum(
                        len(b["y"]) for b in blocks
                    ),
                    "conclusion": conclusion
                })

        print(
            f"PASS: {horizon} days | "
            f"{N_BOOTSTRAP} bootstrap draws"
        )

    results = pd.DataFrame(results)

    results.to_csv(
        REPORTS / "prediction_bootstrap_intervals.csv",
        index=False
    )

    print("=" * 50)
    print("PAIRED BOOTSTRAP RESULTS")

    columns = [
        "horizon",
        "model",
        "estimate",
        "ci_lower",
        "ci_upper"
    ]

    for metric in METRICS:

        print("-" * 50)
        print(metric.upper())

        sample = results[
            results["metric"] == metric
        ]

        print(
            sample[columns]
            .round(4)
            .to_string(index=False)
        )

    print("=" * 50)
    print("PREDICTION UNCERTAINTY ANALYSIS COMPLETED")


if __name__ == "__main__":
    run_analysis()
