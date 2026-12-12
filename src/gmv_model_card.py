# MarketPulse
# Commercial Intelligence Model Card
# Ranking Uncertainty and Research Documentation

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.gmv_prediction_diagnostics import load_predictions
from src.prediction_error_analysis import selection_weights


REPORTS = Path("reports")
DOCS = Path("docs")
FIGURES = REPORTS / "figures"

N_BOOTSTRAP = 3000
SEED = 42

CANDIDATES = {
    30: [
        "two_part_gamma_extended",
        "two_part_smearing_extended"
    ],
    60: [
        "two_part_gamma_extended",
        "two_part_smearing_extended",
        "two_part_smearing_core",
        "two_part_gamma_constant_p"
    ],
    90: [
        "two_part_gamma_constant_p"
    ]
}


def read_report(name):

    return pd.read_csv(REPORTS / name)


def markdown_table(df):

    def fmt(value):

        if pd.isna(value):
            return "N/A"

        if isinstance(value, (float, np.floating)):
            return f"{value:.4f}"

        return str(value).replace("|", "/")

    lines = [
        "| " + " | ".join(df.columns) + " |",
        "| " + " | ".join(
            ["---"] * len(df.columns)
        ) + " |"
    ]

    for row in df.itertuples(
        index=False, name=None
    ):

        lines.append(
            "| " + " | ".join(
                fmt(v) for v in row
            ) + " |"
        )

    return "\n".join(lines)


def calculate_ranking(blocks):

    captured = 0.0
    expected = 0.0
    total = 0.0

    for y, p in blocks:

        if len(y) == 0:
            continue

        weights = selection_weights(p, "top")

        captured += np.sum(weights * y)

        expected += (
            weights.sum() / len(y)
        ) * y.sum()

        total += y.sum()

    lift = (
        captured / expected
        if expected > 0 else np.nan
    )

    capture_pct = (
        100 * captured / total
        if total > 0 else np.nan
    )

    return lift, capture_pct


def remove_largest(blocks, fraction=None):

    records = [
        (value, block_id, position)
        for block_id, (y, _) in enumerate(blocks)
        for position, value in enumerate(y)
        if value > 0
    ]

    if not records:
        return blocks

    records.sort(
        key=lambda item: item[0],
        reverse=True
    )

    k = (
        1 if fraction is None
        else max(
            1,
            int(np.ceil(len(records) * fraction))
        )
    )

    masks = [
        np.ones(len(y), dtype=bool)
        for y, _ in blocks
    ]

    for _, block_id, position in records[:k]:

        masks[block_id][position] = False

    return [
        (y[mask], p[mask])
        for (y, p), mask in zip(blocks, masks)
        if mask.any()
    ]


def ranking_uncertainty():

    df = load_predictions()

    ranking = read_report(
        "gmv_commercial_ranking.csv"
    )

    rng = np.random.default_rng(SEED)

    rows = []

    for horizon, models in CANDIDATES.items():

        for model in models:

            sample = df.loc[
                (df["horizon"] == horizon)
                & (df["model"] == model)
            ].sort_values([
                "test_month", "seller_id"
            ])

            if sample.empty:
                raise ValueError(
                    f"Missing predictions: {model}"
                )

            blocks = [
                (
                    group["gmv_brl"].to_numpy(dtype=float),
                    group["predicted_gmv"].to_numpy(dtype=float)
                )
                for _, group in sample.groupby("test_month")
            ]

            point, capture = calculate_ranking(blocks)

            reference = ranking.loc[
                (ranking["horizon"] == horizon)
                & (ranking["model"] == model)
            ]

            if len(reference) != 1:
                raise ValueError(
                    "Invalid ranking reference"
                )

            np.testing.assert_allclose(
                point,
                reference["gmv_lift"].iloc[0],
                atol=1e-8
            )

            np.testing.assert_allclose(
                capture,
                reference["gmv_capture_pct"].iloc[0],
                atol=1e-8
            )

            draws = []

            for _ in range(N_BOOTSTRAP):

                sampled = []

                for y, p in blocks:

                    idx = rng.integers(
                        0, len(y), size=len(y)
                    )

                    sampled.append(
                        (y[idx], p[idx])
                    )

                lift, _ = calculate_ranking(sampled)

                draws.append(lift)

            draws = np.asarray(draws)

            draws = draws[np.isfinite(draws)]

            if len(draws) >= .95 * N_BOOTSTRAP:

                lower, upper = np.quantile(
                    draws, [.025, .975]
                )

            else:

                lower = upper = np.nan

            without_largest, _ = calculate_ranking(
                remove_largest(blocks)
            )

            without_top, _ = calculate_ranking(
                remove_largest(blocks, fraction=.01)
            )

            rows.append({
                "horizon": horizon,
                "model": model,
                "test_sellers": len(sample),
                "test_months": len(blocks),
                "gmv_capture_pct": capture,
                "gmv_lift": point,
                "ci_lower": lower,
                "ci_upper": upper,
                "lift_without_largest": without_largest,
                "lift_without_top_1pct": without_top,
                "valid_bootstrap_draws": len(draws)
            })

    result = pd.DataFrame(rows)

    result.to_csv(
        REPORTS / "gmv_ranking_uncertainty.csv",
        index=False
    )

    return result


def create_figures(comparison, uncertainty):

    FIGURES.mkdir(parents=True, exist_ok=True)

    # Model comparison for the primary horizon.

    sample = comparison.loc[
        comparison["horizon"] == 60
    ].sort_values("rmse_skill_score")

    fig, ax = plt.subplots(figsize=(11, 8))

    ax.barh(
        sample["model"],
        100 * sample["rmse_skill_score"]
    )

    ax.axvline(0, color="gray", linestyle="--")
    ax.axvline(2, color="gray", linestyle=":")

    ax.set_xlabel(
        "RMSE improvement over historical mean (%)"
    )

    ax.set_title(
        "MarketPulse | GMV Model Comparison | 60 Days"
    )

    ax.grid(axis="x", alpha=.2)

    fig.tight_layout()

    fig.savefig(
        FIGURES / "gmv_model_comparison_60d.png",
        dpi=200
    )

    plt.close(fig)

    # Ranking uncertainty.

    sample = uncertainty.loc[
        uncertainty["horizon"] == 60
    ].sort_values("gmv_lift").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(11, 5))

    for i, row in sample.iterrows():

        ax.plot(
            [row["ci_lower"], row["ci_upper"]],
            [i, i],
            linewidth=2
        )

        ax.scatter(row["gmv_lift"], i, s=50)

    ax.set_yticks(
        np.arange(len(sample)),
        labels=sample["model"]
    )

    ax.axvline(1, color="gray", linestyle="--")

    ax.set_xlabel("GMV Lift at 20% selection capacity")

    ax.set_title(
        "MarketPulse | Exploratory Ranking Uncertainty"
    )

    ax.grid(axis="x", alpha=.2)

    fig.tight_layout()

    fig.savefig(
        FIGURES / "gmv_ranking_uncertainty_60d.png",
        dpi=200
    )

    plt.close(fig)


def create_model_card(uncertainty):

    comparison = read_report(
        "gmv_two_part_comparison.csv"
    )

    bootstrap = read_report(
        "gmv_bootstrap_intervals.csv"
    )

    readiness = read_report(
        "gmv_model_readiness.csv"
    )

    ranking = read_report(
        "gmv_commercial_ranking.csv"
    )

    distribution = read_report(
        "gmv_distribution_summary.csv"
    )

    channels = read_report(
        "channel_gmv_bootstrap.csv"
    )

    best = comparison.sort_values(
        "rmse"
    ).groupby("horizon").head(1)

    bootstrap_summary = bootstrap.groupby(
        ["metric", "conclusion"]
    ).size().reset_index(name="comparisons")

    readiness_summary = readiness.groupby(
        ["horizon", "research_status"]
    ).size().reset_index(name="specifications")

    candidates = int(
        readiness["research_status"].eq(
            "candidate_for_independent_validation"
        ).sum()
    )

    approved = int(
        readiness["production_approved"].eq(True).sum()
    )

    rmse_improvements = int(
        (
            bootstrap["metric"].eq("rmse_gain_brl")
            & bootstrap["conclusion"].eq("improvement")
        ).sum()
    )

    sections = [
        "# MarketPulse | GMV Model Card",

        "**Version:** 1.0\n\n"
        "**Status:** Retrospective research only. "
        "Not approved for production.",

        "## 1. Business Objective",

        "Estimate observed seller commercial potential "
        "after deal closing and assess the suitability "
        "of individual and aggregate GMV predictions.",

        "## 2. Data and Target",

        "Sources: Olist E-Commerce and Marketing Funnel.\n\n"
        "Prediction time: deal closing date.\n\n"
        "Horizons: 30, 60 and 90 days.\n\n"
        "Observation cutoff: 2018-09-01.\n\n"
        "GMV represents positive item prices for orders "
        "purchased after deal closing and delivered "
        "within the observation horizon. "
        "Freight is excluded.\n\n"
        "Zero observed GMV does not establish that "
        "the seller generated no actual sales elsewhere.",

        "## 3. Commercial Data Distribution",

        markdown_table(
            distribution[[
                "cohort", "horizon", "sellers",
                "active_sellers", "zero_pct",
                "mean_gmv", "positive_skewness",
                "gini_all", "gini_active",
                "hhi", "effective_sellers",
                "top_10pct_active_share"
            ]]
        ),

        "## 4. Marketing Channel Economics",

        markdown_table(channels),

        "Channel differences are descriptive, not causal. "
        "Acquisition costs and marketplace profit "
        "are unavailable.",

        "## 5. Model Architecture",

        "The two-part model decomposes expected GMV "
        "into activation probability and expected "
        "positive GMV.\n\n"
        "`E(GMV | X) = P(GMV > 0 | X) "
        "* E(GMV | GMV > 0, X)`\n\n"
        "Benchmarks include zero, historical mean, "
        "historical median and smoothed group means.\n\n"
        "Investigated methods include logistic "
        "regression, Gamma regression, regularized "
        "log-linear regression with Duan smearing, "
        "random forest and gradient boosting.",

        "## 6. Feature Availability",

        "Core features: marketing origin and "
        "log-transformed deal duration.\n\n"
        "Extended features: business segment, "
        "business type and lead type.\n\n"
        "Point-in-time availability of extended "
        "features remains unverified. "
        "No production approval is granted.",

        "## 7. Temporal Validation",

        "Expanding-window monthly validation with "
        "matured training labels and chronological "
        "test cohorts. Preprocessing is fitted "
        "on training data only.\n\n"
        "Model specifications use fixed hyperparameters. "
        "Repeatedly examined test cohorts are not "
        "a fresh independent holdout.",

        "## 8. Predictive Performance",

        "Best point estimates by RMSE:",

        markdown_table(best[[
            "horizon", "model", "folds",
            "observations", "rmse",
            "rmse_skill_score",
            "aggregate_bias_pct"
        ]]),

        "Full model comparison:",

        markdown_table(comparison[[
            "horizon", "model", "mae", "rmse",
            "rmse_skill_score", "wape_pct",
            "aggregate_bias_pct",
            "monthly_aggregate_wape_pct"
        ]]),

        "## 9. Paired Bootstrap",

        markdown_table(bootstrap_summary),

        f"Nominal RMSE improvement intervals "
        f"excluding zero: {rmse_improvements}.\n\n"
        "Intervals are conditional on observed test "
        "cohorts and fitted predictions. "
        "No multiple-comparison adjustment was applied. "
        "Some model specifications produce identical "
        "predictions, so comparisons are not independent.",

        "## 10. Commercial Ranking",

        markdown_table(ranking[[
            "horizon", "model", "sellers",
            "selected", "gmv_capture_pct",
            "gmv_lift"
        ]]),

        "### Exploratory ranking uncertainty",

        markdown_table(uncertainty),

        "Ranking selects approximately 20% of sellers "
        "within each month, with fractional weights "
        "for tied boundary scores.\n\n"
        "Bootstrap intervals use 3000 within-cohort "
        "resamples. Candidates were chosen after "
        "examining earlier results. These intervals "
        "are exploratory and unadjusted.\n\n"
        "Sensitivity analysis removes the largest "
        "observed seller or top 1% of active sellers, "
        "then recalculates the selection capacity "
        "and random benchmark. "
        "Models are not retrained.",

        "## 11. Commercial Readiness",

        markdown_table(readiness_summary),

        f"Research candidates: {candidates}.\n\n"
        f"Production-approved specifications: {approved}.",

        "## 12. Limitations",

        "- Small training and test cohorts.\n"
        "- Zero-inflated and highly concentrated GMV.\n"
        "- Sensitivity to individual large sellers.\n"
        "- Unverified point-in-time extended features.\n"
        "- Limited independent temporal evaluation.\n"
        "- Exploratory model comparisons.\n"
        "- Incomplete observed commercial coverage.\n"
        "- No causal intervention evidence.\n"
        "- No verified acquisition costs or profit data.",

        "## 13. Business Recommendations",

        "Use historical benchmarks as scenario anchors, "
        "not as reliable operational forecasts.\n\n"
        "Individual GMV prediction and commercial "
        "ranking remain research applications.\n\n"
        "Resource allocation must use explicit cost, "
        "capacity and effectiveness assumptions. "
        "GMV must not be interpreted as marketplace "
        "revenue or profit.\n\n"
        "Ranking performance does not establish "
        "incremental GMV caused by an intervention.",

        "## 14. Further Validation",

        "Before operational use, verify point-in-time "
        "feature availability, collect fresh temporal "
        "data, define acceptance criteria, evaluate "
        "ranking and aggregate forecasts independently, "
        "and test actual intervention effectiveness.",

        "## 15. Reproducibility",

        "Run the commercial research modules in order "
        "after completing data preparation and "
        "activation-model validation:\n\n"
        "```bash\n"
        "python -m src.seller_commercial_dataset\n"
        "python -m src.gmv_distribution\n"
        "python -m src.channel_commercial_value\n"
        "python -m src.gmv_baselines\n"
        "python -m src.gmv_econometrics\n"
        "python -m src.gmv_two_part_model\n"
        "python -m src.gmv_prediction_diagnostics\n"
        "python -m src.gmv_model_readiness\n"
        "python -m src.gmv_model_card\n"
        "```\n\n"
        "Detailed outputs are stored in `reports/`."
    ]

    DOCS.mkdir(exist_ok=True)

    path = DOCS / "gmv_model_card.md"

    path.write_text(
        "\n\n".join(sections) + "\n",
        encoding="utf-8"
    )

    create_figures(comparison, uncertainty)

    return path


def main():

    uncertainty = ranking_uncertainty()

    print("=" * 65)
    print("COMMERCIAL RANKING UNCERTAINTY")

    print(uncertainty[[
        "horizon",
        "model",
        "gmv_lift",
        "ci_lower",
        "ci_upper"
    ]].round(4).to_string(index=False))

    print("-" * 65)
    print("RANKING ROBUSTNESS")

    print(uncertainty[[
        "horizon",
        "model",
        "lift_without_largest",
        "lift_without_top_1pct"
    ]].round(4).to_string(index=False))

    path = create_model_card(uncertainty)

    print("=" * 65)
    print("Model card:", path)
    print("Status: RESEARCH ONLY")
    print("GMV MODEL CARD GENERATED SUCCESSFULLY")


if __name__ == "__main__":
    main()
