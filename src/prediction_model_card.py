# MarketPulse
# Seller Activation Model Card Generator

from pathlib import Path

import numpy as np
import pandas as pd

from src.prediction_error_analysis import (
    prepare_data,
    selection_weights
)


REPORTS = Path("reports")
DOCS = Path("docs")

N_BOOTSTRAP = 3000
SEED = 42


def read_report(name):

    return pd.read_csv(REPORTS / name)


def markdown_table(df):

    def format_value(value):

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
                format_value(v) for v in row
            ) + " |"
        )

    return "\n".join(lines)


def calculate_lift(blocks, direction):

    selected_events = 0.0
    expected_events = 0.0

    for y, p in blocks:

        weights = selection_weights(
            p, direction
        )

        events = y if direction == "top" else 1 - y

        selected_events += np.sum(
            weights * events
        )

        expected_events += (
            weights.sum() * events.mean()
        )

    if expected_events <= 0:
        return np.nan

    return selected_events / expected_events


def bootstrap_lift():

    df = prepare_data()

    df = df[
        df["model"] == "extended_logistic"
    ]

    reference = read_report(
        "prediction_ranking_summary.csv"
    )

    rng = np.random.default_rng(SEED)

    results = []

    for horizon, sample in df.groupby("horizon"):

        blocks = [
            (
                group["activated"].to_numpy(),
                group["probability"].to_numpy()
            )
            for _, group in sample.groupby("test_month")
        ]

        for direction in ["top", "bottom"]:

            point = calculate_lift(
                blocks, direction
            )

            metric = (
                "activation_lift"
                if direction == "top"
                else "nonactivation_lift"
            )

            expected = reference.loc[
                (reference["horizon"] == horizon)
                & (
                    reference["model"]
                    == "extended_logistic"
                )
                & (reference["direction"] == direction),
                metric
            ].iloc[0]

            np.testing.assert_allclose(
                point, expected, atol=1e-8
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

                draws.append(
                    calculate_lift(sampled, direction)
                )

            draws = np.asarray(draws)

            draws = draws[np.isfinite(draws)]

            if len(draws) >= 0.95 * N_BOOTSTRAP:

                lower, upper = np.quantile(
                    draws, [0.025, 0.975]
                )

            else:

                lower = upper = np.nan

            results.append({
                "horizon": horizon,
                "metric": metric,
                "lift": point,
                "ci_lower": lower,
                "ci_upper": upper,
                "test_months": len(blocks),
                "test_sellers": len(sample),
                "valid_draws": len(draws)
            })

    result = pd.DataFrame(results)

    result.to_csv(
        REPORTS / "prediction_lift_intervals.csv",
        index=False
    )

    return result


def create_model_card(lift):

    comparison = read_report(
        "walk_forward_model_comparison.csv"
    )

    calibration = read_report(
        "model_calibration_summary.csv"
    )

    bootstrap = read_report(
        "prediction_bootstrap_intervals.csv"
    )

    channels = read_report(
        "prediction_errors_by_channel.csv"
    )

    cohorts = read_report(
        "prediction_errors_by_cohort.csv"
    )

    performance = comparison[[
        "horizon",
        "model",
        "folds",
        "test_sellers",
        "mean_roc_auc",
        "mean_average_precision",
        "brier_score",
        "brier_skill_score",
        "log_loss"
    ]]

    calibration = calibration[[
        "horizon",
        "model",
        "actual_rate",
        "mean_prediction",
        "calibration_bias_pp",
        "ece"
    ]]

    extended_bootstrap = bootstrap.loc[
        bootstrap["model"] == "extended_logistic",
        [
            "horizon",
            "metric",
            "estimate",
            "ci_lower",
            "ci_upper",
            "conclusion"
        ]
    ]

    channel_sample = channels.loc[
        (channels["horizon"] == 60)
        & (
            channels["model"]
            == "extended_logistic"
        ),
        [
            "origin",
            "observations",
            "actual_rate",
            "mean_prediction",
            "brier_gain",
            "small_sample"
        ]
    ]

    cohort_sample = cohorts.loc[
        cohorts["model"] == "extended_logistic",
        [
            "horizon",
            "test_month",
            "observations",
            "actual_rate",
            "mean_prediction",
            "brier_gain"
        ]
    ]

    conclusions = bootstrap.groupby(
        ["conclusion"]
    ).size().reset_index(name="comparisons")

    sections = [
        "# MarketPulse | Seller Activation Model Card",

        "**Version:** 1.0\n\n"
        "**Status:** Research only. "
        "Not approved for production.",

        "## 1. Model Overview",

        "The objective is to investigate seller "
        "activation after marketing conversion "
        "and assess whether predictive ranking "
        "can support marketplace operations.",

        "## 2. Data and Target Definition",

        "Sources: Olist E-Commerce and "
        "Olist Marketing Funnel datasets.\n\n"
        "Prediction time: deal closing date.\n\n"
        "Target: at least one positive-value item "
        "purchased after deal closing and delivered "
        "within the specified horizon.\n\n"
        "Horizons: 30, 60 and 90 days.\n\n"
        "Observation cutoff: 2018-09-01.\n\n"
        "The target represents observed activation "
        "in the available dataset, not necessarily "
        "all actual seller activity.",

        "## 3. Models and Features",

        "- Constant historical-rate baseline.\n"
        "- Core logistic regression.\n"
        "- Temporal logistic regression.\n"
        "- Extended logistic regression.\n"
        "- Random forest.\n"
        "- Gradient boosting.\n\n"
        "Core features: marketing origin and "
        "log-transformed deal duration.\n\n"
        "Temporal feature: deal cohort month.\n\n"
        "Extended features: business segment, "
        "business type and lead type.\n\n"
        "Lead behaviour profile was excluded "
        "following observed feature drift.\n\n"
        "Availability of extended features "
        "at prediction time remains unverified.",

        "## 4. Validation Methodology",

        "Expanding-window temporal validation "
        "with monthly evaluation cohorts.\n\n"
        "Training labels must mature before "
        "the evaluation period starts.\n\n"
        "Preprocessing is fitted on training data "
        "only. Hyperparameters are fixed.\n\n"
        "These experiments are retrospective "
        "and exploratory. Previously inspected "
        "data do not constitute a fresh holdout.",

        "## 5. Predictive Performance",

        markdown_table(performance),

        "## 6. Probability Calibration",

        markdown_table(calibration),

        "Calibration was evaluated without "
        "recalibrating probabilities on test data. "
        "ECE uses five equal-width bins.",

        "## 7. Bootstrap Uncertainty",

        markdown_table(conclusions),

        "Extended logistic regression:",

        markdown_table(extended_bootstrap),

        "Intervals are nominal 95% paired bootstrap "
        "intervals, conditional on observed test "
        "cohorts and fitted predictions. "
        "No multiple-comparison adjustment "
        "was applied.",

        "## 8. Operational Ranking and Lift",

        markdown_table(lift),

        "Selection capacity is fixed at 20% "
        "within each monthly cohort. "
        "Top ranking targets activation; bottom "
        "ranking targets nonactivation.\n\n"
        "Tied boundary scores receive fractional "
        "selection weights. Lift measures ranking "
        "effectiveness, not intervention impact.\n\n"
        "Lift intervals use 3000 within-cohort "
        "bootstrap draws. They do not capture "
        "future drift or model-training uncertainty.",

        "## 9. Error Analysis",

        "### Marketing channels: 60-day horizon",

        markdown_table(channel_sample),

        "Groups below 20 observations are "
        "flagged as small samples.",

        "### Monthly cohort analysis",

        markdown_table(cohort_sample),

        "## 10. Limitations and Risks",

        "- Small training samples.\n"
        "- Limited number of temporal test periods.\n"
        "- Potential feature availability leakage.\n"
        "- Historical feature and outcome drift.\n"
        "- Incomplete commercial seller coverage.\n"
        "- No fresh independent evaluation dataset.\n"
        "- Multiple exploratory comparisons.\n"
        "- No causal evidence of seller-support impact.\n"
        "- No verified production cost or profit data.",

        "## 11. Research Conclusions",

        "Extended logistic regression shows "
        "exploratory ranking potential at "
        "30- and 60-day horizons.\n\n"
        "Reliable superiority in probability "
        "forecasting has not been established.\n\n"
        "The models must not be used for automatic "
        "seller-level resource allocation or "
        "financial forecasts at this stage.",

        "## 12. Proposed Deployment Criteria",

        "Before any operational deployment:\n\n"
        "- Verify feature availability at scoring time.\n"
        "- Obtain new, representative temporal data.\n"
        "- Predefine evaluation metrics and thresholds.\n"
        "- Demonstrate stable ranking gains.\n"
        "- For probability-based decisions, demonstrate "
        "improved Brier score and adequate calibration.\n"
        "- Evaluate subgroup performance and drift.\n"
        "- Validate operational value through "
        "a controlled intervention experiment.\n"
        "- Establish monitoring and rollback procedures.",

        "## 13. Reproducibility",

        "Relevant modules:\n\n"
        "- `src/activation_horizons.py`\n"
        "- `src/walk_forward_validation.py`\n"
        "- `src/model_calibration.py`\n"
        "- `src/prediction_uncertainty.py`\n"
        "- `src/prediction_error_analysis.py`\n"
        "- `src/prediction_model_card.py`\n\n"
        "Detailed experiment outputs are stored "
        "in the `reports/` directory."
    ]

    DOCS.mkdir(exist_ok=True)

    path = DOCS / "activation_model_card.md"

    path.write_text(
        "\n\n".join(sections) + "\n",
        encoding="utf-8"
    )

    return path


def main():

    lift = bootstrap_lift()

    print("=" * 60)
    print("EXTENDED LOGISTIC: LIFT UNCERTAINTY")

    print(
        lift.round(4).to_string(index=False)
    )

    path = create_model_card(lift)

    print("-" * 60)
    print("Model card:", path)
    print("Status: RESEARCH ONLY")
    print("MODEL CARD GENERATED SUCCESSFULLY")


if __name__ == "__main__":
    main()
