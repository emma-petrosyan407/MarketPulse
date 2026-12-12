# MarketPulse
# Conditional GMV Econometric Models

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge, GammaRegressor
from sklearn.exceptions import ConvergenceWarning

from src.gmv_baselines import (
    load_data,
    temporal_folds,
    smoothed_group_mean,
    evaluate,
    CORE_NUMERIC,
    CORE_CATEGORICAL,
    EXTENDED_CATEGORICAL
)

from src.walk_forward_validation import make_pipeline


REPORTS = Path("reports")
MIN_POSITIVE_TRAIN = 10

RIDGE_ALPHA = 5.0
GAMMA_ALPHA = 0.5


def fit_conditional_models(train, test):

    positive = train.loc[
        train["gmv_brl"] > 0
    ].copy()

    if len(positive) < MIN_POSITIVE_TRAIN:
        raise ValueError(
            "Insufficient positive training observations"
        )

    y = positive["gmv_brl"].to_numpy(dtype=float)

    scale = y.mean()

    predictions = {
        "conditional_mean": np.full(
            len(test), scale
        ),

        "conditional_channel_mean": (
            smoothed_group_mean(
                positive, test, "origin"
            )
        )
    }

    diagnostics = []

    specifications = {
        "core": CORE_CATEGORICAL,
        "extended_experimental": EXTENDED_CATEGORICAL
    }

    for name, categorical in specifications.items():

        # Regularized log-linear regression

        log_model = make_pipeline(
            CORE_NUMERIC,
            categorical,
            Ridge(alpha=RIDGE_ALPHA)
        )

        log_y = np.log(y)

        log_model.fit(positive, log_y)

        fitted_log = log_model.predict(positive)

        residuals = log_y - fitted_log

        smearing = float(
            np.mean(np.exp(residuals))
        )

        log_prediction = log_model.predict(test)

        raw_prediction = np.exp(log_prediction)

        corrected_prediction = (
            raw_prediction * smearing
        )

        predictions[
            f"log_uncorrected_{name}"
        ] = raw_prediction

        predictions[
            f"log_smearing_{name}"
        ] = corrected_prediction

        # Regularized Gamma regression with log link

        gamma_model = make_pipeline(
            CORE_NUMERIC,
            categorical,
            GammaRegressor(
                alpha=GAMMA_ALPHA,
                max_iter=3000,
                tol=1e-7
            )
        )

        with warnings.catch_warnings():

            warnings.simplefilter(
                "error", ConvergenceWarning
            )

            gamma_model.fit(
                positive,
                y / scale
            )

        gamma_prediction = (
            gamma_model.predict(test) * scale
        )

        predictions[
            f"gamma_{name}"
        ] = gamma_prediction

        diagnostics.append({
            "specification": name,
            "positive_train": len(positive),
            "positive_train_mean": scale,
            "smearing_factor": smearing,
            "log_residual_std": np.std(
                residuals, ddof=1
            ),
            "gamma_iterations": (
                gamma_model.named_steps["model"].n_iter_
            )
        })

    for name, p in predictions.items():

        if not np.isfinite(p).all():
            raise ValueError(
                f"Invalid predictions: {name}"
            )

        if (p <= 0).any():
            raise ValueError(
                f"Nonpositive predictions: {name}"
            )

    return predictions, diagnostics


def run_analysis():

    df = load_data()

    all_predictions = []
    diagnostics = []
    fold_metrics = []

    for horizon, month, train, test in temporal_folds(df):

        predictions, details = fit_conditional_models(
            train, test
        )

        positive_test = (
            test["gmv_brl"].to_numpy() > 0
        )

        for row in details:

            diagnostics.append({
                "horizon": horizon,
                "test_month": month,
                **row
            })

        for model, p in predictions.items():

            output = test[[
                "seller_id",
                "won_date",
                "origin",
                "activated",
                "gmv_brl"
            ]].copy()

            output["horizon"] = horizon
            output["test_month"] = month
            output["model"] = model
            output["predicted_conditional_gmv"] = p

            all_predictions.append(output)

            if positive_test.any():

                result = evaluate(
                    test.loc[
                        positive_test, "gmv_brl"
                    ],
                    p[positive_test]
                )

                fold_metrics.append({
                    "horizon": horizon,
                    "test_month": month,
                    "model": model,
                    **result
                })

        print(
            f"PASS: {horizon}d | {month} | "
            f"Positive Train={int(train['activated'].sum())} | "
            f"Positive Test={positive_test.sum()}"
        )

    if not all_predictions:
        raise ValueError("No predictions")

    predictions = pd.concat(
        all_predictions,
        ignore_index=True
    )

    if predictions.duplicated([
        "seller_id", "horizon", "model"
    ]).any():
        raise ValueError("Duplicate predictions")

    positive = predictions.loc[
        predictions["activated"] == 1
    ].copy()

    summary = []

    for (horizon, model), group in positive.groupby(
        ["horizon", "model"]
    ):

        summary.append({
            "horizon": horizon,
            "model": model,
            "folds": group["test_month"].nunique(),
            **evaluate(
                group["gmv_brl"],
                group["predicted_conditional_gmv"]
            )
        })

    summary = pd.DataFrame(summary)

    reference = summary.loc[
        summary["model"] == "conditional_mean",
        ["horizon", "rmse"]
    ].rename(columns={
        "rmse": "reference_rmse"
    })

    summary = summary.merge(
        reference,
        on="horizon",
        validate="many_to_one"
    )

    summary["rmse_skill_score"] = (
        1 - summary["rmse"]
        / summary["reference_rmse"].replace(0, np.nan)
    )

    predictions.to_csv(
        REPORTS / "gmv_conditional_predictions.csv",
        index=False
    )

    summary.to_csv(
        REPORTS / "gmv_econometric_comparison.csv",
        index=False
    )

    pd.DataFrame(fold_metrics).to_csv(
        REPORTS / "gmv_econometric_fold_metrics.csv",
        index=False
    )

    diagnostic_table = pd.DataFrame(diagnostics)

    diagnostic_table.to_csv(
        REPORTS / "gmv_econometric_diagnostics.csv",
        index=False
    )

    print("=" * 60)
    print("DUAN SMEARING DIAGNOSTICS")

    print(diagnostic_table[[
        "horizon",
        "test_month",
        "specification",
        "positive_train",
        "smearing_factor"
    ]].round(4).to_string(index=False))

    columns = [
        "model",
        "observations",
        "mae",
        "rmse",
        "aggregate_bias_pct"
    ]

    # Print primary research horizon last.

    for horizon in [30, 90, 60]:

        print("-" * 60)
        print(f"CONDITIONAL GMV: {horizon} DAYS")

        sample = summary.loc[
            summary["horizon"] == horizon
        ].sort_values("rmse")

        print(
            sample[columns]
            .round(2)
            .to_string(index=False)
        )

    print("=" * 60)
    print("GMV ECONOMETRIC ANALYSIS COMPLETED")


if __name__ == "__main__":
    run_analysis()
