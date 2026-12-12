# MarketPulse
# Direct vs Two-Part GMV Prediction

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from src.gmv_baselines import (
    load_data,
    temporal_folds,
    baseline_predictions,
    evaluate,
    CORE_NUMERIC,
    CORE_CATEGORICAL
)

from src.walk_forward_validation import make_pipeline


REPORTS = Path("reports")
SEED = 42


def read_report(name):

    return pd.read_csv(
        REPORTS / name,
        dtype={
            "seller_id": str,
            "test_month": str
        }
    )


def aligned_prediction(
    source,
    model,
    horizon,
    month,
    test,
    value_column
):

    sample = source.loc[
        (source["model"] == model)
        & (source["horizon"] == horizon)
        & (source["test_month"] == month)
    ].copy()

    if sample["seller_id"].duplicated().any():
        raise ValueError(
            f"Duplicate predictions: {model}"
        )

    if set(sample["seller_id"]) != set(test["seller_id"]):
        raise ValueError(
            f"Seller coverage mismatch: {model}"
        )

    sample = sample.set_index(
        "seller_id"
    ).loc[test["seller_id"]]

    np.testing.assert_array_equal(
        sample["activated"].to_numpy(),
        test["activated"].to_numpy()
    )

    if "gmv_brl" in sample.columns:

        np.testing.assert_allclose(
            sample["gmv_brl"].to_numpy(),
            test["gmv_brl"].to_numpy(),
            atol=1e-8
        )

    np.testing.assert_array_equal(
        pd.to_datetime(
            sample["won_date"]
        ).to_numpy(),
        test["won_date"].to_numpy()
    )

    p = sample[value_column].to_numpy(dtype=float)

    if not np.isfinite(p).all():
        raise ValueError(
            f"Invalid predictions: {model}"
        )

    if (p < 0).any():
        raise ValueError(
            f"Negative predictions: {model}"
        )

    return p


def nonlinear_models(conditional=False):

    min_leaf = 5 if conditional else 10

    return {
        "random_forest": make_pipeline(
            CORE_NUMERIC,
            CORE_CATEGORICAL,
            RandomForestRegressor(
                n_estimators=200,
                max_depth=3,
                min_samples_leaf=min_leaf,
                random_state=SEED,
                n_jobs=-1
            )
        ),

        "gradient_boosting": make_pipeline(
            CORE_NUMERIC,
            CORE_CATEGORICAL,
            GradientBoostingRegressor(
                n_estimators=50,
                learning_rate=0.05,
                max_depth=2,
                min_samples_leaf=min_leaf,
                loss="squared_error",
                random_state=SEED
            )
        )
    }


def fit_nonlinear(train, test, conditional=False):

    sample = train.copy()

    if conditional:

        sample = sample.loc[
            sample["gmv_brl"] > 0
        ].copy()

        if len(sample) < 10:
            raise ValueError(
                "Insufficient positive training data"
            )

    y = sample["gmv_brl"].to_numpy(dtype=float)

    predictions = {}

    for name, model in nonlinear_models(
        conditional
    ).items():

        model.fit(sample, y)

        raw = model.predict(test)

        if not np.isfinite(raw).all():
            raise ValueError(
                f"Invalid nonlinear predictions: {name}"
            )

        # GMV cannot be negative.
        predictions[name] = np.maximum(raw, 0)

    return predictions


def build_predictions(
    train, test, horizon, month,
    activation_source, conditional_source
):

    baseline = baseline_predictions(train, test)

    direct = fit_nonlinear(
        train, test, conditional=False
    )

    nonlinear_conditional = fit_nonlinear(
        train, test, conditional=True
    )

    probabilities = {}

    for model in [
        "naive_baseline",
        "core_logistic",
        "extended_logistic"
    ]:

        probabilities[model] = aligned_prediction(
            activation_source,
            model,
            horizon,
            month,
            test,
            "probability"
        )

        if not (
            (probabilities[model] >= 0)
            & (probabilities[model] <= 1)
        ).all():
            raise ValueError(
                "Invalid activation probability"
            )

    np.testing.assert_allclose(
        probabilities["naive_baseline"],
        train["activated"].mean(),
        atol=1e-8
    )

    conditional = {}

    for model in [
        "conditional_mean",
        "conditional_channel_mean",
        "gamma_core",
        "gamma_extended_experimental",
        "log_smearing_core",
        "log_smearing_extended_experimental"
    ]:

        conditional[model] = aligned_prediction(
            conditional_source,
            model,
            horizon,
            month,
            test,
            "predicted_conditional_gmv"
        )

    conditional.update(
        nonlinear_conditional
    )

    # Fixed experimental specifications.

    combinations = {
        "two_part_constant": (
            "naive_baseline",
            "conditional_mean"
        ),

        "two_part_channel": (
            "naive_baseline",
            "conditional_channel_mean"
        ),

        "two_part_gamma_constant_p": (
            "naive_baseline",
            "gamma_core"
        ),

        "two_part_gamma_core": (
            "core_logistic",
            "gamma_core"
        ),

        "two_part_smearing_core": (
            "core_logistic",
            "log_smearing_core"
        ),

        "two_part_gamma_extended": (
            "extended_logistic",
            "gamma_extended_experimental"
        ),

        "two_part_smearing_extended": (
            "extended_logistic",
            "log_smearing_extended_experimental"
        ),

        "two_part_random_forest": (
            "naive_baseline",
            "random_forest"
        ),

        "two_part_gradient_boosting": (
            "naive_baseline",
            "gradient_boosting"
        )
    }

    result = {
        name: (p, None, None)
        for name, p in baseline.items()
    }

    for name, p in direct.items():

        result[f"direct_{name}"] = (
            p, None, None
        )

    for name, (prob_model, gmv_model) in combinations.items():

        p = probabilities[prob_model]
        mu = conditional[gmv_model]

        result[name] = (
            p * mu,
            p,
            mu
        )

    # Constant two-part model must equal
    # historical unconditional mean.

    np.testing.assert_allclose(
        result["two_part_constant"][0],
        baseline["historical_mean"],
        atol=1e-8
    )

    return result, conditional


def summarize_predictions(predictions):

    rows = []

    for (horizon, model), group in predictions.groupby(
        ["horizon", "model"]
    ):

        actual = group["gmv_brl"].to_numpy()
        predicted = group["predicted_gmv"].to_numpy()

        monthly = group.groupby(
            "test_month"
        )[["gmv_brl", "predicted_gmv"]].sum()

        monthly_error = (
            monthly["predicted_gmv"]
            - monthly["gmv_brl"]
        )

        total = monthly["gmv_brl"].sum()

        rows.append({
            "horizon": horizon,
            "model": model,
            "folds": len(monthly),
            **evaluate(actual, predicted),

            "monthly_mae_brl": (
                monthly_error.abs().mean()
            ),

            "monthly_aggregate_wape_pct": (
                100 * monthly_error.abs().sum()
                / total
                if total > 0 else np.nan
            )
        })

    result = pd.DataFrame(rows)

    reference = result.loc[
        result["model"] == "historical_mean",
        ["horizon", "rmse"]
    ].rename(columns={
        "rmse": "reference_rmse"
    })

    result = result.merge(
        reference,
        on="horizon",
        validate="many_to_one"
    )

    result["rmse_skill_score"] = (
        1 - result["rmse"]
        / result["reference_rmse"].replace(0, np.nan)
    )

    return result


def run_analysis():

    df = load_data()

    activation_source = read_report(
        "walk_forward_predictions.csv"
    )

    conditional_source = read_report(
        "gmv_conditional_predictions.csv"
    )

    previous_baselines = read_report(
        "gmv_baseline_predictions.csv"
    )

    prediction_rows = []
    conditional_rows = []
    fold_metrics = []

    for horizon, month, train, test in temporal_folds(df):

        result, conditional = build_predictions(
            train,
            test,
            horizon,
            month,
            activation_source,
            conditional_source
        )

        actual = test["gmv_brl"].to_numpy()

        # Reconcile all previously calculated baselines.

        for name in baseline_predictions(train, test):

            previous = aligned_prediction(
                previous_baselines,
                name,
                horizon,
                month,
                test,
                "predicted_gmv"
            )

            np.testing.assert_allclose(
                result[name][0],
                previous,
                atol=1e-8
            )

        for model, (p, prob, mu) in result.items():

            metrics = evaluate(actual, p)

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
            output["predicted_gmv"] = p

            output["activation_probability"] = (
                prob if prob is not None else np.nan
            )

            output["conditional_gmv"] = (
                mu if mu is not None else np.nan
            )

            prediction_rows.append(output)

            fold_metrics.append({
                "horizon": horizon,
                "test_month": month,
                "model": model,
                **metrics
            })

        positive_test = actual > 0

        for name, p in conditional.items():

            if positive_test.any():

                conditional_rows.append({
                    "horizon": horizon,
                    "test_month": month,
                    "model": name,
                    **evaluate(
                        actual[positive_test],
                        p[positive_test]
                    )
                })

        print(
            f"PASS: {horizon}d | {month} | "
            f"Models={len(result)} | "
            f"Test={len(test)}"
        )

    if not prediction_rows:
        raise ValueError("No validation predictions")

    predictions = pd.concat(
        prediction_rows,
        ignore_index=True
    )

    if predictions.duplicated([
        "seller_id", "horizon", "model"
    ]).any():
        raise ValueError("Duplicate predictions")

    summary = summarize_predictions(
        predictions
    )

    predictions.to_csv(
        REPORTS / "gmv_two_part_predictions.csv",
        index=False
    )

    pd.DataFrame(fold_metrics).to_csv(
        REPORTS / "gmv_two_part_fold_metrics.csv",
        index=False
    )

    pd.DataFrame(conditional_rows).to_csv(
        REPORTS / "gmv_conditional_extended_metrics.csv",
        index=False
    )

    summary.to_csv(
        REPORTS / "gmv_two_part_comparison.csv",
        index=False
    )

    print("=" * 60)
    print("PASS: Previous baseline reconciliation")
    print("PASS: Two-part mathematical identity")

    columns = [
        "model",
        "rmse",
        "rmse_skill_score",
        "aggregate_bias_pct"
    ]

    for horizon in [30, 90, 60]:

        sample = summary.loc[
            summary["horizon"] == horizon
        ].sort_values("rmse")

        print("-" * 60)
        print(f"GMV MODEL COMPARISON: {horizon} DAYS")

        print(
            sample[columns]
            .round(4)
            .to_string(index=False)
        )

    print("=" * 60)
    print("Models per horizon:", summary.groupby(
        "horizon"
    )["model"].nunique().to_dict())

    print("GMV TWO-PART ANALYSIS COMPLETED")


if __name__ == "__main__":
    run_analysis()
