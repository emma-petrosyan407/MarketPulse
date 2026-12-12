# MarketPulse
# Regional Econometric Intelligence

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from scipy.stats import pearsonr, spearmanr
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import (
    variance_inflation_factor
)


REPORTS = Path("reports")
SOURCE = REPORTS / "regional_performance_2017.csv"


def prepare_data():

    df = pd.read_csv(SOURCE)

    if len(df) != 27:
        raise ValueError("Unexpected regional coverage")

    if df["state"].duplicated().any():
        raise ValueError("Duplicate regions")

    if set(df["year"]) != {2017}:
        raise ValueError("Unexpected observation year")

    columns = [
        "population",
        "orders",
        "active_sellers",
        "gdp_per_capita_brl",
        "late_delivery_pct"
    ]

    for col in columns:
        df[col] = pd.to_numeric(
            df[col], errors="raise"
        )

    required = columns[:-1]

    if not np.isfinite(df[required]).all().all():
        raise ValueError("Invalid economic indicators")

    if (df["population"] <= 0).any():
        raise ValueError("Invalid population")

    if (df["gdp_per_capita_brl"] <= 0).any():
        raise ValueError("Invalid GDP")

    if (df[["orders", "active_sellers"]] < 0).any().any():
        raise ValueError("Negative commercial indicators")

    valid_late = df["late_delivery_pct"].dropna()

    if not valid_late.between(0, 100).all():
        raise ValueError("Invalid delivery rates")

    df["orders_rate"] = (
        100000 * df["orders"] / df["population"]
    )

    df["seller_rate"] = (
        100000 * df["active_sellers"] / df["population"]
    )

    df["log_orders_rate"] = np.log1p(
        df["orders_rate"]
    )

    df["log_seller_rate"] = np.log1p(
        df["seller_rate"]
    )

    df["log_gdp_pc"] = np.log(
        df["gdp_per_capita_brl"]
    )

    df["log_population"] = np.log(
        df["population"]
    )

    df["log_orders"] = np.log1p(
        df["orders"]
    )

    return df


def correlation_analysis(df):

    results = []

    for variable in [
        "gdp_per_capita_brl",
        "seller_rate",
        "late_delivery_pct"
    ]:

        sample = df[
            ["orders_rate", variable]
        ].dropna()

        x = sample["orders_rate"]
        y = sample[variable]

        if len(sample) < 3 or min(
            x.nunique(), y.nunique()
        ) < 2:
            raise ValueError("Insufficient variation")

        pearson, pearson_p = pearsonr(x, y)

        spearman, spearman_p = spearmanr(x, y)

        results.append({
            "variable": variable,
            "observations": len(sample),
            "pearson": float(pearson),
            "pearson_p": float(pearson_p),
            "spearman": float(spearman),
            "spearman_p": float(spearman_p)
        })

    result = pd.DataFrame(results)

    for method in ["pearson", "spearman"]:

        result[f"{method}_p_holm"] = multipletests(
            result[f"{method}_p"],
            method="holm"
        )[1]

    return result


def estimate_model(data, formula, name):

    model = smf.ols(
        formula=formula,
        data=data,
        missing="raise"
    ).fit(
        cov_type="HC3",
        use_t=True
    )

    if np.linalg.matrix_rank(
        model.model.exog
    ) != len(model.params):
        raise ValueError("Rank-deficient model")

    if not np.isfinite(model.bse).all():
        raise ValueError("Invalid standard errors")

    ci = model.conf_int()

    coefficients = pd.DataFrame({
        "model": name,
        "variable": model.params.index,
        "coefficient": model.params.values,
        "std_error": model.bse.values,
        "p_value": model.pvalues.values,
        "ci_lower": ci[0].values,
        "ci_upper": ci[1].values
    })

    summary = {
        "observations": int(model.nobs),
        "r_squared": float(model.rsquared),
        "adjusted_r_squared": float(model.rsquared_adj),
        "aic": float(model.aic),
        "f_pvalue": float(model.f_pvalue)
    }

    return model, coefficients, summary


def run_analysis():

    df = prepare_data()

    correlations = correlation_analysis(df)

    sample = df.dropna(
        subset=["late_delivery_pct"]
    ).copy()

    if len(sample) < 20:
        raise ValueError("Insufficient regional sample")

    formula = (
        "log_orders_rate ~ "
        "log_gdp_pc + log_seller_rate "
        "+ late_delivery_pct"
    )

    specifications = [
        (
            "gdp_only",
            sample,
            "log_orders_rate ~ log_gdp_pc"
        ),
        (
            "full_model",
            sample,
            formula
        ),
        (
            "without_sp",
            sample[sample["state"] != "SP"],
            formula
        ),
        (
            "population_control",
            sample,
            "log_orders ~ log_population "
            "+ log_gdp_pc + log_seller_rate "
            "+ late_delivery_pct"
        )
    ]

    coefficients = []
    summaries = {}
    text_summaries = []

    for name, data, spec in specifications:

        model, coef, summary = estimate_model(
            data, spec, name
        )

        coefficients.append(coef)
        summaries[name] = summary

        text_summaries.append(
            f"\n{name}\n{model.summary().as_text()}\n"
        )

        if name == "full_model":

            influence = model.get_influence()

            diagnostics = pd.DataFrame({
                "state": data["state"].to_numpy(),
                "cooks_distance": influence.cooks_distance[0],
                "leverage": influence.hat_matrix_diag
            })

            diagnostics.to_csv(
                REPORTS / "regional_influence.csv",
                index=False
            )

            vif = {}

            for i, variable in enumerate(
                model.model.exog_names
            ):

                if variable == "Intercept":
                    continue

                vif[variable] = float(
                    variance_inflation_factor(
                        model.model.exog, i
                    )
                )

    correlations.to_csv(
        REPORTS / "regional_correlations.csv",
        index=False
    )

    all_coefficients = pd.concat(
        coefficients, ignore_index=True
    )

    all_coefficients.to_csv(
        REPORTS / "regional_regression_coefficients.csv",
        index=False
    )

    report = {
        "year": 2017,
        "total_regions": int(len(df)),
        "regression_sample": int(len(sample)),
        "excluded_regions": sorted(
            set(df["state"]) - set(sample["state"])
        ),
        "standard_errors": "HC3",
        "models": summaries,
        "vif": vif
    }

    with open(
        REPORTS / "regional_econometrics.json",
        "w", encoding="utf-8"
    ) as f:

        json.dump(report, f, indent=4, allow_nan=False)

    with open(
        REPORTS / "regional_regression_summary.txt",
        "w", encoding="utf-8"
    ) as f:

        f.write("\n".join(text_summaries))

    print("=" * 50)
    print("REGIONAL CORRELATION ANALYSIS")

    print(correlations.round(4).to_string(index=False))

    print("-" * 50)
    print("MODEL COMPARISON")

    print(
        pd.DataFrame(summaries).T
        .round(4).to_string()
    )

    print("-" * 50)
    print("FULL MODEL COEFFICIENTS")

    print(
        all_coefficients[
            all_coefficients["model"] == "full_model"
        ].round(4).to_string(index=False)
    )

    print("-" * 50)
    print("VIF:", vif)
    print("REGIONAL ECONOMETRICS COMPLETED")


if __name__ == "__main__":
    run_analysis()
