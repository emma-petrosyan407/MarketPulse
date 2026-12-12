# MarketPulse
# Resource Allocation & Decision Intelligence
# Historical Parameters and Scenario Economics

from pathlib import Path
import json

import numpy as np
import pandas as pd


REPORTS = Path("reports")
CONFIG = Path("docs/decision_scenarios.json")
SOURCE = REPORTS / "seller_commercial_dataset.csv"

HORIZON = 60
CUTOFF = pd.Timestamp("2018-09-01")

MIN_GROUP_SIZE = 20
ALPHA_ACTIVATION = 20
ALPHA_GMV = 10


def load_data():

    df = pd.read_csv(
        SOURCE,
        dtype={"seller_id": str},
        parse_dates=[
            "won_date",
            "label_maturity_date"
        ]
    )

    df = df.loc[
        df["horizon_days"] == HORIZON
    ].copy()

    required = [
        "seller_id",
        "gmv_brl",
        "activated",
        "won_date",
        "label_maturity_date"
    ]

    if df.empty:
        raise ValueError("Empty commercial sample")

    if df[required].isna().any().any():
        raise ValueError("Missing required values")

    if df["seller_id"].duplicated().any():
        raise ValueError("Duplicate sellers")

    if not np.isfinite(df["gmv_brl"]).all():
        raise ValueError("Invalid GMV")

    if (df["gmv_brl"] < 0).any():
        raise ValueError("Negative GMV")

    if not df["activated"].eq(
        (df["gmv_brl"] > 0).astype(int)
    ).all():
        raise ValueError("Activation mismatch")

    expected = (
        df["won_date"]
        + pd.Timedelta(days=HORIZON)
    )

    if not expected.eq(
        df["label_maturity_date"]
    ).all():
        raise ValueError("Invalid maturity dates")

    if not expected.le(CUTOFF).all():
        raise ValueError("Incomplete observation window")

    df["origin"] = (
        df["origin"]
        .fillna("unknown")
        .astype(str)
        .str.strip()
        .str.lower()
        .replace("", "unknown")
    )

    counts = df["origin"].value_counts()

    df["decision_group"] = df["origin"].where(
        df["origin"].map(counts) >= MIN_GROUP_SIZE,
        "pooled_small_channels"
    )

    print("PASS: Commercial sample validation")
    print("Historical sellers:", len(df))

    return df


def historical_parameters(df):

    active = df.loc[df["gmv_brl"] > 0]

    if active.empty:
        raise ValueError("No active sellers")

    global_p = len(active) / len(df)
    global_mu = active["gmv_brl"].mean()

    rows = []

    for name, group in df.groupby("decision_group"):

        x = group["gmv_brl"].to_numpy(dtype=float)
        positive = x[x > 0]

        n = len(x)
        n_active = len(positive)

        total = x.sum()
        p = n_active / n

        mu = (
            positive.mean()
            if n_active else np.nan
        )

        # Separate shrinkage for the two components.

        p_smooth = (
            n_active + ALPHA_ACTIVATION * global_p
        ) / (
            n + ALPHA_ACTIVATION
        )

        mu_smooth = (
            total + ALPHA_GMV * global_mu
        ) / (
            n_active + ALPHA_GMV
        )

        empirical_mean = (
            p * mu if n_active else 0
        )

        np.testing.assert_allclose(
            empirical_mean,
            x.mean(),
            atol=1e-8
        )

        rows.append({
            "group": name,
            "historical_sellers": n,
            "historical_active": n_active,
            "activation_rate": p,
            "conditional_mean_gmv": mu,
            "conditional_median_gmv": (
                np.median(positive)
                if n_active else np.nan
            ),
            "observed_total_gmv": total,
            "observed_mean_gmv": x.mean(),
            "largest_seller_share_pct": (
                100 * x.max() / total
                if total > 0 else np.nan
            ),
            "smoothed_activation": p_smooth,
            "smoothed_conditional_gmv": mu_smooth,
            "scenario_base_gmv": p_smooth * mu_smooth
        })

    result = pd.DataFrame(rows)

    if result["historical_sellers"].sum() != len(df):
        raise ValueError("Seller reconciliation failed")

    np.testing.assert_allclose(
        result["observed_total_gmv"].sum(),
        df["gmv_brl"].sum(),
        atol=1e-8
    )

    print("PASS: Historical parameter reconciliation")

    return result


def create_default_config(parameters):

    # Illustrative assumptions, not observed business data.
    # Historical group sizes are used only as example caps.

    config = {
        "currency": "BRL",
        "horizon_days": HORIZON,
        "budget_brl": 1500.0,
        "manager_capacity": 50,
        "net_contribution_rate": 0.15,

        "scenarios": {
            "conservative": {
                "activation_delta": 0.0,
                "conditional_gmv_growth": 0.0
            },
            "base": {
                "activation_delta": 0.03,
                "conditional_gmv_growth": 0.05
            },
            "optimistic": {
                "activation_delta": 0.06,
                "conditional_gmv_growth": 0.10
            }
        },

        "groups": {
            row.group: {
                "support_cost_brl": 15.0,
                "eligible_sellers": int(
                    row.historical_sellers
                )
            }
            for row in parameters.itertuples(
                index=False
            )
        }
    }

    CONFIG.parent.mkdir(
        parents=True, exist_ok=True
    )

    if not CONFIG.exists():

        CONFIG.write_text(
            json.dumps(config, indent=4),
            encoding="utf-8"
        )

        print("Scenario configuration created")

    else:

        print("Existing scenario configuration retained")

    return json.loads(
        CONFIG.read_text(encoding="utf-8")
    )


def validate_config(config, parameters):

    def numeric(value, name, lower, upper=np.inf):

        if isinstance(value, bool):
            raise ValueError(f"Invalid parameter: {name}")

        if not isinstance(value, (int, float)):
            raise ValueError(f"Invalid parameter: {name}")

        if not np.isfinite(value):
            raise ValueError(f"Invalid parameter: {name}")

        if not lower <= value <= upper:
            raise ValueError(f"Out of range: {name}")

    def nonnegative_integer(value, name):

        numeric(value, name, 0)

        if int(value) != value:
            raise ValueError(f"Expected integer: {name}")

    if config["currency"] != "BRL":
        raise ValueError("Unexpected currency")

    if config["horizon_days"] != HORIZON:
        raise ValueError("Unexpected scenario horizon")

    numeric(config["budget_brl"], "budget", 0)

    nonnegative_integer(
        config["manager_capacity"],
        "manager capacity"
    )

    numeric(
        config["net_contribution_rate"],
        "contribution rate", 0, 1
    )

    if set(config["groups"]) != set(parameters["group"]):
        raise ValueError("Scenario group coverage mismatch")

    for name, group in config["groups"].items():

        numeric(
            group["support_cost_brl"],
            f"{name}: support cost", 0
        )

        nonnegative_integer(
            group["eligible_sellers"],
            f"{name}: eligible sellers"
        )

    if set(config["scenarios"]) != {
        "conservative", "base", "optimistic"
    }:
        raise ValueError("Unexpected scenario names")

    for name, scenario in config["scenarios"].items():

        numeric(
            scenario["activation_delta"],
            f"{name}: activation effect", -1, 1
        )

        numeric(
            scenario["conditional_gmv_growth"],
            f"{name}: GMV growth", -1
        )

    print("PASS: Scenario configuration validation")


def scenario_economics(parameters, config):

    rows = []

    rate = config["net_contribution_rate"]

    for row in parameters.itertuples(index=False):

        assumptions = config["groups"][row.group]

        cost = assumptions["support_cost_brl"]
        capacity = assumptions["eligible_sellers"]

        p = row.smoothed_activation
        mu = row.smoothed_conditional_gmv

        base_gmv = p * mu

        for name, scenario in config["scenarios"].items():

            p_supported = np.clip(
                p + scenario["activation_delta"],
                0, 1
            )

            mu_supported = mu * (
                1 + scenario["conditional_gmv_growth"]
            )

            supported_gmv = (
                p_supported * mu_supported
            )

            incremental_gmv = (
                supported_gmv - base_gmv
            )

            incremental_contribution = (
                incremental_gmv * rate - cost
            )

            break_even_cost = (
                incremental_gmv * rate
            )

            rows.append({
                "scenario": name,
                "group": row.group,
                "horizon_days": HORIZON,
                "eligible_sellers": capacity,
                "support_cost_brl": cost,
                "baseline_activation": p,
                "supported_activation": p_supported,
                "baseline_gmv_brl": base_gmv,
                "supported_gmv_brl": supported_gmv,
                "incremental_gmv_brl": incremental_gmv,
                "incremental_contribution_brl":
                    incremental_contribution,
                "break_even_cost_brl": break_even_cost,
                "net_contribution_rate": rate
            })

    result = pd.DataFrame(rows)

    if not result[
        "supported_activation"
    ].between(0, 1).all():
        raise ValueError("Invalid activation probability")

    if not np.isfinite(
        result.select_dtypes(include="number")
    ).all().all():
        raise ValueError("Invalid scenario economics")

    np.testing.assert_allclose(
        result["incremental_contribution_brl"],
        result["incremental_gmv_brl"] * rate
        - result["support_cost_brl"],
        atol=1e-8
    )

    print("PASS: Scenario economics reconciliation")

    return result


def main():

    df = load_data()

    parameters = historical_parameters(df)

    config = create_default_config(parameters)

    validate_config(config, parameters)

    scenarios = scenario_economics(
        parameters, config
    )

    REPORTS.mkdir(exist_ok=True)

    parameters.to_csv(
        REPORTS / "decision_channel_parameters.csv",
        index=False
    )

    scenarios.to_csv(
        REPORTS / "decision_scenario_parameters.csv",
        index=False
    )

    mapping = df[[
        "origin", "decision_group"
    ]].drop_duplicates().sort_values("origin")

    mapping.to_csv(
        REPORTS / "decision_group_mapping.csv",
        index=False
    )

    print("=" * 65)
    print("HISTORICAL DECISION PARAMETERS")

    print(parameters[[
        "group",
        "historical_sellers",
        "smoothed_activation",
        "smoothed_conditional_gmv",
        "scenario_base_gmv"
    ]].round(3).to_string(index=False))

    print("-" * 65)
    print("BASE SCENARIO: UNIT ECONOMICS")

    base = scenarios.loc[
        scenarios["scenario"] == "base"
    ]

    print(base[[
        "group",
        "incremental_gmv_brl",
        "incremental_contribution_brl",
        "break_even_cost_brl"
    ]].sort_values(
        "incremental_contribution_brl",
        ascending=False
    ).round(2).to_string(index=False))

    print("-" * 65)
    print("SCENARIO SUMMARY")

    summary = scenarios.groupby("scenario").agg(
        groups=("group", "size"),
        profitable_groups=(
            "incremental_contribution_brl",
            lambda x: int((x > 0).sum())
        ),
        max_unit_contribution=(
            "incremental_contribution_brl", "max"
        )
    )

    print(summary.round(2).to_string())

    print("-" * 65)
    print("Budget:", config["budget_brl"], "BRL")
    print("Manager capacity:", config["manager_capacity"])
    print("Configuration:", CONFIG)
    print("ASSUMPTIONS ARE ILLUSTRATIVE")
    print("DECISION PARAMETERS COMPLETED")


if __name__ == "__main__":
    main()
