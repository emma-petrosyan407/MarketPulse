# MarketPulse
# Resource Allocation and Decision Intelligence
# Strategy Benchmarking, LP and MILP

from pathlib import Path
from copy import deepcopy
import json

import numpy as np
import pandas as pd

from scipy.optimize import (
    linprog,
    milp,
    Bounds,
    LinearConstraint
)

from src.decision_parameters import (
    load_data,
    historical_parameters,
    validate_config,
    scenario_economics
)


REPORTS = Path("reports")
CONFIG = Path("docs/decision_scenarios.json")

TOL = 1e-6


def scenario_arrays(economics, scenario):

    sample = economics.loc[
        economics["scenario"] == scenario
    ].sort_values("group").reset_index(drop=True)

    if sample.empty:
        raise ValueError("Empty economic scenario")

    if sample["group"].duplicated().any():
        raise ValueError("Duplicate groups")

    return {
        "groups": sample["group"].to_numpy(),

        "cost": sample[
            "support_cost_brl"
        ].to_numpy(dtype=float),

        "cap": sample[
            "eligible_sellers"
        ].to_numpy(dtype=int),

        "activation": (
            sample["supported_activation"]
            - sample["baseline_activation"]
        ).to_numpy(dtype=float),

        "gmv": sample[
            "incremental_gmv_brl"
        ].to_numpy(dtype=float),

        "contribution": sample[
            "incremental_contribution_brl"
        ].to_numpy(dtype=float)
    }


def validate_allocation(x, data, config, integer=True):

    x = np.asarray(x, dtype=float)

    if x.shape != data["cost"].shape:
        raise ValueError("Allocation shape mismatch")

    if not np.isfinite(x).all():
        raise ValueError("Invalid allocation")

    if (x < -TOL).any():
        raise ValueError("Negative allocation")

    if (x > data["cap"] + TOL).any():
        raise ValueError("Group capacity exceeded")

    if x @ data["cost"] > config["budget_brl"] + TOL:
        raise ValueError("Budget exceeded")

    if x.sum() > config["manager_capacity"] + TOL:
        raise ValueError("Manager capacity exceeded")

    if integer:

        np.testing.assert_allclose(
            x, np.rint(x),
            atol=TOL, rtol=0
        )


def heuristic_allocation(data, config, strategy):

    costs = data["cost"]
    caps = data["cap"]

    x = np.zeros(len(costs), dtype=int)

    remaining_budget = float(
        config["budget_brl"]
    )

    capacity = int(
        config["manager_capacity"]
    )

    if strategy == "no_support":
        return x

    for _ in range(capacity):

        feasible = (
            (x < caps)
            & (costs <= remaining_budget + TOL)
        )

        if strategy == "equal_allocation":

            score = -x.astype(float)

        elif strategy == "proportional_allocation":

            score = -(x + 1) / np.maximum(caps, 1)

        elif strategy == "activation_priority":

            score = data["activation"]

            feasible &= score > 0

        elif strategy == "gmv_priority":

            score = data["gmv"]

            feasible &= score > 0

        elif strategy == "financial_priority":

            score = data["contribution"]

            feasible &= score > 0

        else:

            raise ValueError(
                f"Unknown strategy: {strategy}"
            )

        if not feasible.any():
            break

        masked_score = np.where(
            feasible, score, -np.inf
        )

        i = int(np.argmax(masked_score))

        x[i] += 1

        remaining_budget -= costs[i]

    validate_allocation(
        x, data, config, integer=True
    )

    return x


def solve_optimization(data, config, objective, integer):

    score = data[objective]

    costs = data["cost"]
    caps = data["cap"]

    n = len(score)

    A = np.vstack([
        costs,
        np.ones(n)
    ])

    b = np.array([
        config["budget_brl"],
        config["manager_capacity"]
    ], dtype=float)

    if integer:

        result = milp(
            c=-score,
            integrality=np.ones(n, dtype=int),

            bounds=Bounds(
                np.zeros(n),
                caps
            ),

            constraints=LinearConstraint(
                A, -np.inf, b
            ),

            options={
                "mip_rel_gap": 0.0
            }
        )

    else:

        result = linprog(
            c=-score,

            A_ub=A,
            b_ub=b,

            bounds=list(zip(
                np.zeros(n),
                caps
            )),

            method="highs"
        )

    if not result.success:

        raise RuntimeError(
            f"Optimization failed: {result.message}"
        )

    x = result.x.copy()

    if integer:

        np.testing.assert_allclose(
            x, np.rint(x),
            atol=TOL, rtol=0
        )

        x = np.rint(x).astype(int)

    # Avoid unnecessary expenditure on
    # zero-value activities.

    x[score == 0] = 0

    validate_allocation(
        x, data, config, integer=integer
    )

    np.testing.assert_allclose(
        x @ score,
        -result.fun,
        atol=1e-5,
        rtol=1e-7
    )

    if x @ score < -TOL:
        raise ValueError(
            "Solution worse than no support"
        )

    return x


def build_strategies(data, config):

    names = [
        "no_support",
        "equal_allocation",
        "proportional_allocation",
        "activation_priority",
        "gmv_priority",
        "financial_priority"
    ]

    strategies = {
        name: heuristic_allocation(
            data, config, name
        )
        for name in names
    }

    for objective in ["gmv", "contribution"]:

        lp = solve_optimization(
            data, config, objective,
            integer=False
        )

        integer_solution = solve_optimization(
            data, config, objective,
            integer=True
        )

        strategies[f"lp_{objective}"] = lp

        strategies[
            f"milp_{objective}"
        ] = integer_solution

        score = data[objective]

        lp_value = lp @ score
        milp_value = integer_solution @ score

        if milp_value > lp_value + TOL:

            raise ValueError(
                "Integer solution exceeds LP bound"
            )

        for name in names:

            heuristic_value = (
                strategies[name] @ score
            )

            if heuristic_value > milp_value + TOL:

                raise ValueError(
                    "Heuristic exceeds MILP optimum"
                )

    return strategies


def evaluate_strategy(
    x, data, config,
    strategy, scenario, variant
):

    is_integer = not strategy.startswith("lp_")

    validate_allocation(
        x, data, config,
        integer=is_integer
    )

    spending = float(x @ data["cost"])

    incremental_gmv = float(x @ data["gmv"])

    contribution = float(
        x @ data["contribution"]
    )

    rate = config["net_contribution_rate"]

    np.testing.assert_allclose(
        contribution,
        incremental_gmv * rate - spending,
        atol=1e-8
    )

    return {
        "variant": variant,
        "scenario": scenario,
        "strategy": strategy,
        "supported_sellers": float(x.sum()),
        "spending_brl": spending,
        "unused_budget_brl":
            config["budget_brl"] - spending,
        "unused_manager_capacity":
            config["manager_capacity"] - x.sum(),
        "incremental_activations":
            float(x @ data["activation"]),
        "incremental_gmv_brl": incremental_gmv,
        "net_contribution_brl": contribution,
        "integer_solution": is_integer
    }


def run_experiment(parameters, config, variant):

    validate_config(config, parameters)

    economics = scenario_economics(
        parameters, config
    )

    base = scenario_arrays(
        economics, "base"
    )

    strategies = build_strategies(
        base, config
    )

    metrics = []
    allocations = []
    oracle_rows = []

    for strategy, x in strategies.items():

        for i, group in enumerate(base["groups"]):

            allocations.append({
                "variant": variant,
                "decision_scenario": "base",
                "strategy": strategy,
                "group": group,
                "supported_sellers": x[i],
                "spending_brl":
                    x[i] * base["cost"][i]
            })

    for scenario in config["scenarios"]:

        data = scenario_arrays(
            economics, scenario
        )

        np.testing.assert_array_equal(
            data["groups"],
            base["groups"]
        )

        np.testing.assert_allclose(
            data["cost"], base["cost"]
        )

        np.testing.assert_array_equal(
            data["cap"], base["cap"]
        )

        # Evaluate fixed base-scenario decisions.

        for strategy, x in strategies.items():

            metrics.append(
                evaluate_strategy(
                    x, data, config,
                    strategy, scenario, variant
                )
            )

        # Perfect-information reference.
        # This is not an implementable policy
        # under scenario uncertainty.

        for objective in ["gmv", "contribution"]:

            x = solve_optimization(
                data, config, objective,
                integer=True
            )

            oracle_rows.append(
                evaluate_strategy(
                    x, data, config,
                    f"milp_{objective}",
                    scenario, variant
                )
            )

    return (
        pd.DataFrame(metrics),
        pd.DataFrame(allocations),
        pd.DataFrame(oracle_rows)
    )


def main():

    df = load_data()

    parameters = historical_parameters(df)

    config = json.loads(
        CONFIG.read_text(encoding="utf-8")
    )

    validate_config(config, parameters)

    # Original configuration remains unchanged.

    original = run_experiment(
        parameters, config,
        "original_config"
    )

    # Independent illustrative sensitivity test.

    low_cost = deepcopy(config)

    for group in low_cost["groups"].values():

        group["support_cost_brl"] = 5.0

    sensitivity = run_experiment(
        parameters, low_cost,
        "illustrative_cost_5"
    )

    metrics = pd.concat(
        [original[0], sensitivity[0]],
        ignore_index=True
    )

    allocations = pd.concat(
        [original[1], sensitivity[1]],
        ignore_index=True
    )

    oracle = pd.concat(
        [original[2], sensitivity[2]],
        ignore_index=True
    )

    REPORTS.mkdir(exist_ok=True)

    metrics.to_csv(
        REPORTS / "allocation_strategy_comparison.csv",
        index=False
    )

    allocations.to_csv(
        REPORTS / "allocation_group_decisions.csv",
        index=False
    )

    oracle.to_csv(
        REPORTS / "allocation_scenario_oracle.csv",
        index=False
    )

    columns = [
        "strategy",
        "supported_sellers",
        "spending_brl",
        "incremental_gmv_brl",
        "net_contribution_brl"
    ]

    for variant in [
        "original_config",
        "illustrative_cost_5"
    ]:

        sample = metrics.loc[
            (metrics["variant"] == variant)
            & (metrics["scenario"] == "base")
        ].sort_values(
            "net_contribution_brl",
            ascending=False
        )

        print("=" * 65)
        print("BASE SCENARIO:", variant)

        print(
            sample[columns]
            .rename(columns={
                "supported_sellers": "sellers",
                "spending_brl": "cost",
                "incremental_gmv_brl": "extra_gmv",
                "net_contribution_brl": "net"
            })
            .round(2)
            .to_string(index=False)
        )

    print("=" * 65)
    print("ORIGINAL CONFIG: SCENARIO OPTIMA")

    sample = oracle.loc[
        (oracle["variant"] == "original_config")
        & (
            oracle["strategy"]
            == "milp_contribution"
        )
    ]

    print(sample[[
        "scenario",
        "supported_sellers",
        "net_contribution_brl"
    ]].round(2).to_string(index=False))

    print("-" * 65)
    print("PASS: Budget and capacity constraints")
    print("PASS: Integer allocation validation")
    print("PASS: LP upper bound verification")
    print("PASS: Heuristic vs MILP verification")
    print("ASSUMPTIONS ARE ILLUSTRATIVE")
    print("RESOURCE ALLOCATION COMPLETED")


if __name__ == "__main__":
    main()
