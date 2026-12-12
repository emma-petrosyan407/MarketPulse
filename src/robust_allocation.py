# MarketPulse
# Robust Resource Allocation

from pathlib import Path
from copy import deepcopy
import json

import numpy as np
import pandas as pd

from scipy.optimize import milp, Bounds, LinearConstraint

from src.decision_parameters import (
    load_data,
    historical_parameters,
    validate_config,
    scenario_economics
)

from src.resource_allocation import (
    scenario_arrays,
    validate_allocation,
    solve_optimization
)

from src.allocation_risk import (
    bootstrap_parameters,
    simulate_effects,
    simulate_economics,
    risk_metrics
)


REPORTS = Path("reports")
CONFIG = Path("docs/decision_scenarios.json")

SCENARIOS = ["conservative", "base", "optimistic"]

OPTIMIZATION_SEED = 43
EVALUATION_SEED = 42

TRAIN_SIMULATIONS = 500
TAIL_PROBABILITY = 0.05

TOL = 1e-5


def solve_extended(
    data, config, objective,
    rows, upper, extra_lower
):

    n = len(data["cost"])
    k = len(extra_lower)

    A = np.vstack([
        np.r_[data["cost"], np.zeros(k)],
        np.r_[np.ones(n), np.zeros(k)],
        rows
    ])

    b = np.r_[
        config["budget_brl"],
        config["manager_capacity"],
        upper
    ]

    result = milp(
        c=objective,

        integrality=np.r_[
            np.ones(n, dtype=int),
            np.zeros(k, dtype=int)
        ],

        bounds=Bounds(
            np.r_[np.zeros(n), extra_lower],
            np.r_[data["cap"], np.full(k, np.inf)]
        ),

        constraints=LinearConstraint(
            A, -np.inf, b
        ),

        options={"mip_rel_gap": 0.0}
    )

    if not result.success:
        raise RuntimeError(result.message)

    raw = result.x[:n]

    np.testing.assert_allclose(
        raw, np.rint(raw),
        atol=TOL, rtol=0
    )

    x = np.rint(raw).astype(int)

    validate_allocation(x, data, config)

    return x, result.fun


def solve_maximin(C, data, config):

    n = C.shape[1]

    # Maximize t subject to C_s @ x >= t.

    x, objective = solve_extended(
        data, config,
        np.r_[np.zeros(n), -1],
        np.c_[-C, np.ones(len(C))],
        np.zeros(len(C)),
        [-np.inf]
    )

    np.testing.assert_allclose(
        (C @ x).min(),
        -objective,
        atol=TOL
    )

    return x


def solve_minimax_regret(
    C, oracle, data, config
):

    n = C.shape[1]

    # Minimize r subject to
    # oracle_s - C_s @ x <= r.

    x, objective = solve_extended(
        data, config,
        np.r_[np.zeros(n), 1],
        np.c_[-C, -np.ones(len(C))],
        -oracle,
        [0]
    )

    np.testing.assert_allclose(
        (oracle - C @ x).max(),
        objective,
        atol=TOL
    )

    return x


def solve_mean_cvar(M, data, config, penalty):

    m, n = M.shape

    # L_s = -M_s @ x
    # u_s >= L_s - eta
    # CVaR = eta + sum(u_s)/(alpha*m)

    objective = np.r_[
        -M.mean(axis=0),
        penalty,
        np.full(
            m,
            penalty / (TAIL_PROBABILITY * m)
        )
    ]

    rows = np.c_[
        -M,
        -np.ones(m),
        -np.eye(m)
    ]

    x, value = solve_extended(
        data, config,
        objective,
        rows,
        np.zeros(m),
        np.r_[-np.inf, np.zeros(m)]
    )

    net = M @ x

    tail = int(
        round(TAIL_PROBABILITY * m)
    )

    cvar = np.sort(-net)[-tail:].mean()

    np.testing.assert_allclose(
        -net.mean() + penalty * cvar,
        value,
        atol=TOL
    )

    return x


def generate_draws(df, groups, config, seed):

    rng = np.random.default_rng(seed)

    p, mu = bootstrap_parameters(
        df, groups, rng
    )

    delta, growth = simulate_effects(
        config, rng
    )

    _, gmv = simulate_economics(
        p, mu, delta, growth
    )

    if not np.isfinite(gmv).all():
        raise ValueError("Invalid simulated GMV")

    return gmv


def run_variant(
    variant, config, parameters,
    train_gmv, test_gmv
):

    validate_config(config, parameters)

    economics = scenario_economics(
        parameters, config
    )

    data = scenario_arrays(economics, "base")

    scenario_data = [
        scenario_arrays(economics, s)
        for s in SCENARIOS
    ]

    for item in scenario_data:

        np.testing.assert_array_equal(
            item["groups"], data["groups"]
        )

        np.testing.assert_allclose(
            item["cost"], data["cost"]
        )

        np.testing.assert_array_equal(
            item["cap"], data["cap"]
        )

    C = np.vstack([
        item["contribution"]
        for item in scenario_data
    ])

    oracle = np.array([
        solve_optimization(
            item, config, "contribution",
            integer=True
        ) @ item["contribution"]
        for item in scenario_data
    ])

    rate = config["net_contribution_rate"]

    M_train = (
        rate * train_gmv - data["cost"]
    )

    M_test = (
        rate * test_gmv - data["cost"]
    )

    mean_data = dict(data)

    mean_data["contribution"] = (
        M_train.mean(axis=0)
    )

    strategies = {
        "no_support": np.zeros(
            len(data["groups"]), dtype=int
        ),

        "base_gmv": solve_optimization(
            data, config, "gmv", integer=True
        ),

        "base_contribution": solve_optimization(
            data, config, "contribution",
            integer=True
        ),

        "expected_value": solve_optimization(
            mean_data, config, "contribution",
            integer=True
        ),

        "maximin": solve_maximin(
            C, data, config
        ),

        "minimax_regret": solve_minimax_regret(
            C, oracle, data, config
        ),

        "mean_cvar_025": solve_mean_cvar(
            M_train, data, config, 0.25
        ),

        "mean_cvar_100": solve_mean_cvar(
            M_train, data, config, 1.0
        )
    }

    rows = []
    allocations = []
    scenario_rows = []

    for name, x in strategies.items():

        validate_allocation(x, data, config)

        deterministic_net = C @ x

        regret = oracle - deterministic_net

        if (regret < -TOL).any():
            raise ValueError("Negative scenario regret")

        regret = np.maximum(regret, 0)

        test_net = M_test @ x

        metrics = risk_metrics(test_net)

        rows.append({
            "variant": variant,
            "strategy": name,
            "supported_sellers": int(x.sum()),
            "spending_brl": float(x @ data["cost"]),
            "worst_scenario_net_brl":
                deterministic_net.min(),
            "max_regret_brl": regret.max(),
            "expected_incremental_gmv_brl":
                (test_gmv @ x).mean(),
            **metrics
        })

        for i, group in enumerate(data["groups"]):

            allocations.append({
                "variant": variant,
                "strategy": name,
                "group": group,
                "supported_sellers": int(x[i])
            })

        for i, scenario in enumerate(SCENARIOS):

            scenario_rows.append({
                "variant": variant,
                "strategy": name,
                "scenario": scenario,
                "net_contribution_brl":
                    deterministic_net[i],
                "oracle_net_brl": oracle[i],
                "regret_brl": regret[i]
            })

    summary = pd.DataFrame(rows)

    indexed = summary.set_index("strategy")

    # Verify robust objectives against benchmarks.

    if (
        indexed.loc[
            "maximin", "worst_scenario_net_brl"
        ]
        < summary["worst_scenario_net_brl"].max() - TOL
    ):
        raise ValueError("Maximin verification failed")

    if (
        indexed.loc[
            "minimax_regret", "max_regret_brl"
        ]
        > summary["max_regret_brl"].min() + TOL
    ):
        raise ValueError("Minimax regret verification failed")

    np.testing.assert_allclose(
        M_test @ strategies["no_support"],
        0
    )

    # Verify stochastic optimization objectives
    # on optimization draws, not evaluation draws.

    train_values = {
        name: M_train @ x
        for name, x in strategies.items()
    }

    means = {
        name: v.mean()
        for name, v in train_values.items()
    }

    if means["expected_value"] < max(
        means.values()
    ) - TOL:
        raise ValueError("Expected value verification failed")

    tail = int(
        round(TAIL_PROBABILITY * len(M_train))
    )

    for name, penalty in [
        ("mean_cvar_025", 0.25),
        ("mean_cvar_100", 1.0)
    ]:

        scores = {
            k: v.mean()
            - penalty * np.sort(-v)[-tail:].mean()
            for k, v in train_values.items()
        }

        if scores[name] < max(scores.values()) - TOL:
            raise ValueError("Mean-CVaR verification failed")

    return (
        summary,
        pd.DataFrame(allocations),
        pd.DataFrame(scenario_rows)
    )


def main():

    df = load_data()

    parameters = historical_parameters(df)

    config = json.loads(
        CONFIG.read_text(encoding="utf-8")
    )

    validate_config(config, parameters)

    data = scenario_arrays(
        scenario_economics(parameters, config),
        "base"
    )

    groups = data["groups"]

    train_gmv = generate_draws(
        df, groups, config,
        OPTIMIZATION_SEED
    )[:TRAIN_SIMULATIONS]

    test_gmv = generate_draws(
        df, groups, config,
        EVALUATION_SEED
    )

    low_cost = deepcopy(config)

    for group in low_cost["groups"].values():
        group["support_cost_brl"] = 5.0

    results = []

    for variant, settings in [
        ("original_config", config),
        ("illustrative_cost_5", low_cost)
    ]:

        results.append(
            run_variant(
                variant, settings, parameters,
                train_gmv, test_gmv
            )
        )

    summary = pd.concat(
        [r[0] for r in results],
        ignore_index=True
    )

    summary.to_csv(
        REPORTS / "robust_allocation_summary.csv",
        index=False
    )

    pd.concat(
        [r[1] for r in results],
        ignore_index=True
    ).to_csv(
        REPORTS / "robust_allocation_decisions.csv",
        index=False
    )

    pd.concat(
        [r[2] for r in results],
        ignore_index=True
    ).to_csv(
        REPORTS / "robust_allocation_scenarios.csv",
        index=False
    )

    metadata = {
        "optimization_seed": OPTIMIZATION_SEED,
        "evaluation_seed": EVALUATION_SEED,
        "optimization_draws": len(train_gmv),
        "evaluation_draws": len(test_gmv),
        "cvar_confidence_level": 0.95,
        "risk_penalties": [0.25, 1.0],
        "maximin_scenarios": SCENARIOS,
        "minimax_regret_scenarios": SCENARIOS,
        "configuration": config,
        "low_cost_configuration": low_cost,
        "status": "Illustrative scenario analysis"
    }

    (REPORTS / "robust_allocation_assumptions.json").write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8"
    )

    columns = [
        "strategy",
        "supported_sellers",
        "expected_net_brl",
        "probability_of_loss_pct",
        "cvar_95_loss_brl",
        "max_regret_brl"
    ]

    for variant in [
        "original_config",
        "illustrative_cost_5"
    ]:

        sample = summary.loc[
            summary["variant"] == variant
        ]

        print("=" * 65)
        print("ROBUST OPTIMIZATION:", variant)

        print(
            sample[columns].rename(columns={
                "supported_sellers": "sellers",
                "expected_net_brl": "mean_net",
                "probability_of_loss_pct": "loss_pct",
                "cvar_95_loss_brl": "cvar95",
                "max_regret_brl": "max_regret"
            }).round(2).to_string(index=False)
        )

    print("=" * 65)
    print("PASS: Maximin verification")
    print("PASS: Minimax regret verification")
    print("PASS: Mean-CVaR verification")
    print("PASS: Resource constraints")
    print("Optimization draws:", len(train_gmv))
    print("Evaluation draws:", len(test_gmv))
    print("ASSUMPTIONS ARE ILLUSTRATIVE")
    print("ROBUST ALLOCATION COMPLETED")


if __name__ == "__main__":
    main()
