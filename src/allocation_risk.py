# MarketPulse
# Monte Carlo and Resource Allocation Risk

from pathlib import Path
from copy import deepcopy
import json

import numpy as np
import pandas as pd

from src.decision_parameters import (
    load_data,
    historical_parameters,
    validate_config,
    scenario_economics,
    ALPHA_ACTIVATION,
    ALPHA_GMV
)

from src.resource_allocation import (
    scenario_arrays,
    validate_allocation
)

REPORTS = Path("reports")
CONFIG = Path("docs/decision_scenarios.json")

N_SIMULATIONS = 10000
SEED = 42
TAIL_SIZE = 500

SCENARIOS = ["conservative", "base", "optimistic"]


def bootstrap_parameters(df, groups, rng):

    counts = np.zeros(len(groups))
    active = np.zeros((N_SIMULATIONS, len(groups)))
    totals = np.zeros_like(active)

    for i, group in enumerate(groups):

        y = df.loc[
            df["decision_group"] == group,
            "gmv_brl"
        ].to_numpy(dtype=float)

        n = len(y)

        if n == 0:
            raise ValueError("Empty historical group")

        counts[i] = n

        weights = rng.multinomial(
            n,
            np.full(n, 1 / n),
            size=N_SIMULATIONS
        )

        active[:, i] = weights @ (y > 0)
        totals[:, i] = weights @ y

    total_active = active.sum(axis=1)

    if (total_active == 0).any():
        raise ValueError("No active sellers in bootstrap")

    global_p = total_active / counts.sum()
    global_mu = totals.sum(axis=1) / total_active

    p = (
        active + ALPHA_ACTIVATION * global_p[:, None]
    ) / (
        counts[None, :] + ALPHA_ACTIVATION
    )

    mu = (
        totals + ALPHA_GMV * global_mu[:, None]
    ) / (
        active + ALPHA_GMV
    )

    return p, mu


def triangular_quantile(u, low, mode, high):

    if not low <= mode <= high:
        raise ValueError("Invalid scenario order")

    if low == high:
        return np.full_like(u, low)

    split = (mode - low) / (high - low)

    return np.where(
        u < split,
        low + np.sqrt(
            u * (high - low) * (mode - low)
        ),
        high - np.sqrt(
            (1 - u) * (high - low) * (high - mode)
        )
    )


def simulate_effects(config, rng):

    u = rng.random(N_SIMULATIONS)

    def simulate_parameter(name):

        values = [
            config["scenarios"][s][name]
            for s in SCENARIOS
        ]

        return triangular_quantile(u, *values)

    return (
        simulate_parameter("activation_delta"),
        simulate_parameter("conditional_gmv_growth")
    )


def simulate_economics(p, mu, activation_delta, gmv_growth):

    supported_p = np.clip(
        p + activation_delta[:, None], 0, 1
    )

    supported_mu = mu * (
        1 + gmv_growth[:, None]
    )

    incremental_activation = supported_p - p

    incremental_gmv = (
        supported_p * supported_mu - p * mu
    )

    return incremental_activation, incremental_gmv


def risk_metrics(values):

    values = np.asarray(values, dtype=float)

    if len(values) != N_SIMULATIONS:
        raise ValueError("Unexpected simulation count")

    if not np.isfinite(values).all():
        raise ValueError("Invalid simulation results")

    losses = -values

    return {
        "expected_net_brl": values.mean(),
        "std_net_brl": values.std(ddof=1),
        "probability_of_loss_pct":
            100 * (values < -1e-8).mean(),
        "net_p5_brl": np.quantile(values, .05),
        "net_p50_brl": np.quantile(values, .50),
        "net_p95_brl": np.quantile(values, .95),
        "var_95_loss_brl": np.quantile(losses, .95),
        "cvar_95_loss_brl":
            np.sort(losses)[-TAIL_SIZE:].mean()
    }


def main():

    rng = np.random.default_rng(SEED)

    df = load_data()
    parameters = historical_parameters(df)

    config = json.loads(
        CONFIG.read_text(encoding="utf-8")
    )

    validate_config(config, parameters)

    decisions = pd.read_csv(
        REPORTS / "allocation_group_decisions.csv"
    )

    comparison = pd.read_csv(
        REPORTS / "allocation_strategy_comparison.csv"
    )

    base = scenario_arrays(
        scenario_economics(parameters, config),
        "base"
    )

    groups = base["groups"]

    p, mu = bootstrap_parameters(df, groups, rng)

    delta, growth = simulate_effects(config, rng)

    extra_activation, extra_gmv = simulate_economics(
        p, mu, delta, growth
    )

    if not np.isfinite(extra_gmv).all():
        raise ValueError("Invalid simulated GMV")

    low_cost = deepcopy(config)

    for group in low_cost["groups"].values():
        group["support_cost_brl"] = 5.0

    rows = []
    draws = []

    for variant, settings in [
        ("original_config", config),
        ("illustrative_cost_5", low_cost)
    ]:

        validate_config(settings, parameters)

        data = scenario_arrays(
            scenario_economics(parameters, settings),
            "base"
        )

        np.testing.assert_array_equal(
            data["groups"], groups
        )

        sample = decisions.loc[
            decisions["variant"] == variant
        ]

        allocations = sample.pivot(
            index="strategy",
            columns="group",
            values="supported_sellers"
        )

        if set(allocations.columns) != set(groups):
            raise ValueError("Group coverage mismatch")

        allocations = allocations.loc[:, groups]

        reference = comparison.loc[
            (comparison["variant"] == variant)
            & (comparison["scenario"] == "base")
        ].set_index("strategy")

        if len(allocations) != 10:
            raise ValueError("Expected ten strategies")

        if set(allocations.index) != set(reference.index):
            raise ValueError("Strategy coverage mismatch")

        rate = settings["net_contribution_rate"]

        for strategy, allocation in allocations.iterrows():

            x = allocation.to_numpy(dtype=float)

            integer = not strategy.startswith("lp_")

            validate_allocation(
                x, data, settings, integer=integer
            )

            spending = float(x @ data["cost"])

            np.testing.assert_allclose(
                spending,
                reference.loc[strategy, "spending_brl"],
                atol=1e-6
            )

            np.testing.assert_allclose(
                x @ data["contribution"],
                reference.loc[
                    strategy, "net_contribution_brl"
                ],
                atol=1e-6
            )

            gmv = extra_gmv @ x
            activation = extra_activation @ x

            net = rate * gmv - spending

            if strategy == "no_support":
                np.testing.assert_allclose(net, 0)
                np.testing.assert_allclose(gmv, 0)

            rows.append({
                "variant": variant,
                "strategy": strategy,
                "supported_sellers": x.sum(),
                "spending_brl": spending,
                "expected_incremental_gmv_brl": gmv.mean(),
                "expected_incremental_activations":
                    activation.mean(),
                **risk_metrics(net),
                "integer_solution": integer,
                "simulations": N_SIMULATIONS
            })

            draws.append(pd.DataFrame({
                "variant": variant,
                "strategy": strategy,
                "simulation_id":
                    np.arange(1, N_SIMULATIONS + 1),
                "incremental_gmv_brl": gmv,
                "net_contribution_brl": net
            }))

    result = pd.DataFrame(rows)

    result.to_csv(
        REPORTS / "allocation_risk_summary.csv",
        index=False
    )

    pd.concat(draws, ignore_index=True).to_csv(
        REPORTS / "allocation_monte_carlo_draws.csv.gz",
        index=False,
        compression="gzip"
    )

    pd.DataFrame({
        "group": groups,
        "activation_p5": np.quantile(p, .05, axis=0),
        "activation_mean": p.mean(axis=0),
        "activation_p95": np.quantile(p, .95, axis=0),
        "conditional_gmv_p5": np.quantile(mu, .05, axis=0),
        "conditional_gmv_mean": mu.mean(axis=0),
        "conditional_gmv_p95": np.quantile(mu, .95, axis=0)
    }).to_csv(
        REPORTS / "allocation_parameter_uncertainty.csv",
        index=False
    )

    metadata = {
        "simulations": N_SIMULATIONS,
        "seed": SEED,
        "historical_bootstrap": "Within fixed seller groups",
        "effect_distribution": "Illustrative triangular marginals",
        "effect_dependence": "Shared uniform quantile",
        "cost_uncertainty": False,
        "contribution_rate_uncertainty": False,
        "future_seller_outcome_noise": False,
        "configuration": config,
        "low_cost_configuration": low_cost,
        "interpretation":
            "Conditional scenario uncertainty, not calibrated risk"
    }

    (REPORTS / "allocation_risk_assumptions.json").write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8"
    )

    columns = [
        "strategy",
        "expected_net_brl",
        "probability_of_loss_pct",
        "net_p5_brl",
        "cvar_95_loss_brl"
    ]

    for variant in ["original_config", "illustrative_cost_5"]:

        sample = result.loc[
            (result["variant"] == variant)
            & result["integer_solution"]
        ].sort_values(
            "expected_net_brl", ascending=False
        )

        print("=" * 65)
        print("MONTE CARLO RISK:", variant)

        print(
            sample[columns].round(2).to_string(index=False)
        )

    print("=" * 65)
    print("PASS: Allocation reconciliation")
    print("PASS: No-support risk benchmark")
    print("Simulations:", N_SIMULATIONS)
    print("Strategies evaluated:", len(result))
    print("ASSUMPTIONS ARE ILLUSTRATIVE")
    print("ALLOCATION RISK ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
