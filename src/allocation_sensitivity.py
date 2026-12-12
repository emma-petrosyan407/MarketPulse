# MarketPulse
# Pareto Optimization and Economic Sensitivity

from pathlib import Path
from copy import deepcopy
from itertools import product
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.optimize import (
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

from src.resource_allocation import (
    scenario_arrays,
    validate_allocation,
    solve_optimization
)


REPORTS = Path("reports")
FIGURES = REPORTS / "figures"
CONFIG = Path("docs/decision_scenarios.json")

PARETO_POINTS = 41
TOL = 1e-5

COST_GRID = [0, 2.5, 5, 7.5, 10, 15, 20]
EFFECT_GRID = [0, 0.5, 1, 1.5, 2]
RATE_GRID = [0.05, 0.10, 0.15, 0.20, 0.30]

BUDGET_GRID = [0, 100, 250, 500, 1500]
CAPACITY_GRID = [0, 10, 25, 50, 100]


def allocation_metrics(x, data, config):

    validate_allocation(x, data, config)

    spending = float(x @ data["cost"])
    gmv = float(x @ data["gmv"])
    net = float(x @ data["contribution"])

    np.testing.assert_allclose(
        net,
        gmv * config["net_contribution_rate"] - spending,
        atol=TOL
    )

    return {
        "supported_sellers": int(x.sum()),
        "spending_brl": spending,
        "incremental_gmv_brl": gmv,
        "net_contribution_brl": net,
        "incremental_activations":
            float(x @ data["activation"]),
        "unused_budget_brl":
            config["budget_brl"] - spending,
        "unused_manager_capacity":
            config["manager_capacity"] - x.sum()
    }


def solve_pareto_point(data, config, target):

    gmv = data["gmv"]
    net = data["contribution"]

    n = len(gmv)

    A = np.vstack([
        data["cost"],
        np.ones(n),
        gmv
    ])

    lower = np.array([
        -np.inf,
        -np.inf,
        target
    ])

    upper = np.array([
        config["budget_brl"],
        config["manager_capacity"],
        np.inf
    ])

    bounds = Bounds(
        np.zeros(n),
        data["cap"]
    )

    def solve(score, matrix, lb, ub):

        result = milp(
            c=-score,
            integrality=np.ones(n, dtype=int),
            bounds=bounds,
            constraints=LinearConstraint(
                matrix, lb, ub
            ),
            options={"mip_rel_gap": 0.0}
        )

        if not result.success:
            raise RuntimeError(result.message)

        np.testing.assert_allclose(
            result.x,
            np.rint(result.x),
            atol=TOL,
            rtol=0
        )

        x = np.rint(result.x).astype(int)

        validate_allocation(x, data, config)

        return x

    # Primary objective:
    # maximize financial contribution.

    first = solve(
        net, A, lower, upper
    )

    best_net = first @ net

    # Secondary objective:
    # maximize GMV without sacrificing
    # the primary objective beyond tolerance.

    x = solve(
        gmv,
        np.vstack([A, net]),
        np.r_[lower, best_net - TOL],
        np.r_[upper, np.inf]
    )

    if x @ gmv < target - TOL:
        raise ValueError("GMV target violated")

    if x @ net < best_net - 2 * TOL:
        raise ValueError("Primary objective violated")

    return x


def nondominated_mask(df):

    values = df[[
        "incremental_gmv_brl",
        "net_contribution_brl"
    ]].to_numpy(dtype=float)

    keep = np.ones(len(values), dtype=bool)

    for i, current in enumerate(values):

        weakly_better = (
            values >= current - TOL
        ).all(axis=1)

        strictly_better = (
            values > current + TOL
        ).any(axis=1)

        if (weakly_better & strictly_better).any():
            keep[i] = False

    return keep


def build_frontier(parameters, config, variant):

    economics = scenario_economics(
        parameters, config
    )

    data = scenario_arrays(economics, "base")

    max_gmv_x = solve_optimization(
        data, config, "gmv", integer=True
    )

    max_net_x = solve_optimization(
        data, config, "contribution", integer=True
    )

    max_gmv = float(max_gmv_x @ data["gmv"])
    max_net = float(max_net_x @ data["contribution"])

    rows = []
    decisions = []

    for point_id, target in enumerate(
        np.linspace(0, max_gmv, PARETO_POINTS)
    ):

        x = solve_pareto_point(
            data, config,
            max(0.0, target - 1e-7)
        )

        rows.append({
            "variant": variant,
            "point_id": point_id,
            "minimum_gmv_target_brl": target,
            **allocation_metrics(x, data, config)
        })

        for group, quantity in zip(
            data["groups"], x
        ):

            decisions.append({
                "variant": variant,
                "point_id": point_id,
                "group": group,
                "supported_sellers": int(quantity)
            })

    result = pd.DataFrame(rows)

    np.testing.assert_allclose(
        result["net_contribution_brl"].max(),
        max_net,
        atol=2 * TOL
    )

    np.testing.assert_allclose(
        result["incremental_gmv_brl"].max(),
        max_gmv,
        atol=2 * TOL
    )

    if (
        np.diff(
            result["net_contribution_brl"].to_numpy()
        ) > 3 * TOL
    ).any():
        raise ValueError(
            "Non-monotonic Pareto objective"
        )

    result["pareto_efficient"] = (
        nondominated_mask(result)
    )

    unique = result.loc[
        result["pareto_efficient"]
    ].copy()

    unique = unique.drop_duplicates(
        subset=[
            "incremental_gmv_brl",
            "net_contribution_brl"
        ]
    ).sort_values("incremental_gmv_brl")

    return (
        result,
        unique,
        pd.DataFrame(decisions)
    )


def evaluate_settings(parameters, settings):

    validate_config(settings, parameters)

    data = scenario_arrays(
        scenario_economics(parameters, settings),
        "base"
    )

    x = solve_optimization(
        data, settings,
        "contribution", integer=True
    )

    metrics = allocation_metrics(
        x, data, settings
    )

    if metrics["net_contribution_brl"] < -TOL:
        raise ValueError(
            "Solution worse than no support"
        )

    return {
        **metrics,
        "budget_brl": settings["budget_brl"],
        "manager_capacity": settings["manager_capacity"],
        "net_contribution_rate":
            settings["net_contribution_rate"],
        "selected_groups": "; ".join(
            str(g)
            for g, q in zip(data["groups"], x)
            if q > 0
        )
    }


def set_cost(settings, cost):

    for group in settings["groups"].values():
        group["support_cost_brl"] = float(cost)


def cost_effect_sensitivity(parameters, config):

    rows = []

    for cost, multiplier in product(
        COST_GRID, EFFECT_GRID
    ):

        settings = deepcopy(config)

        set_cost(settings, cost)

        base = settings["scenarios"]["base"]

        base["activation_delta"] *= multiplier
        base["conditional_gmv_growth"] *= multiplier

        rows.append({
            "support_cost_brl": cost,
            "effect_multiplier": multiplier,
            **evaluate_settings(parameters, settings)
        })

    return pd.DataFrame(rows)


def cost_rate_sensitivity(parameters, config):

    rows = []

    for cost, rate in product(
        COST_GRID, RATE_GRID
    ):

        settings = deepcopy(config)

        set_cost(settings, cost)

        settings["net_contribution_rate"] = rate

        rows.append({
            "support_cost_brl": cost,
            **evaluate_settings(parameters, settings)
        })

    return pd.DataFrame(rows)


def resource_sensitivity(parameters, config):

    rows = []

    for cost, budget, capacity in product(
        [5, 15], BUDGET_GRID, CAPACITY_GRID
    ):

        settings = deepcopy(config)

        set_cost(settings, cost)

        settings["budget_brl"] = budget
        settings["manager_capacity"] = capacity

        rows.append({
            "support_cost_brl": cost,
            **evaluate_settings(parameters, settings)
        })

    return pd.DataFrame(rows)


def break_even_analysis(parameters, config):

    economics = scenario_economics(
        parameters, config
    )

    result = economics[[
        "scenario",
        "group",
        "support_cost_brl",
        "incremental_gmv_brl",
        "break_even_cost_brl",
        "incremental_contribution_brl"
    ]].copy()

    result["break_even_contribution_rate"] = (
        result["support_cost_brl"]
        / result["incremental_gmv_brl"].where(
            result["incremental_gmv_brl"] > 0
        )
    )

    result["profitable_at_current_assumptions"] = (
        result["incremental_contribution_brl"] > TOL
    )

    return result


def create_figures(frontier, sensitivity):

    FIGURES.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    for variant, group in frontier.groupby("variant"):

        group = group.sort_values(
            "incremental_gmv_brl"
        )

        ax.plot(
            group["incremental_gmv_brl"],
            group["net_contribution_brl"],
            marker="o",
            markersize=3,
            linestyle="--",
            label=variant
        )

    ax.axhline(
        0, color="gray", linestyle=":"
    )

    ax.set_xlabel("Incremental GMV (BRL)")
    ax.set_ylabel("Net contribution (BRL)")

    ax.set_title(
        "MarketPulse | Sampled Pareto Frontier"
    )

    ax.legend()
    ax.grid(alpha=.2)

    fig.tight_layout()

    fig.savefig(
        FIGURES / "allocation_pareto_frontier.png",
        dpi=200
    )

    plt.close(fig)

    pivot = sensitivity.pivot(
        index="support_cost_brl",
        columns="effect_multiplier",
        values="net_contribution_brl"
    )

    fig, ax = plt.subplots(figsize=(9, 7))

    image = ax.imshow(
        pivot.to_numpy(),
        aspect="auto",
        cmap="YlGn"
    )

    ax.set_xticks(
        np.arange(len(pivot.columns)),
        labels=pivot.columns
    )

    ax.set_yticks(
        np.arange(len(pivot.index)),
        labels=pivot.index
    )

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):

            ax.text(
                j, i,
                f"{pivot.iloc[i, j]:.0f}",
                ha="center",
                va="center",
                fontsize=9
            )

    ax.set_xlabel("Support effect multiplier")
    ax.set_ylabel("Support cost per seller (BRL)")

    ax.set_title(
        "MarketPulse | Optimal Net Contribution"
    )

    fig.colorbar(
        image, ax=ax, label="BRL"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES / "allocation_sensitivity_heatmap.png",
        dpi=200
    )

    plt.close(fig)


def main():

    df = load_data()
    parameters = historical_parameters(df)

    config = json.loads(
        CONFIG.read_text(encoding="utf-8")
    )

    validate_config(config, parameters)

    low_cost = deepcopy(config)

    set_cost(low_cost, 5)

    results = []

    for variant, settings in [
        ("original_config", config),
        ("illustrative_cost_5", low_cost)
    ]:

        results.append(
            build_frontier(
                parameters, settings, variant
            )
        )

    all_points = pd.concat(
        [r[0] for r in results],
        ignore_index=True
    )

    frontier = pd.concat(
        [r[1] for r in results],
        ignore_index=True
    )

    decisions = pd.concat(
        [r[2] for r in results],
        ignore_index=True
    )

    cost_effect = cost_effect_sensitivity(
        parameters, config
    )

    cost_rate = cost_rate_sensitivity(
        parameters, config
    )

    resources = resource_sensitivity(
        parameters, config
    )

    break_even = break_even_analysis(
        parameters, config
    )

    REPORTS.mkdir(exist_ok=True)

    outputs = {
        "allocation_pareto_points.csv": all_points,
        "allocation_pareto_frontier.csv": frontier,
        "allocation_pareto_decisions.csv": decisions,
        "allocation_cost_effect_sensitivity.csv": cost_effect,
        "allocation_cost_rate_sensitivity.csv": cost_rate,
        "allocation_resource_sensitivity.csv": resources,
        "allocation_break_even.csv": break_even
    }

    for name, result in outputs.items():

        result.to_csv(
            REPORTS / name,
            index=False
        )

    create_figures(frontier, cost_effect)

    print("=" * 60)
    print("PARETO FRONTIER SUMMARY")

    summary = frontier.groupby("variant").agg(
        efficient_points=("point_id", "size"),
        max_extra_gmv=("incremental_gmv_brl", "max"),
        min_net=("net_contribution_brl", "min"),
        max_net=("net_contribution_brl", "max")
    )

    print(summary.round(2).to_string())

    print("-" * 60)
    print("BEST BREAK-EVEN SUPPORT COST BY SCENARIO")

    print(
        break_even.groupby("scenario")[
            "break_even_cost_brl"
        ].max().round(2).to_string()
    )

    print("-" * 60)
    print("COST-EFFECT SENSITIVITY: NET BRL")

    print(
        cost_effect.pivot(
            index="support_cost_brl",
            columns="effect_multiplier",
            values="net_contribution_brl"
        ).round(2).to_string()
    )

    print("=" * 60)
    print("PASS: Pareto endpoint verification")
    print("PASS: Objective monotonicity")
    print("PASS: Resource constraints")
    print("PASS: No-support benchmark")
    print("Pareto targets:", len(all_points))

    print(
        "Sensitivity experiments:",
        len(cost_effect) + len(cost_rate) + len(resources)
    )

    print("ASSUMPTIONS ARE ILLUSTRATIVE")
    print("PARETO AND SENSITIVITY ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
