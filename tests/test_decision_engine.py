# MarketPulse
# Decision Intelligence Engine Test Suite

from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest

from src.decision_parameters import (
    scenario_economics
)

from src.resource_allocation import (
    solve_optimization,
    validate_allocation,
    build_strategies,
    scenario_arrays
)

from src.allocation_risk import (
    bootstrap_parameters,
    simulate_effects,
    triangular_quantile,
    risk_metrics,
    N_SIMULATIONS
)

from src.robust_allocation import (
    solve_maximin,
    solve_minimax_regret,
    solve_mean_cvar
)

from src.allocation_sensitivity import (
    solve_pareto_point,
    nondominated_mask
)

from src.growth_strategy import (
    channel_economics
)


REPORTS = Path("reports")
TOL = 1e-5


@pytest.fixture
def toy_data():

    return {
        "groups": np.array(["A", "B"]),
        "cost": np.array([3.0, 2.0]),
        "cap": np.array([3, 3]),
        "activation": np.array([0.1, 0.05]),
        "gmv": np.array([10.0, 6.0]),
        "contribution": np.array([5.0, 3.0])
    }


@pytest.fixture
def toy_config():

    return {
        "budget_brl": 4.0,
        "manager_capacity": 3
    }


def read_report(name):

    path = REPORTS / name

    assert path.exists(), f"Missing report: {name}"

    return pd.read_csv(path)


# -----------------------------------
# Deterministic optimization
# -----------------------------------

def test_lp_known_optimum(toy_data, toy_config):

    x = solve_optimization(
        toy_data, toy_config,
        "contribution", integer=False
    )

    np.testing.assert_allclose(
        x, [4 / 3, 0], atol=TOL
    )

    assert x @ toy_data["contribution"] == (
        pytest.approx(20 / 3)
    )


def test_milp_known_optimum(toy_data, toy_config):

    x = solve_optimization(
        toy_data, toy_config,
        "contribution", integer=True
    )

    np.testing.assert_array_equal(x, [0, 2])

    assert x @ toy_data["contribution"] == 6


def test_lp_upper_bound(toy_data, toy_config):

    lp = solve_optimization(
        toy_data, toy_config,
        "contribution", integer=False
    )

    integer = solve_optimization(
        toy_data, toy_config,
        "contribution", integer=True
    )

    score = toy_data["contribution"]

    assert lp @ score >= integer @ score - TOL


@pytest.mark.parametrize(
    "budget,capacity",
    [(0, 3), (10, 0), (0, 0)]
)
def test_zero_resources(
    toy_data, budget, capacity
):

    config = {
        "budget_brl": budget,
        "manager_capacity": capacity
    }

    x = solve_optimization(
        toy_data, config,
        "contribution", integer=True
    )

    assert x.sum() == 0


def test_no_eligible_sellers(
    toy_data, toy_config
):

    toy_data["cap"][:] = 0

    x = solve_optimization(
        toy_data, toy_config,
        "contribution", integer=True
    )

    assert x.sum() == 0


def test_negative_contribution(
    toy_data, toy_config
):

    toy_data["contribution"] = np.array(
        [-5.0, -3.0]
    )

    x = solve_optimization(
        toy_data, toy_config,
        "contribution", integer=True
    )

    assert x.sum() == 0


def test_free_support(toy_data):

    toy_data["cost"][:] = 0

    config = {
        "budget_brl": 0.0,
        "manager_capacity": 2
    }

    x = solve_optimization(
        toy_data, config,
        "contribution", integer=True
    )

    np.testing.assert_array_equal(x, [2, 0])


@pytest.mark.parametrize(
    "allocation",
    [
        [-1, 0],
        [4, 0],
        [2, 0],
        [0.5, 0.5],
        [np.nan, 0]
    ]
)
def test_invalid_allocations(
    toy_data, toy_config, allocation
):

    with pytest.raises(
        (ValueError, AssertionError)
    ):

        validate_allocation(
            allocation, toy_data,
            toy_config, integer=True
        )


def test_all_strategies_feasible(
    toy_data, toy_config
):

    strategies = build_strategies(
        toy_data, toy_config
    )

    assert len(strategies) == 10

    for name, allocation in strategies.items():

        validate_allocation(
            allocation,
            toy_data,
            toy_config,
            integer=not name.startswith("lp_")
        )


# -----------------------------------
# Economic calculations
# -----------------------------------

def test_unit_economics():

    parameters = pd.DataFrame([{
        "group": "A",
        "smoothed_activation": 0.30,
        "smoothed_conditional_gmv": 1000.0
    }])

    config = {
        "net_contribution_rate": 0.15,
        "groups": {
            "A": {
                "eligible_sellers": 10,
                "support_cost_brl": 5.0
            }
        },
        "scenarios": {
            "base": {
                "activation_delta": 0.10,
                "conditional_gmv_growth": 0.20
            }
        }
    }

    row = scenario_economics(
        parameters, config
    ).iloc[0]

    assert row["baseline_gmv_brl"] == (
        pytest.approx(300)
    )

    assert row["supported_gmv_brl"] == (
        pytest.approx(480)
    )

    assert row["incremental_gmv_brl"] == (
        pytest.approx(180)
    )

    assert row["incremental_contribution_brl"] == (
        pytest.approx(22)
    )


# -----------------------------------
# Bootstrap and risk
# -----------------------------------

def test_triangular_distribution():

    u = np.array([0.0, 0.5, 1.0])

    result = triangular_quantile(
        u, 0.0, 0.5, 1.0
    )

    np.testing.assert_allclose(result, u)


def test_constant_distribution():

    u = np.array([0.1, 0.5, 0.9])

    result = triangular_quantile(
        u, 0.03, 0.03, 0.03
    )

    np.testing.assert_allclose(
        result, [0.03] * 3
    )


def test_invalid_distribution():

    with pytest.raises(ValueError):

        triangular_quantile(
            np.array([0.5]),
            0.0, 2.0, 1.0
        )


def test_bootstrap_reproducibility():

    df = pd.DataFrame({
        "decision_group": ["A", "A", "B", "B"],
        "gmv_brl": [100.0, 200.0, 0.0, 50.0]
    })

    groups = np.array(["A", "B"])

    first = bootstrap_parameters(
        df, groups, np.random.default_rng(42)
    )

    second = bootstrap_parameters(
        df, groups, np.random.default_rng(42)
    )

    for a, b in zip(first, second):

        np.testing.assert_array_equal(a, b)

    p, mu = first

    assert p.shape == (N_SIMULATIONS, 2)
    assert ((p >= 0) & (p <= 1)).all()
    assert (mu >= 0).all()


def test_effect_reproducibility():

    config = {
        "scenarios": {
            "conservative": {
                "activation_delta": 0,
                "conditional_gmv_growth": 0
            },
            "base": {
                "activation_delta": 0.03,
                "conditional_gmv_growth": 0.05
            },
            "optimistic": {
                "activation_delta": 0.06,
                "conditional_gmv_growth": 0.10
            }
        }
    }

    first = simulate_effects(
        config, np.random.default_rng(42)
    )

    second = simulate_effects(
        config, np.random.default_rng(42)
    )

    for a, b in zip(first, second):

        np.testing.assert_array_equal(a, b)

    assert first[0].min() >= 0
    assert first[0].max() <= 0.06


def test_risk_zero_strategy():

    result = risk_metrics(
        np.zeros(N_SIMULATIONS)
    )

    for value in result.values():

        assert value == pytest.approx(0)


def test_cvar_known_tail():

    values = np.r_[
        np.full(9500, 10.0),
        np.full(500, -20.0)
    ]

    result = risk_metrics(values)

    assert result["expected_net_brl"] == (
        pytest.approx(8.5)
    )

    assert result["probability_of_loss_pct"] == (
        pytest.approx(5.0)
    )

    assert result["cvar_95_loss_brl"] == (
        pytest.approx(20.0)
    )


# -----------------------------------
# Robust optimization
# -----------------------------------

def single_group_problem():

    data = {
        "groups": np.array(["A"]),
        "cost": np.array([1.0]),
        "cap": np.array([5]),
        "contribution": np.array([2.0])
    }

    config = {
        "budget_brl": 5.0,
        "manager_capacity": 5
    }

    return data, config


def test_maximin_known_optimum():

    data, config = single_group_problem()

    C = np.array([
        [-2.0],
        [6.0]
    ])

    x = solve_maximin(C, data, config)

    np.testing.assert_array_equal(x, [0])


def test_minimax_regret_known_optimum():

    data, config = single_group_problem()

    C = np.array([
        [-2.0],
        [6.0]
    ])

    oracle = np.array([0.0, 30.0])

    x = solve_minimax_regret(
        C, oracle, data, config
    )

    np.testing.assert_array_equal(x, [4])

    assert (oracle - C @ x).max() == 8


@pytest.mark.parametrize(
    "penalty,expected",
    [(0.25, 5), (1.0, 0)]
)
def test_mean_cvar_known_optimum(
    penalty, expected
):

    data, config = single_group_problem()

    M = np.r_[
        np.full(19, 2.0),
        -4.0
    ].reshape(-1, 1)

    x = solve_mean_cvar(
        M, data, config, penalty
    )

    np.testing.assert_array_equal(
        x, [expected]
    )


# -----------------------------------
# Multi-objective optimization
# -----------------------------------

def test_pareto_known_target():

    data = {
        "groups": np.array(["A", "B"]),
        "cost": np.array([6.0, 2.0]),
        "cap": np.array([1, 1]),
        "gmv": np.array([10.0, 6.0]),
        "contribution": np.array([-1.0, 1.0])
    }

    config = {
        "budget_brl": 8.0,
        "manager_capacity": 2
    }

    x = solve_pareto_point(
        data, config, target=0
    )

    np.testing.assert_array_equal(x, [0, 1])

    x = solve_pareto_point(
        data, config, target=12
    )

    np.testing.assert_array_equal(x, [1, 1])


def test_pareto_dominance():

    df = pd.DataFrame({
        "incremental_gmv_brl": [0, 10, 20, 10],
        "net_contribution_brl": [5, 3, 0, 1]
    })

    mask = nondominated_mask(df)

    np.testing.assert_array_equal(
        mask, [True, True, True, False]
    )


# -----------------------------------
# Marketing funnel economics
# -----------------------------------

def test_acquisition_decomposition():

    cohort = pd.DataFrame({
        "origin": ["test"] * 4,
        "converted": [True, True, False, False],
        "activated": [True, False, False, False],
        "missing_outcome": [False] * 4,
        "chronology_anomaly": [False] * 4,
        "observed_gmv": [100.0, 0.0, 0.0, 0.0]
    })

    row = channel_economics(cohort).iloc[0]

    assert row["deal_conversion"] == (
        pytest.approx(0.5)
    )

    assert row["activation_given_deal"] == (
        pytest.approx(0.5)
    )

    assert row["conditional_gmv_brl"] == 100

    assert row["gmv_per_lead_brl"] == 25

    assert row["break_even_cpl_brl"] == (
        pytest.approx(3.75)
    )


def test_acquisition_missing_outcome():

    cohort = pd.DataFrame({
        "origin": ["test"] * 2,
        "converted": [True, False],
        "activated": [False, False],
        "missing_outcome": [True, False],
        "chronology_anomaly": [False, False],
        "observed_gmv": [np.nan, 0.0]
    })

    row = channel_economics(cohort).iloc[0]

    assert np.isnan(row["gmv_per_lead_brl"])

    assert not row["optimization_eligible"]


# -----------------------------------
# Integration tests: actual reports
# -----------------------------------

def test_allocation_report_reconciliation():

    from copy import deepcopy

    config = json.loads(
        Path("docs/decision_scenarios.json")
        .read_text(encoding="utf-8")
    )

    parameters = read_report(
        "decision_channel_parameters.csv"
    )

    decisions = read_report(
        "allocation_group_decisions.csv"
    )

    comparison = read_report(
        "allocation_strategy_comparison.csv"
    )

    assert len(comparison) == 60

    assert not comparison.duplicated([
        "variant", "scenario", "strategy"
    ]).any()

    for variant, sample in comparison.groupby(
        "variant"
    ):

        settings = deepcopy(config)

        if variant == "illustrative_cost_5":

            for group in settings["groups"].values():
                group["support_cost_brl"] = 5.0

        economics = scenario_economics(
            parameters, settings
        )

        for row in sample.itertuples(index=False):

            data = scenario_arrays(
                economics, row.scenario
            )

            allocation = decisions.loc[
                (decisions["variant"] == variant)
                & (decisions["strategy"] == row.strategy)
            ].set_index("group")

            assert not allocation.index.has_duplicates

            assert set(allocation.index) == set(
                data["groups"]
            )

            x = allocation.loc[
                data["groups"], "supported_sellers"
            ].to_numpy(dtype=float)

            validate_allocation(
                x, data, settings,
                integer=not row.strategy.startswith("lp_")
            )

            assert x @ data["cost"] == (
                pytest.approx(row.spending_brl)
            )

            assert x @ data["gmv"] == (
                pytest.approx(row.incremental_gmv_brl)
            )

            assert x @ data["contribution"] == (
                pytest.approx(row.net_contribution_brl)
            )


def test_monte_carlo_report_reconciliation():

    summary = read_report(
        "allocation_risk_summary.csv"
    )

    draws = read_report(
        "allocation_monte_carlo_draws.csv.gz"
    )

    assert len(summary) == 20
    assert len(draws) == 20 * N_SIMULATIONS

    assert not draws.duplicated([
        "variant", "strategy", "simulation_id"
    ]).any()

    indexed = summary.set_index([
        "variant", "strategy"
    ])

    assert not indexed.index.has_duplicates

    for key, sample in draws.groupby([
        "variant", "strategy"
    ]):

        assert len(sample) == N_SIMULATIONS

        metrics = risk_metrics(
            sample["net_contribution_brl"]
            .to_numpy(dtype=float)
        )

        for name, value in metrics.items():

            assert indexed.loc[key, name] == (
                pytest.approx(value, abs=TOL)
            )


def test_robust_report_reconciliation():

    summary = read_report(
        "robust_allocation_summary.csv"
    )

    scenarios = read_report(
        "robust_allocation_scenarios.csv"
    )

    assert len(summary) == 16
    assert len(scenarios) == 48

    assert not scenarios.duplicated([
        "variant", "strategy", "scenario"
    ]).any()

    np.testing.assert_allclose(
        scenarios["oracle_net_brl"]
        - scenarios["net_contribution_brl"],
        scenarios["regret_brl"],
        atol=TOL
    )

    assert (scenarios["regret_brl"] >= -TOL).all()

    indexed = summary.set_index([
        "variant", "strategy"
    ])

    for key, group in scenarios.groupby([
        "variant", "strategy"
    ]):

        assert len(group) == 3

        assert group["regret_brl"].max() == (
            pytest.approx(
                indexed.loc[key, "max_regret_brl"]
            )
        )

        assert group["net_contribution_brl"].min() == (
            pytest.approx(
                indexed.loc[key, "worst_scenario_net_brl"]
            )
        )


def test_pareto_reports():

    points = read_report(
        "allocation_pareto_points.csv"
    )

    frontier = read_report(
        "allocation_pareto_frontier.csv"
    )

    comparison = read_report(
        "allocation_strategy_comparison.csv"
    )

    assert len(points) == 82

    for variant, group in points.groupby("variant"):

        assert len(group) == 41

        group = group.sort_values("point_id")

        values = group[
            "net_contribution_brl"
        ].to_numpy()

        assert (np.diff(values) <= 3 * TOL).all()

        mask = nondominated_mask(group)

        efficient = frontier.loc[
            frontier["variant"] == variant
        ]

        assert set(efficient["point_id"]).issubset(
            set(group.loc[mask, "point_id"])
        )

        reference = comparison.loc[
            (comparison["variant"] == variant)
            & (comparison["scenario"] == "base")
        ].set_index("strategy")

        assert group["incremental_gmv_brl"].max() == (
            pytest.approx(
                reference.loc[
                    "milp_gmv", "incremental_gmv_brl"
                ]
            )
        )

        assert group["net_contribution_brl"].max() == (
            pytest.approx(
                reference.loc[
                    "milp_contribution",
                    "net_contribution_brl"
                ]
            )
        )


def test_sensitivity_reports():

    files = [
        ("allocation_cost_effect_sensitivity.csv", 35),
        ("allocation_cost_rate_sensitivity.csv", 35),
        ("allocation_resource_sensitivity.csv", 50)
    ]

    for name, count in files:

        df = read_report(name)

        assert len(df) == count

        assert (
            df["net_contribution_brl"] >= -TOL
        ).all()

        assert (
            df["spending_brl"]
            <= df["budget_brl"] + TOL
        ).all()

        assert (
            df["supported_sellers"]
            <= df["manager_capacity"]
        ).all()

        np.testing.assert_allclose(
            df["incremental_gmv_brl"]
            * df["net_contribution_rate"]
            - df["spending_brl"],
            df["net_contribution_brl"],
            atol=TOL
        )


def test_acquisition_report():

    channels = read_report(
        "acquisition_channel_economics.csv"
    )

    assert channels["channel"].is_unique

    eligible = channels.loc[
        channels["optimization_eligible"]
    ]

    assert (
        eligible["missing_commercial_outcomes"] == 0
    ).all()

    assert (
        eligible["chronology_anomalies"] == 0
    ).all()

    assert (
        eligible["historical_leads"] >= 20
    ).all()

    assert (
        eligible["closed_deals_60d"] >= 5
    ).all()

    if eligible.empty:

        pytest.skip(
            "No eligible channels for optimization"
        )

    scenarios = read_report(
        "acquisition_scenarios.csv"
    )

    assert len(scenarios) == 9

    base = scenarios.loc[
        scenarios["scenario"] == "base"
    ]

    assert (base["net_contribution_brl"] >= -TOL).all()

    assert (scenarios["spending_brl"] <= 500 + TOL).all()

    assert (scenarios["acquired_leads"] <= 150).all()


def test_regional_research_report():

    ranking = read_report(
        "regional_research_priorities.csv"
    )

    pilots = read_report(
        "regional_pilot_scenarios.csv"
    )

    assert len(ranking) == 27
    assert ranking["state"].is_unique

    expected_states = set(
        "AC AL AP AM BA CE DF ES GO MA MT MS MG "
        "PA PB PR PE PI RJ RN RS RO RR SC SP SE TO"
        .split()
    )

    assert set(ranking["state"]) == expected_states

    assert set(ranking["research_priority"]) == set(
        range(1, 28)
    )

    for (budget, capacity), group in pilots.groupby([
        "research_budget_brl",
        "research_capacity"
    ]):

        assert group["state"].is_unique

        assert group["research_cost_brl"].sum() <= (
            budget + TOL
        )

        assert len(group) <= capacity

        assert set(group["state"]).issubset(
            expected_states
        )

        assert group["decision"].eq(
            "market_research_only"
        ).all()
