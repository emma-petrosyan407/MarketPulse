# MarketPulse
# Decision Intelligence Engine Documentation

from pathlib import Path
import json
import subprocess
import sys
from importlib.metadata import version

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPORTS = Path("reports")
DOCS = Path("docs")
FIGURES = REPORTS / "figures"
CONFIG = DOCS / "decision_scenarios.json"


def read_report(name):

    path = REPORTS / name

    if not path.exists():
        raise FileNotFoundError(path)

    return pd.read_csv(path)


def markdown_table(df):

    def fmt(value):

        if pd.isna(value):
            return "N/A"

        if isinstance(value, (float, np.floating)):
            return f"{value:.4f}"

        return str(value).replace("|", "/")

    lines = [
        "| " + " | ".join(map(str, df.columns)) + " |",
        "| " + " | ".join(["---"] * len(df.columns)) + " |"
    ]

    for row in df.itertuples(index=False, name=None):

        lines.append(
            "| " + " | ".join(fmt(v) for v in row) + " |"
        )

    return "\n".join(lines)


def verify_configuration(config):

    for name in [
        "allocation_risk_assumptions.json",
        "robust_allocation_assumptions.json"
    ]:

        metadata = json.loads(
            (REPORTS / name).read_text(encoding="utf-8")
        )

        if metadata["configuration"] != config:

            raise ValueError(
                f"Configuration mismatch: {name}"
            )

    print("PASS: Configuration reconciliation")


def run_tests():

    result = subprocess.run(
        [
            sys.executable,
            "-m", "pytest",
            "tests/test_decision_engine.py",
            "-q", "--tb=short"
        ],
        capture_output=True,
        text=True
    )

    print(result.stdout)

    if result.returncode != 0:

        print(result.stderr)

        raise RuntimeError(
            "Decision Engine tests failed"
        )

    return result.stdout.strip()


def create_figures(robust, break_even):

    FIGURES.mkdir(parents=True, exist_ok=True)

    sample = robust.loc[
        robust["variant"] == "illustrative_cost_5"
    ].copy()

    sample = sample.sort_values("expected_net_brl")

    y = np.arange(len(sample))

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.barh(
        y - 0.18,
        sample["expected_net_brl"],
        height=0.35,
        label="Expected net contribution"
    )

    ax.barh(
        y + 0.18,
        -sample["cvar_95_loss_brl"],
        height=0.35,
        label="Worst 5% mean net contribution"
    )

    ax.set_yticks(y, labels=sample["strategy"])
    ax.axvline(0, color="gray", linestyle="--")
    ax.set_xlabel("BRL")

    ax.set_title(
        "MarketPulse | Risk and Return Trade-off"
        "\nIllustrative support cost: 5 BRL"
    )

    ax.legend()
    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        FIGURES / "decision_risk_return.png",
        dpi=200
    )

    plt.close(fig)

    pivot = break_even.pivot(
        index="group",
        columns="scenario",
        values="break_even_cost_brl"
    )

    pivot = pivot[
        ["conservative", "base", "optimistic"]
    ]

    pivot = pivot.sort_values("base")

    fig, ax = plt.subplots(figsize=(11, 6))

    pivot.plot.barh(ax=ax)

    ax.set_xlabel("Break-even support cost (BRL)")

    ax.set_title(
        "MarketPulse | Seller Support Economics"
    )

    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        FIGURES / "decision_break_even.png",
        dpi=200
    )

    plt.close(fig)


def create_card(config, test_output):

    parameters = read_report(
        "decision_channel_parameters.csv"
    )

    strategies = read_report(
        "allocation_strategy_comparison.csv"
    )

    risk = read_report(
        "allocation_risk_summary.csv"
    )

    robust = read_report(
        "robust_allocation_summary.csv"
    )

    frontier = read_report(
        "allocation_pareto_frontier.csv"
    )

    break_even = read_report(
        "allocation_break_even.csv"
    )

    sensitivity = read_report(
        "allocation_cost_effect_sensitivity.csv"
    )

    acquisition = read_report(
        "acquisition_channel_economics.csv"
    )

    acquisition_scenarios = read_report(
        "acquisition_scenarios.csv"
    )

    regional = read_report(
        "regional_research_priorities.csv"
    )

    pilots = read_report(
        "regional_pilot_scenarios.csv"
    )

    oracle = read_report(
        "allocation_scenario_oracle.csv"
    )

    financial_optima = oracle.loc[
        (oracle["variant"] == "original_config")
        & (oracle["strategy"] == "milp_contribution")
    ]

    base = strategies.loc[
        strategies["scenario"] == "base"
    ]

    frontier_summary = frontier.groupby(
        "variant", as_index=False
    ).agg(
        efficient_points=("point_id", "size"),
        max_extra_gmv=("incremental_gmv_brl", "max"),
        min_net=("net_contribution_brl", "min"),
        max_net=("net_contribution_brl", "max")
    )

    break_even_summary = break_even.groupby(
        "scenario", as_index=False
    ).agg(
        best_break_even_cost=("break_even_cost_brl", "max")
    )

    sensitivity_table = sensitivity.pivot(
        index="support_cost_brl",
        columns="effect_multiplier",
        values="net_contribution_brl"
    ).reset_index()

    risk_columns = [
        "variant",
        "strategy",
        "supported_sellers",
        "expected_net_brl",
        "probability_of_loss_pct",
        "net_p5_brl",
        "cvar_95_loss_brl"
    ]

    risk_metadata = json.loads(
        (REPORTS / "allocation_risk_assumptions.json")
        .read_text(encoding="utf-8")
    )

    robust_metadata = json.loads(
        (REPORTS / "robust_allocation_assumptions.json")
        .read_text(encoding="utf-8")
    )

    zero_optimum = (
        financial_optima["supported_sellers"].eq(0).all()
        and len(financial_optima) == 3
    )

    if zero_optimum:

        main_finding = (
            "Under the current configuration, "
            "no additional seller support maximizes "
            "financial contribution in all three "
            "deterministic scenarios."
        )

    else:

        main_finding = (
            "The financially optimal support allocation "
            "depends on the scenario. See the table below."
        )

    sections = [

        "# MarketPulse | Decision Engine Card",

        "**Version:** 1.0\n\n"
        "**Status:** Research and scenario planning only.\n\n"
        "**Production approval:** Not granted.\n\n"
        "**Currency:** BRL.",

        "## 1. Executive Summary",

        main_finding,

        markdown_table(financial_optima[[
            "scenario",
            "supported_sellers",
            "spending_brl",
            "net_contribution_brl"
        ]]),

        "## 2. Business Objective",

        "Allocate limited marketplace resources between "
        "seller support, seller acquisition and regional "
        "market research. These are separate decisions "
        "with distinct economic assumptions.",

        "## 3. Historical Data",

        "Sources: Olist E-Commerce, Olist Marketing Funnel "
        "and IBGE regional economic statistics.\n\n"
        "Seller support is based on historical group "
        "statistics over a 60-day post-deal horizon.",

        markdown_table(parameters[[
            "group",
            "historical_sellers",
            "historical_active",
            "activation_rate",
            "smoothed_activation",
            "smoothed_conditional_gmv",
            "scenario_base_gmv",
            "largest_seller_share_pct"
        ]]),

        "## 4. Scenario Assumptions",

        "Support costs, intervention effects, budgets "
        "and contribution rates are illustrative inputs, "
        "not observed financial or experimental data.",

        "```json\n"
        + json.dumps(config, indent=2)
        + "\n```",

        "The cost-5 experiment changes support cost "
        "to 5 BRL per seller without altering the "
        "original configuration file.",

        "## 5. Mathematical Framework",

        "Expected GMV is decomposed into activation "
        "probability and conditional positive GMV.\n\n"
        "Incremental contribution equals incremental "
        "GMV multiplied by the assumed contribution "
        "rate minus intervention costs.\n\n"
        "Decision variables are bounded by budget, "
        "manager capacity and group availability. "
        "The zero-spending allocation is feasible.",

        "## 6. Deterministic Strategy Benchmark",

        markdown_table(base[[
            "variant",
            "strategy",
            "supported_sellers",
            "spending_brl",
            "incremental_gmv_brl",
            "net_contribution_brl"
        ]]),

        "LP solutions provide theoretical upper bounds. "
        "Integer solutions represent feasible seller counts.",

        "## 7. Monte Carlo Risk Analysis",

        markdown_table(risk[risk_columns]),

        f"Simulations per strategy: "
        f"{risk_metadata['simulations']}.\n\n"
        "Historical uncertainty is represented by "
        "within-group seller bootstrap. Intervention "
        "effects follow illustrative triangular "
        "distributions with shared scenario severity.\n\n"
        "Reported loss probabilities are conditional "
        "scenario frequencies, not calibrated predictions "
        "of actual business losses.",

        "## 8. Robust Optimization",

        "Methods: Expected Value, Maximin, Minimax Regret "
        "and Mean-CVaR.",

        markdown_table(robust[
            risk_columns + [
                "worst_scenario_net_brl",
                "max_regret_brl"
            ]
        ]),

        f"Optimization draws: "
        f"{robust_metadata['optimization_draws']}.\n\n"
        f"Evaluation draws: "
        f"{robust_metadata['evaluation_draws']}.\n\n"
        "Separate random draws reduce simulation-specific "
        "overfitting but do not provide independent "
        "empirical validation.",

        "![Risk-return comparison]"
        "(../reports/figures/decision_risk_return.png)",

        "## 9. Multi-Objective Optimization",

        "The epsilon-constraint method approximates "
        "the integer Pareto frontier between GMV "
        "growth and financial contribution.",

        markdown_table(frontier_summary),

        "![Pareto frontier]"
        "(../reports/figures/allocation_pareto_frontier.png)",

        "## 10. Break-Even and Sensitivity Analysis",

        markdown_table(break_even_summary),

        "Optimal net contribution in BRL by support "
        "cost and intervention-effect multiplier:",

        markdown_table(sensitivity_table),

        "![Break-even support cost]"
        "(../reports/figures/decision_break_even.png)",

        "![Sensitivity heatmap]"
        "(../reports/figures/allocation_sensitivity_heatmap.png)",

        "## 11. Seller Acquisition Economics",

        markdown_table(acquisition[[
            "channel",
            "historical_leads",
            "closed_deals_60d",
            "missing_commercial_outcomes",
            "gmv_per_lead_brl",
            "break_even_cpl_brl",
            "optimization_eligible"
        ]]),

        markdown_table(acquisition_scenarios),

        "Acquisition scenarios combine a 60-day "
        "deal-closing window and a 60-day commercial "
        "window after closing. Incomplete outcomes "
        "are not treated as zero GMV for eligible channels.\n\n"
        "Historical commercial yield is not a causal "
        "estimate of incremental marketplace GMV.",

        "## 12. Regional Research Priorities",

        markdown_table(regional.head(10)),

        markdown_table(pilots),

        "The regional index prioritizes market research. "
        "It does not estimate regional investment returns. "
        "Its source metric, weights and stability must "
        "be reviewed before operational use.",

        "## 13. Automated Verification",

        "The test suite checks mathematical examples, "
        "resource constraints, edge cases, reproducibility "
        "and consistency of generated reports.",

        "```text\n" + test_output + "\n```",

        "Passing tests does not establish causal validity "
        "or commercial effectiveness.",

        "## 14. Limitations",

        "- No observed intervention costs or causal effects.\n"
        "- Limited historical commercial coverage.\n"
        "- Individual seller forecasts are not approved.\n"
        "- Constant marginal returns and no interactions.\n"
        "- Simplified group availability constraints.\n"
        "- Strong assumed dependence between effects.\n"
        "- No individual future-sales outcome simulation.\n"
        "- Fixed costs and contribution rates in Monte Carlo.\n"
        "- Potential temporal and channel selection bias.\n"
        "- Regional ranking is a heuristic research tool.\n"
        "- GMV must not be interpreted as platform profit.",

        "## 15. Business Recommendations",

        "Keep no support as a mandatory benchmark.\n\n"
        "Evaluate financial contribution separately "
        "from GMV growth.\n\n"
        "Measure actual support costs and acquisition "
        "costs before committing operating budgets.\n\n"
        "Use controlled pilot experiments to estimate "
        "incremental activation and GMV effects.\n\n"
        "Review downside risk and regret alongside "
        "expected contribution.\n\n"
        "Use regional scores to prioritize investigation, "
        "not to justify capital commitments.\n\n"
        "Avoid operational seller-level allocation until "
        "predictive and causal evidence is available.",

        "## 16. Reproducibility",

        "After preparing the upstream commercial dataset "
        "and regional opportunity reports, run:",

        "```bash\n"
        "python -m src.decision_parameters\n"
        "python -m src.resource_allocation\n"
        "python -m src.allocation_risk\n"
        "python -m src.robust_allocation\n"
        "python -m src.allocation_sensitivity\n"
        "python -m src.growth_strategy\n"
        "python -m pytest tests/test_decision_engine.py -q\n"
        "python -m src.decision_engine_card\n"
        "```",

        f"Python: {sys.version.split()[0]}\n\n"
        f"NumPy: {version('numpy')}\n\n"
        f"Pandas: {version('pandas')}\n\n"
        f"SciPy: {version('scipy')}\n\n"
        f"Matplotlib: {version('matplotlib')}\n\n"
        f"Pytest: {version('pytest')}"
    ]

    DOCS.mkdir(exist_ok=True)

    path = DOCS / "decision_engine_card.md"

    path.write_text(
        "\n\n".join(sections) + "\n",
        encoding="utf-8"
    )

    create_figures(robust, break_even)

    print("=" * 65)
    print("DECISION ENGINE EXECUTIVE SUMMARY")

    print(financial_optima[[
        "scenario",
        "supported_sellers",
        "net_contribution_brl"
    ]].round(2).to_string(index=False))

    print("-" * 65)
    print("ROBUST STRATEGIES: COST 5 BRL")

    print(robust.loc[
        robust["variant"] == "illustrative_cost_5",
        [
            "strategy",
            "expected_net_brl",
            "cvar_95_loss_brl"
        ]
    ].round(2).to_string(index=False))

    print("-" * 65)
    print("Historical seller groups:", len(parameters))

    print(
        "Eligible acquisition channels:",
        int(acquisition["optimization_eligible"].sum())
    )

    print("Regional coverage:", len(regional))
    print("Model card:", path)
    print("Status: RESEARCH ONLY")
    print("DECISION ENGINE CARD GENERATED SUCCESSFULLY")


def main():

    config = json.loads(
        CONFIG.read_text(encoding="utf-8")
    )

    verify_configuration(config)

    test_output = run_tests()

    create_card(config, test_output)


if __name__ == "__main__":
    main()
