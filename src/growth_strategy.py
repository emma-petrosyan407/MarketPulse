# MarketPulse
# Marketing Acquisition and Regional Expansion

from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

from src.decision_parameters import load_data, CUTOFF
from src.resource_allocation import solve_optimization


REPORTS = Path("reports")
MARKETING = Path("data/external/marketing_funnel")

DEAL_HORIZON = 60
GMV_HORIZON = 60

MIN_LEADS = 20
MIN_DEALS = 5

ACQUISITION_BUDGET = 500.0
LEAD_CAPACITY = 150
CONTRIBUTION_RATE = 0.15

CPL_GRID = [2.0, 5.0, 10.0]

SCENARIOS = {
    "conservative": 0.75,
    "base": 1.0,
    "optimistic": 1.25
}


def build_acquisition_cohort():

    leads = pd.read_csv(
        MARKETING /
        "olist_marketing_qualified_leads_dataset.csv",
        dtype={"mql_id": str}
    )

    deals = pd.read_csv(
        MARKETING / "olist_closed_deals_dataset.csv",
        dtype={"mql_id": str, "seller_id": str}
    )

    commercial = load_data()

    for frame, key in [
        (leads, "mql_id"),
        (deals, "mql_id")
    ]:

        if frame[key].isna().any():
            raise ValueError(f"Missing key: {key}")

        if frame[key].duplicated().any():
            raise ValueError(f"Duplicate key: {key}")

    leads["first_contact_date"] = pd.to_datetime(
        leads["first_contact_date"],
        errors="raise"
    )

    deals["won_date"] = pd.to_datetime(
        deals["won_date"],
        errors="raise"
    )

    if leads["first_contact_date"].isna().any():
        raise ValueError("Missing contact dates")

    if deals["won_date"].isna().any():
        raise ValueError("Missing deal dates")

    # Restrict the cohort to comparable observation
    # windows for deal closing and commercial GMV.

    start = deals["won_date"].min().normalize()

    end = CUTOFF - pd.Timedelta(
        days=DEAL_HORIZON + GMV_HORIZON
    )

    leads = leads.loc[
        leads["first_contact_date"].between(start, end)
    ].copy()

    if leads.empty:
        raise ValueError("Empty acquisition cohort")

    leads["origin"] = (
        leads["origin"]
        .fillna("unknown")
        .astype(str)
        .str.strip()
        .str.lower()
        .replace("", "unknown")
    )

    cohort = leads.merge(
        deals[["mql_id", "seller_id", "won_date"]],
        on="mql_id",
        how="left",
        validate="one_to_one"
    )

    elapsed = (
        cohort["won_date"]
        - cohort["first_contact_date"]
    )

    cohort["chronology_anomaly"] = (
        elapsed < pd.Timedelta(0)
    )

    cohort["converted"] = (
        elapsed.between(
            pd.Timedelta(0),
            pd.Timedelta(days=DEAL_HORIZON)
        )
    )

    # Prevent duplicated seller attribution.

    duplicated_sellers = set(
        deals.loc[
            deals["seller_id"].duplicated(keep=False),
            "seller_id"
        ].dropna()
    )

    commercial = commercial[[
        "seller_id", "won_date", "gmv_brl"
    ]].rename(columns={
        "won_date": "commercial_won_date"
    })

    cohort = cohort.merge(
        commercial,
        on="seller_id",
        how="left",
        validate="many_to_one"
    )

    cohort["valid_commercial_match"] = (
        cohort["seller_id"].notna()
        & ~cohort["seller_id"].isin(duplicated_sellers)
        & cohort["gmv_brl"].notna()
        & cohort["won_date"].eq(
            cohort["commercial_won_date"]
        )
    )

    cohort["missing_outcome"] = (
        cohort["converted"]
        & ~cohort["valid_commercial_match"]
    )

    cohort["observed_gmv"] = np.where(
        ~cohort["converted"],
        0.0,
        np.where(
            cohort["valid_commercial_match"],
            cohort["gmv_brl"],
            np.nan
        )
    )

    cohort["activated"] = (
        cohort["observed_gmv"] > 0
    )

    print("COHORT START:", start.date())
    print("COHORT END:", end.date())
    print("Eligible leads:", len(cohort))

    print(
        "Chronology anomalies:",
        int(cohort["chronology_anomaly"].sum())
    )

    print(
        "Missing commercial outcomes:",
        int(cohort["missing_outcome"].sum())
    )

    return cohort


def channel_economics(cohort):

    rows = []

    for channel, group in cohort.groupby("origin"):

        n = len(group)

        converted = int(group["converted"].sum())

        missing = int(
            group["missing_outcome"].sum()
        )

        anomalies = int(
            group["chronology_anomaly"].sum()
        )

        active = int(group["activated"].sum())

        total_gmv = group["observed_gmv"].sum()

        p_deal = converted / n

        complete = missing == 0 and anomalies == 0

        p_activation = (
            active / converted
            if converted and complete
            else np.nan
        )

        conditional_gmv = (
            total_gmv / active
            if active and complete
            else np.nan
        )

        mean_gmv = (
            total_gmv / n
            if complete else np.nan
        )

        if complete and active:

            np.testing.assert_allclose(
                p_deal * p_activation * conditional_gmv,
                mean_gmv,
                atol=1e-8
            )

        eligible = (
            n >= MIN_LEADS
            and converted >= MIN_DEALS
            and complete
        )

        rows.append({
            "channel": channel,
            "historical_leads": n,
            "closed_deals_60d": converted,
            "activated_sellers_60d": active,
            "missing_commercial_outcomes": missing,
            "chronology_anomalies": anomalies,
            "deal_conversion": p_deal,
            "activation_given_deal": p_activation,
            "conditional_gmv_brl": conditional_gmv,
            "observed_gmv_lower_bound_brl": total_gmv,
            "gmv_per_lead_brl": mean_gmv,
            "break_even_cpl_brl":
                CONTRIBUTION_RATE * mean_gmv,
            "optimization_eligible": eligible
        })

    result = pd.DataFrame(rows)

    if result["historical_leads"].sum() != len(cohort):
        raise ValueError("Lead reconciliation failed")

    if result["closed_deals_60d"].sum() != (
        cohort["converted"].sum()
    ):
        raise ValueError("Deal reconciliation failed")

    return result


def optimize_acquisition(channels):

    sample = channels.loc[
        channels["optimization_eligible"]
    ].sort_values("channel").reset_index(drop=True)

    if sample.empty:
        print("WARNING: No eligible acquisition channels")
        return pd.DataFrame(), pd.DataFrame()

    names = sample["channel"].to_numpy()

    caps = sample[
        "historical_leads"
    ].to_numpy(dtype=int)

    gmv = sample[
        "gmv_per_lead_brl"
    ].to_numpy(dtype=float)

    conversion = sample[
        "deal_conversion"
    ].to_numpy(dtype=float)

    settings = {
        "budget_brl": ACQUISITION_BUDGET,
        "manager_capacity": LEAD_CAPACITY
    }

    rows = []
    decisions = []

    for cpl in CPL_GRID:

        costs = np.full(len(sample), cpl)

        data = {
            "groups": names,
            "cost": costs,
            "cap": caps,
            "gmv": gmv,
            "contribution":
                CONTRIBUTION_RATE * gmv - costs
        }

        # Choose allocation in the base scenario.

        x = solve_optimization(
            data,
            settings,
            "contribution",
            integer=True
        )

        spending = float(x @ costs)

        for channel, quantity in zip(names, x):

            decisions.append({
                "support_cost_per_lead_brl": cpl,
                "channel": channel,
                "acquired_leads": int(quantity)
            })

        # Evaluate the same fixed decision
        # under alternative economic conditions.

        for scenario, multiplier in SCENARIOS.items():

            scenario_gmv = float(x @ gmv) * multiplier

            net = (
                CONTRIBUTION_RATE * scenario_gmv
                - spending
            )

            rows.append({
                "cpl_brl": cpl,
                "scenario": scenario,
                "gmv_yield_multiplier": multiplier,
                "acquired_leads": int(x.sum()),
                "spending_brl": spending,
                "unused_budget_brl":
                    ACQUISITION_BUDGET - spending,
                "expected_deals_at_historical_rate":
                    float(x @ conversion),
                "associated_gmv_brl": scenario_gmv,
                "net_contribution_brl": net,
                "no_acquisition_benchmark_brl": 0.0
            })

            if scenario == "base" and net < -1e-6:
                raise ValueError(
                    "Solution worse than no acquisition"
                )

    return pd.DataFrame(rows), pd.DataFrame(decisions)


def find_regional_ranking():

    score_columns = [
        "baseline_score",
        "base_score",
        "opportunity_index",
        "opportunity_score",
        "regional_opportunity_index",
        "opportunity_index_base",
        "score_base",
        "score"
    ]

    state_columns = [
        "state", "state_code", "uf"
    ]

    rank_columns = [
        "baseline_rank", "base_rank",
        "rank_base", "rank"
    ]

    candidates = sorted(
        REPORTS.glob("*opportunity*.csv"),
        key=lambda p: (
            "ranking" not in p.stem,
            p.name
        )
    )

    for path in candidates:

        df = pd.read_csv(path)

        if "scenario" in df.columns:

            base = df["scenario"].astype(str).str.lower()

            if base.isin(["base", "baseline"]).any():

                df = df.loc[
                    base.isin(["base", "baseline"])
                ].copy()

        state = next(
            (c for c in state_columns if c in df.columns),
            None
        )

        score = next(
            (c for c in score_columns if c in df.columns),
            None
        )

        rank = next(
            (c for c in rank_columns if c in df.columns),
            None
        )

        if state is None or (
            score is None and rank is None
        ):
            continue

        states = df[state].astype(str).str.upper()

        if (
            len(df) != 27
            or states.nunique() != 27
            or not states.str.fullmatch(
                "[A-Z]{2}"
            ).all()
        ):
            continue

        result = pd.DataFrame({
            "state": states
        })

        if score is not None:

            result["opportunity_score"] = pd.to_numeric(
                df[score], errors="coerce"
            )

            if not np.isfinite(
                result["opportunity_score"]
            ).all():
                continue

            result = result.sort_values(
                ["opportunity_score", "state"],
                ascending=[False, True]
            )

        else:

            result["source_rank"] = pd.to_numeric(
                df[rank], errors="coerce"
            )

            if not np.isfinite(
                result["source_rank"]
            ).all():
                continue

            if not result["source_rank"].between(
                1, 27
            ).all():
                continue

            result = result.sort_values(
                ["source_rank", "state"]
            )

        result = result.reset_index(drop=True)

        result["research_priority"] = (
            np.arange(len(result)) + 1
        )

        result["source_report"] = path.name
        result["source_metric"] = score or rank

        print("Regional source:", path.name)
        print("Regional ranking field:", score or rank)

        return result

    print(
        "WARNING: Regional ranking schema not recognized"
    )

    for path in candidates:

        print(
            path.name,
            list(pd.read_csv(path, nrows=0).columns)
        )

    return None


def regional_pilots(ranking):

    rows = []

    # Hypothetical research costs.
    # No regional revenue or ROI forecast.

    for budget, capacity in product(
        [300.0, 500.0],
        [3, 5]
    ):

        cost = 100.0

        slots = min(
            int(budget // cost),
            capacity,
            len(ranking)
        )

        selected = ranking.head(slots)

        for row in selected.itertuples(index=False):

            rows.append({
                "research_budget_brl": budget,
                "research_capacity": capacity,
                "state": row.state,
                "research_priority":
                    row.research_priority,
                "research_cost_brl": cost,
                "decision": "market_research_only"
            })

        if slots * cost > budget + 1e-6:
            raise ValueError(
                "Regional research budget exceeded"
            )

    return pd.DataFrame(rows)


def main():

    REPORTS.mkdir(exist_ok=True)

    cohort = build_acquisition_cohort()

    channels = channel_economics(cohort)

    acquisition, decisions = (
        optimize_acquisition(channels)
    )

    channels.to_csv(
        REPORTS / "acquisition_channel_economics.csv",
        index=False
    )

    acquisition.to_csv(
        REPORTS / "acquisition_scenarios.csv",
        index=False
    )

    decisions.to_csv(
        REPORTS / "acquisition_decisions.csv",
        index=False
    )

    print("=" * 65)
    print("CHANNEL ACQUISITION ECONOMICS")

    print(channels[[
        "channel",
        "historical_leads",
        "closed_deals_60d",
        "gmv_per_lead_brl",
        "break_even_cpl_brl",
        "optimization_eligible"
    ]].round(3).to_string(index=False))

    print("-" * 65)
    print("ACQUISITION SCENARIOS")

    if not acquisition.empty:

        print(acquisition[[
            "cpl_brl",
            "scenario",
            "acquired_leads",
            "associated_gmv_brl",
            "net_contribution_brl"
        ]].round(2).to_string(index=False))

    print("=" * 65)
    print("REGIONAL RESEARCH PRIORITIES")

    ranking = find_regional_ranking()

    if ranking is None:

        print("ACQUISITION ANALYSIS COMPLETED")
        print("REGIONAL INPUT REQUIRES REVIEW")
        return

    pilots = regional_pilots(ranking)

    ranking.to_csv(
        REPORTS / "regional_research_priorities.csv",
        index=False
    )

    pilots.to_csv(
        REPORTS / "regional_pilot_scenarios.csv",
        index=False
    )

    print(
        ranking[[
            "research_priority", "state"
        ]].head(10).to_string(index=False)
    )

    print("-" * 65)

    print("PASS: Lead and deal reconciliation")
    print("PASS: GMV decomposition")
    print("PASS: Resource constraints")
    print("PASS: Regional research budget")

    print("ASSUMPTIONS ARE ILLUSTRATIVE")
    print("GROWTH STRATEGY ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
