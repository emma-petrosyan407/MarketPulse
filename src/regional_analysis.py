# MarketPulse
# Regional Demand and Supply Intelligence

import json
from pathlib import Path

import pandas as pd

from src.database import get_connection


REPORTS = Path("reports")
YEAR = 2017


def validate_marts(cur):

    cur.execute("""
        SELECT
            year,
            COUNT(*) AS regions,
            SUM(demand_gmv),
            SUM(supply_gmv)
        FROM mart.regional_performance
        GROUP BY year
        ORDER BY year
    """)

    rows = cur.fetchall()

    if {r[0] for r in rows} != {2016, 2017, 2018}:
        raise ValueError("Unexpected year coverage")

    for year, regions, demand, supply in rows:

        if regions != 27 or demand != supply:
            raise ValueError("Regional reconciliation failed")

    cur.execute("""
        SELECT
            (
                SELECT SUM(i.price)
                FROM core.order_items i
                JOIN core.orders o
                    ON i.order_id = o.order_id
                WHERE o.order_status = 'delivered'
                    AND o.order_purchase_timestamp
                        >= DATE '2016-01-01'
                    AND o.order_purchase_timestamp
                        < DATE '2019-01-01'
            ),
            (
                SELECT SUM(demand_gmv)
                FROM mart.regional_performance
            ),
            (
                SELECT SUM(supply_gmv)
                FROM mart.regional_performance
            ),
            (
                SELECT SUM(gmv)
                FROM mart.regional_trade_flows
            )
    """)

    totals = cur.fetchone()

    if None in totals or len(set(totals)) != 1:
        raise ValueError("Financial reconciliation failed")

    print("PASS: Regional coverage")
    print("PASS: Financial reconciliation")
    print("Delivered GMV:", totals[0])

    cur.execute("""
        SELECT COUNT(DISTINCT DATE_TRUNC(
            'month', order_purchase_timestamp
        ))
        FROM core.orders
        WHERE order_purchase_timestamp >= DATE '2017-01-01'
            AND order_purchase_timestamp < DATE '2018-01-01'
    """)

    if cur.fetchone()[0] != 12:
        raise ValueError("Incomplete monthly coverage")

    print("PASS: All 12 months of 2017 present")


def fetch_dataframe(cur, query):

    cur.execute(query, (YEAR,))

    return pd.DataFrame(
        cur.fetchall(),
        columns=[col.name for col in cur.description]
    )


def get_data():

    with get_connection() as conn:
        with conn.cursor() as cur:

            validate_marts(cur)

            regions = fetch_dataframe(cur, """
                SELECT *
                FROM mart.regional_performance
                WHERE year = %s
                ORDER BY state
            """)

            flows = fetch_dataframe(cur, """
                SELECT *
                FROM mart.regional_trade_flows
                WHERE year = %s
                ORDER BY seller_state, buyer_state
            """)

    return regions, flows


def run_analysis():

    regions, flows = get_data()

    for col in ["demand_gmv", "supply_gmv"]:
        regions[col] = regions[col].astype(float)

    flows["gmv"] = flows["gmv"].astype(float)

    total_gmv = regions["demand_gmv"].sum()

    if total_gmv <= 0:
        raise ValueError("Invalid total GMV")

    interstate = flows[
        flows["seller_state"] != flows["buyer_state"]
    ]

    inbound = interstate.groupby(
        "buyer_state"
    )["gmv"].sum()

    outbound = interstate.groupby(
        "seller_state"
    )["gmv"].sum()

    regions["inbound_gmv"] = (
        regions["state"].map(inbound).fillna(0)
    )

    regions["outbound_gmv"] = (
        regions["state"].map(outbound).fillna(0)
    )

    regions["net_inflow"] = (
        regions["inbound_gmv"]
        - regions["outbound_gmv"]
    )

    regions["demand_share"] = (
        regions["demand_gmv"] / total_gmv
    )

    regions["supply_share"] = (
        regions["supply_gmv"] / total_gmv
    )

    demand = regions["demand_gmv"].where(
        regions["demand_gmv"] > 0
    )

    regions["local_supply_pct"] = (
        100 * (demand - regions["inbound_gmv"])
        / demand
    )

    if abs(regions["net_inflow"].sum()) > 0.01:
        raise ValueError("Trade balance reconciliation failed")

    print("PASS: Interstate trade reconciliation")

    report = {
        "year": YEAR,
        "regions": int(len(regions)),
        "total_gmv": float(total_gmv),
        "total_orders": int(regions["orders"].sum()),
        "active_sellers": int(
            regions["active_sellers"].sum()
        ),
        "demand_hhi": float(
            (regions["demand_share"] ** 2).sum()
        ),
        "supply_hhi": float(
            (regions["supply_share"] ** 2).sum()
        ),
        "top_5_demand_share_pct": float(
            100 * regions["demand_share"].nlargest(5).sum()
        ),
        "top_5_supply_share_pct": float(
            100 * regions["supply_share"].nlargest(5).sum()
        ),
        "interstate_gmv_pct": float(
            100 * interstate["gmv"].sum() / total_gmv
        )
    }

    REPORTS.mkdir(exist_ok=True)

    regions.to_csv(
        REPORTS / "regional_performance_2017.csv",
        index=False
    )

    flows.to_csv(
        REPORTS / "regional_trade_flows_2017.csv",
        index=False
    )

    with open(
        REPORTS / "regional_analysis.json",
        "w", encoding="utf-8"
    ) as f:

        json.dump(report, f, indent=4, allow_nan=False)

    print("=" * 50)
    print("REGIONAL ECONOMIC ANALYSIS")

    for key, value in report.items():
        print(f"{key}: {value}")

    print("-" * 50)
    print("TOP 5 NET INFLOW REGIONS")

    columns = [
        "state",
        "net_inflow",
        "local_supply_pct"
    ]

    print(
        regions.nlargest(5, "net_inflow")[columns]
        .round(2)
        .to_string(index=False)
    )

    print("-" * 50)
    print("REGIONAL ANALYSIS COMPLETED")


if __name__ == "__main__":
    run_analysis()
