# MarketPulse 2.1
# Regional Economic Data Preparation

import json
from pathlib import Path

import pandas as pd

from src.database import get_connection


SOURCE = Path("data/external/ibge")
OUTPUT = Path("data/processed")
REPORTS = Path("reports")

YEARS = {2016, 2017, 2018}

STATE_CODES = {
    "11": "RO",
    "12": "AC",
    "13": "AM",
    "14": "RR",
    "15": "PA",
    "16": "AP",
    "17": "TO",
    "21": "MA",
    "22": "PI",
    "23": "CE",
    "24": "RN",
    "25": "PB",
    "26": "PE",
    "27": "AL",
    "28": "SE",
    "29": "BA",
    "31": "MG",
    "32": "ES",
    "33": "RJ",
    "35": "SP",
    "41": "PR",
    "42": "SC",
    "43": "RS",
    "50": "MS",
    "51": "MT",
    "52": "GO",
    "53": "DF"
}


def load_dataset(name, variable, unit, value_name):

    path = SOURCE / f"{name}.json"

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    if not isinstance(data, list) or len(data) < 2:
        raise ValueError(f"Invalid API response: {name}")

    df = pd.DataFrame(data[1:])

    if set(df["D2C"]) != {variable}:
        raise ValueError(f"Unexpected variable: {name}")

    if set(df["NC"]) != {"3"}:
        raise ValueError(f"Unexpected geographic level: {name}")

    if set(df["MN"]) != {unit}:
        raise ValueError(
            f"Unexpected units: {df['MN'].unique()}"
        )

    df = df.rename(columns={
        "D1C": "ibge_code",
        "D1N": "state_name",
        "D3C": "year",
        "V": value_name
    })

    df = df[[
        "ibge_code",
        "state_name",
        "year",
        value_name
    ]].copy()

    df["year"] = df["year"].astype(int)

    df[value_name] = pd.to_numeric(
        df[value_name],
        errors="raise"
    )

    if df.isna().any().any():
        raise ValueError(f"Missing values: {name}")

    if (df[value_name] <= 0).any():
        raise ValueError(f"Non-positive values: {name}")

    if df.duplicated(["ibge_code", "year"]).any():
        raise ValueError(f"Duplicate keys: {name}")

    expected_keys = {
        (code, year)
        for code in STATE_CODES
        for year in YEARS
    }

    actual_keys = set(zip(
        df["ibge_code"],
        df["year"]
    ))

    if actual_keys != expected_keys:
        raise ValueError(f"Incomplete coverage: {name}")

    print(f"PASS: {name} | {len(df)} records")
    print(f"Unit: {unit}")

    return df


def validate_olist_states():

    with get_connection() as conn:
        with conn.cursor() as cur:

            cur.execute("""
                SELECT DISTINCT customer_state
                FROM core.customers

                UNION

                SELECT DISTINCT seller_state
                FROM core.sellers
            """)

            states = {row[0] for row in cur.fetchall()}

    known_states = set(STATE_CODES.values())

    unmatched = states - known_states

    if unmatched:
        raise ValueError(
            f"Unmatched Olist states: {unmatched}"
        )

    print("PASS: Olist state reconciliation")
    print(f"Observed Olist states: {len(states)}")

    return sorted(states)


def prepare_regional_data():

    population = load_dataset(
        name="population",
        variable="9324",
        unit="Pessoas",
        value_name="population"
    )

    gdp = load_dataset(
        name="gdp",
        variable="37",
        unit="Mil Reais",
        value_name="gdp_thousand_brl"
    )

    df = population.merge(
        gdp,
        on=["ibge_code", "year"],
        how="inner",
        validate="one_to_one",
        suffixes=("", "_gdp")
    )

    if len(df) != 81:
        raise ValueError("Unexpected merged row count")

    if not df["state_name"].eq(
        df["state_name_gdp"]
    ).all():
        raise ValueError("Inconsistent state names")

    df["state"] = df["ibge_code"].map(
        STATE_CODES
    )

    df["gdp_brl"] = (
        df["gdp_thousand_brl"] * 1000
    )

    df["gdp_per_capita_brl"] = (
        df["gdp_brl"] / df["population"]
    ).round(2)

    df = df[[
        "ibge_code",
        "state",
        "state_name",
        "year",
        "population",
        "gdp_brl",
        "gdp_per_capita_brl"
    ]].sort_values(["year", "state"])

    olist_states = validate_olist_states()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(exist_ok=True)

    df.to_csv(
        OUTPUT / "ibge_regional_economics.csv",
        index=False
    )

    report = {
        "source": "IBGE SIDRA",
        "population_table": 6579,
        "population_variable": 9324,
        "gdp_table": 5938,
        "gdp_variable": 37,
        "gdp_price_basis": "current prices",
        "gdp_unit": "BRL",
        "records": int(len(df)),
        "states": int(df["state"].nunique()),
        "years": sorted(YEARS),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_keys": int(
            df.duplicated(["state", "year"]).sum()
        ),
        "olist_states": len(olist_states),
        "unmatched_olist_states": 0
    }

    with open(
        REPORTS / "ibge_data_quality.json",
        "w", encoding="utf-8"
    ) as f:

        json.dump(report, f, indent=4)

    print("=" * 50)
    print("IBGE DATA QUALITY")

    for key, value in report.items():
        print(f"{key}: {value}")

    print("-" * 50)
    print("REGIONAL GDP PER CAPITA: 2017")

    ranking = df[df["year"] == 2017].sort_values(
        "gdp_per_capita_brl",
        ascending=False
    )

    print(
        ranking[[
            "state",
            "population",
            "gdp_per_capita_brl"
        ]].to_string(index=False)
    )

    print("-" * 50)
    print("IBGE PREPARATION COMPLETED")


if __name__ == "__main__":
    prepare_regional_data()
