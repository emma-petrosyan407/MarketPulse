# MarketPulse
# Regional Economic Data Loader

import csv
from decimal import Decimal
from pathlib import Path

from src.database import get_connection
from src.prepare_ibge import STATE_CODES, YEARS


SOURCE = Path(
    "data/processed/ibge_regional_economics.csv"
)

DDL = Path(
    "sql/20_create_regional_economics.sql"
)


def read_regional_data():

    rows = []

    with SOURCE.open(
        encoding="utf-8", newline=""
    ) as f:

        for row in csv.DictReader(f):

            ibge_code = row["ibge_code"]
            state = row["state"]
            state_name = row["state_name"]
            year = int(row["year"])
            population = int(row["population"])
            gdp = Decimal(row["gdp_brl"])
            gdp_pc = Decimal(
                row["gdp_per_capita_brl"]
            )

            if STATE_CODES.get(ibge_code) != state:
                raise ValueError("Invalid state mapping")

            if year not in YEARS:
                raise ValueError("Unexpected year")

            if not state_name.strip():
                raise ValueError("Missing state name")

            if not gdp.is_finite() or not gdp_pc.is_finite():
                raise ValueError("Invalid GDP")

            if min(population, gdp, gdp_pc) <= 0:
                raise ValueError("Non-positive indicator")

            if abs(
                gdp / population - gdp_pc
            ) > Decimal("0.01"):

                raise ValueError(
                    "GDP per capita reconciliation failed"
                )

            rows.append((
                ibge_code,
                state,
                state_name,
                year,
                population,
                gdp,
                gdp_pc
            ))

    expected_keys = {
        (state, year)
        for state in STATE_CODES.values()
        for year in YEARS
    }

    actual_keys = {
        (row[1], row[3])
        for row in rows
    }

    if len(rows) != len(expected_keys):
        raise ValueError("Unexpected record count")

    if actual_keys != expected_keys:
        raise ValueError("Incomplete regional coverage")

    print(f"PASS: Source records | {len(rows)}")
    print("PASS: Regional coverage")
    print("PASS: GDP per capita reconciliation")

    return rows


def load_regional_data():

    rows = read_regional_data()

    with get_connection() as conn:

        with conn.cursor() as cur:

            cur.execute("SELECT current_database()")

            if cur.fetchone()[0] != "marketpulse":
                raise RuntimeError("Wrong database")

            cur.execute(
                DDL.read_text(encoding="utf-8")
            )

            cur.executemany("""
                INSERT INTO core.regional_economics (
                    ibge_code,
                    state,
                    state_name,
                    year,
                    population,
                    gdp_brl,
                    gdp_per_capita_brl
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)

                ON CONFLICT (state, year)
                DO UPDATE SET
                    ibge_code = EXCLUDED.ibge_code,
                    state_name = EXCLUDED.state_name,
                    population = EXCLUDED.population,
                    gdp_brl = EXCLUDED.gdp_brl,
                    gdp_per_capita_brl =
                        EXCLUDED.gdp_per_capita_brl
            """, rows)

            cur.execute("""
                SELECT
                    ibge_code,
                    state,
                    state_name,
                    year,
                    population,
                    gdp_brl,
                    gdp_per_capita_brl
                FROM core.regional_economics
                WHERE year BETWEEN 2016 AND 2018
            """)

            database_rows = cur.fetchall()

            if set(database_rows) != set(rows):
                raise RuntimeError(
                    "Database reconciliation failed"
                )

            print("PASS: Database reconciliation")

            cur.execute("""
                SELECT
                    year,
                    COUNT(*) AS regions,
                    SUM(population) AS population,
                    ROUND(
                        SUM(gdp_brl) / SUM(population),
                        2
                    ) AS gdp_per_capita
                FROM core.regional_economics
                WHERE year BETWEEN 2016 AND 2018
                GROUP BY year
                ORDER BY year
            """)

            summary = cur.fetchall()

        conn.commit()

    print("-" * 50)
    print("REGIONAL ECONOMIC DATA SUMMARY")

    for year, regions, population, gdp_pc in summary:

        print(
            f"{year} | "
            f"Regions: {regions} | "
            f"Population: {population:,} | "
            f"GDP per capita: {gdp_pc:,.2f} BRL"
        )

    print("-" * 50)
    print("IBGE LOAD COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    load_regional_data()
