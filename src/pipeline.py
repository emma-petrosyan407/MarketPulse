# MarketPulse 2.1
# Integrated Pipeline Orchestrator

import argparse
from time import perf_counter

from src.database import get_connection
from src.load_raw import load_raw_data
from src.transform import transform_commercial_data
from src.transform_geography import transform_geography
from src.quality_checks import run_quality_monitor
from src.marketing_quality import run_marketing_quality_monitor

from src.load_marketing import (
    load_marketing,
    row_count,
    DATASETS as MARKETING_DATASETS
)


COMMERCIAL_TABLES = [
    "categories",
    "customers",
    "sellers",
    "products",
    "orders",
    "order_items",
    "payments",
    "reviews"
]


def validate_database():

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT current_database()")

            if cur.fetchone()[0] != "marketpulse":
                raise RuntimeError("Wrong database")


def validate_empty_database():

    raw_tables = (
        COMMERCIAL_TABLES
        + ["geolocation"]
        + list(MARKETING_DATASETS)
    )

    core_tables = (
        COMMERCIAL_TABLES
        + ["geolocation_zip"]
        + list(MARKETING_DATASETS)
    )

    with get_connection() as conn:
        with conn.cursor() as cur:

            for schema, tables in [
                ("raw", raw_tables),
                ("core", core_tables)
            ]:

                for table in tables:

                    if row_count(cur, schema, table) != 0:
                        raise RuntimeError(
                            f"{schema}.{table} is not empty. "
                            "Use check mode instead."
                        )


def run_stage(name, function):

    print("\n" + "=" * 50)
    print(f"STAGE: {name}")
    print("=" * 50)

    started = perf_counter()

    function()

    elapsed = perf_counter() - started

    print(f"STAGE COMPLETED: {name}")
    print(f"Execution time: {elapsed:.2f} seconds")


def run_pipeline(mode="check"):

    started = perf_counter()

    print("=" * 50)
    print("MARKETPULSE 2.1")
    print("Integrated Data Pipeline")
    print(f"Mode: {mode.upper()}")
    print("=" * 50)

    try:

        validate_database()

        if mode == "load":

            validate_empty_database()

            run_stage(
                "RAW DATA LOAD",
                load_raw_data
            )

            run_stage(
                "COMMERCIAL TRANSFORMATION",
                transform_commercial_data
            )

            run_stage(
                "GEOGRAPHIC TRANSFORMATION",
                transform_geography
            )

            run_stage(
                "MARKETING DATA LOAD",
                load_marketing
            )

        run_stage(
            "COMMERCIAL QUALITY MONITORING",
            run_quality_monitor
        )

        run_stage(
            "MARKETING QUALITY MONITORING",
            run_marketing_quality_monitor
        )

    except (Exception, SystemExit):

        print("\nPIPELINE FAILED")
        raise

    elapsed = perf_counter() - started

    print("\n" + "=" * 50)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print(f"Total execution time: {elapsed:.2f} seconds")
    print("=" * 50)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="MarketPulse Data Pipeline"
    )

    parser.add_argument(
        "--mode",
        choices=["check", "load"],
        default="check"
    )

    args = parser.parse_args()

    run_pipeline(args.mode)
