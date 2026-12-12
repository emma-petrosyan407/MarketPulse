# MarketPulse 2.0
# Automated RAW data loader

import csv
from psycopg import sql

from src.config import RAW_DATA_DIR
from src.database import get_connection


DATASETS = {
    "customers": (
        "olist_customers_dataset.csv", 99441
    ),
    "orders": (
        "olist_orders_dataset.csv", 99441
    ),
    "order_items": (
        "olist_order_items_dataset.csv", 112650
    ),
    "payments": (
        "olist_order_payments_dataset.csv", 103886
    ),
    "reviews": (
        "olist_order_reviews_dataset.csv", 99224
    ),
    "products": (
        "olist_products_dataset.csv", 32951
    ),
    "sellers": (
        "olist_sellers_dataset.csv", 3095
    ),
    "geolocation": (
        "olist_geolocation_dataset.csv", 1000163
    ),
    "categories": (
        "product_category_name_translation.csv", 71
    )
}


def load_raw_data():

    total_rows = 0

    # Check that all source files exist
    for filename, _ in DATASETS.values():
        path = RAW_DATA_DIR / filename

        if not path.is_file():
            raise FileNotFoundError(path)

    with get_connection() as conn:
        with conn.cursor() as cur:

            cur.execute("SELECT current_database()")

            if cur.fetchone()[0] != "marketpulse":
                raise RuntimeError("Wrong database")

            for table, (filename, expected_rows) in DATASETS.items():

                path = RAW_DATA_DIR / filename
                target = sql.Identifier("raw", table)

                print(f"Loading {filename}...")

                # Validate CSV header
                with path.open(
                    encoding="utf-8-sig",
                    newline=""
                ) as file:
                    header = next(csv.reader(file))

                cur.execute("""
                    SELECT column_name
                    FROM information_schema.columns
                    WHERE table_schema = 'raw'
                      AND table_name = %s
                    ORDER BY ordinal_position
                """, (table,))

                db_columns = [
                    row[0] for row in cur.fetchall()
                ]

                if header != db_columns:
                    raise ValueError(
                        f"Column mismatch: {table}"
                    )

                # Prevent accidental duplicate loading
                cur.execute(
                    sql.SQL("SELECT COUNT(*) FROM {}")
                    .format(target)
                )

                if cur.fetchone()[0] != 0:
                    raise RuntimeError(
                        f"Table raw.{table} is not empty"
                    )

                # Bulk load CSV into PostgreSQL
                copy_query = sql.SQL(
                    "COPY {} FROM STDIN "
                    "WITH (FORMAT CSV, HEADER TRUE)"
                ).format(target)

                with path.open("rb") as file:
                    with cur.copy(copy_query) as copy:
                        while chunk := file.read(65536):
                            copy.write(chunk)

                # Validate loaded row count
                cur.execute(
                    sql.SQL("SELECT COUNT(*) FROM {}")
                    .format(target)
                )

                actual_rows = cur.fetchone()[0]

                if actual_rows != expected_rows:
                    raise ValueError(
                        f"Row count mismatch: {table}"
                    )

                total_rows += actual_rows

                print(
                    f"PASS: raw.{table} | "
                    f"{actual_rows:,} rows"
                )

    print("-" * 50)
    print("RAW LOAD COMPLETED SUCCESSFULLY")
    print(f"Total tables: {len(DATASETS)}")
    print(f"Total rows: {total_rows:,}")


if __name__ == "__main__":
    load_raw_data()
