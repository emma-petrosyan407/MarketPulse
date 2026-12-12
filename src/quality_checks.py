# MarketPulse 2.0
# Automated Data Quality Monitor

from psycopg import sql
from psycopg.types.json import Jsonb

from src.database import get_connection
from src.load_raw import DATASETS


def scalar(cur, query):
    cur.execute(query)
    return cur.fetchone()[0]


def row_count(cur, schema, table):
    return scalar(
        cur,
        sql.SQL("SELECT COUNT(*) FROM {}").format(
            sql.Identifier(schema, table)
        )
    )


def save_check(
    cur, run_id, table, name, status,
    affected_rows=None, details=None
):
    cur.execute("""
        INSERT INTO audit.quality_checks (
            run_id,
            table_name,
            check_name,
            status,
            affected_rows,
            details
        )
        VALUES (%s, %s, %s, %s, %s, %s)
    """, (
        run_id,
        table,
        name,
        status,
        affected_rows,
        Jsonb(details or {})
    ))

    print(f"{status}: {table} | {name}")

    return status


def compare(cur, run_id, table, name, actual, expected):

    status = "PASS" if actual == expected else "FAIL"

    return save_check(
        cur, run_id, table, name, status,
        details={
            "actual": str(actual),
            "expected": str(expected)
        }
    )


def check_orders(cur, run_id):

    rules = {
        "delivered_without_date": """
            order_status = 'delivered'
            AND order_delivered_customer_date IS NULL
        """,
        "carrier_before_approval": """
            order_delivered_carrier_date
                < order_approved_at
        """,
        "delivery_before_carrier": """
            order_delivered_customer_date
                < order_delivered_carrier_date
        """
    }

    statuses = []

    for name, condition in rules.items():

        # Conditions are fixed SQL rules defined above.
        cur.execute(f"""
            INSERT INTO audit.data_anomalies (
                run_id,
                table_name,
                anomaly_type,
                record_key,
                severity,
                description
            )
            SELECT
                %s,
                'core.orders',
                %s,
                jsonb_build_object('order_id', order_id),
                'MEDIUM',
                %s
            FROM core.orders
            WHERE {condition}
        """, (run_id, name, name))

        affected = cur.rowcount

        status = "WARNING" if affected > 0 else "PASS"

        statuses.append(
            save_check(
                cur, run_id, "core.orders",
                name, status, affected
            )
        )

        print(f"  Affected orders: {affected:,}")

    return statuses


def run_quality_checks(cur, run_id):

    statuses = []

    # 1. RAW and CORE row counts

    for table, (_, expected) in DATASETS.items():

        raw_count = row_count(cur, "raw", table)

        statuses.append(
            compare(
                cur, run_id, f"raw.{table}",
                "source_row_count",
                raw_count, expected
            )
        )

        if table == "geolocation":
            continue

        core_count = row_count(cur, "core", table)

        expected_core = expected

        if table == "categories":
            expected_core += 2

        statuses.append(
            compare(
                cur, run_id, f"core.{table}",
                "transformed_row_count",
                core_count, expected_core
            )
        )

    # 2. Financial reconciliation

    metrics = [
        ("order_items", "price"),
        ("order_items", "freight_value"),
        ("payments", "payment_value")
    ]

    for table, column in metrics:

        totals = []

        for schema in ("raw", "core"):

            total = scalar(
                cur,
                sql.SQL(
                    "SELECT SUM({}::NUMERIC) FROM {}"
                ).format(
                    sql.Identifier(column),
                    sql.Identifier(schema, table)
                )
            )

            totals.append(total)

        statuses.append(
            compare(
                cur, run_id, f"core.{table}",
                f"{column}_reconciliation",
                totals[1], totals[0]
            )
        )

    # 3. Geographic reconciliation

    source_rows = scalar(cur, """
        SELECT SUM(source_row_count)
        FROM core.geolocation_zip
    """)

    raw_rows = row_count(cur, "raw", "geolocation")

    statuses.append(
        compare(
            cur, run_id, "core.geolocation_zip",
            "source_row_reconciliation",
            source_rows, raw_rows
        )
    )

    expected_groups = scalar(cur, """
        SELECT COUNT(*)
        FROM (
            SELECT DISTINCT
                geolocation_zip_code_prefix,
                geolocation_state
            FROM raw.geolocation
        ) AS groups
    """)

    statuses.append(
        compare(
            cur, run_id, "core.geolocation_zip",
            "unique_geographic_groups",
            row_count(cur, "core", "geolocation_zip"),
            expected_groups
        )
    )

    # 4. Product catalog completeness

    missing_categories = scalar(cur, """
        SELECT COUNT(*)
        FROM core.products
        WHERE product_category_name IS NULL
    """)

    statuses.append(
        save_check(
            cur, run_id, "core.products",
            "missing_product_category",
            "WARNING" if missing_categories else "PASS",
            missing_categories
        )
    )

    # 5. Order lifecycle anomalies

    statuses.extend(check_orders(cur, run_id))

    return statuses


def run_quality_monitor():

    # Register a new monitoring run

    with get_connection() as conn:
        with conn.cursor() as cur:

            if scalar(cur, "SELECT current_database()") != "marketpulse":
                raise RuntimeError("Wrong database")

            cur.execute("""
                INSERT INTO audit.etl_runs (
                    pipeline_name,
                    status
                )
                VALUES ('post_load_quality_monitor', 'RUNNING')
                RETURNING run_id
            """)

            run_id = cur.fetchone()[0]

    print(f"Quality monitoring run: {run_id}")
    print("-" * 50)

    try:

        with get_connection() as conn:
            with conn.cursor() as cur:

                statuses = run_quality_checks(cur, run_id)

                final_status = (
                    "FAILED" if "FAIL" in statuses
                    else "SUCCESS"
                )

                cur.execute("""
                    UPDATE audit.etl_runs
                    SET finished_at = NOW(),
                        status = %s,
                        error_message = %s
                    WHERE run_id = %s
                """, (
                    final_status,
                    "Critical quality checks failed"
                    if final_status == "FAILED"
                    else None,
                    run_id
                ))

    except Exception as error:

        with get_connection() as conn:
            with conn.cursor() as cur:

                cur.execute("""
                    UPDATE audit.etl_runs
                    SET finished_at = NOW(),
                        status = 'FAILED',
                        error_message = %s
                    WHERE run_id = %s
                """, (str(error)[:1000], run_id))

        raise

    print("-" * 50)
    print("QUALITY MONITORING SUMMARY")
    print(f"Run ID: {run_id}")
    print(f"PASS: {statuses.count('PASS')}")
    print(f"WARNING: {statuses.count('WARNING')}")
    print(f"FAIL: {statuses.count('FAIL')}")
    print(f"FINAL STATUS: {final_status}")

    if final_status == "FAILED":
        raise SystemExit(1)


if __name__ == "__main__":
    run_quality_monitor()
