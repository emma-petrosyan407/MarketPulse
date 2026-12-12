# MarketPulse 2.0
# Automated Marketing Quality Monitoring

from collections import Counter

from psycopg.types.json import Jsonb
from src.database import get_connection


def scalar(cur, query):
    cur.execute(query)
    return cur.fetchone()[0]


def save_check(cur, run_id, table, name, status,
               affected, details):

    cur.execute("""
        INSERT INTO audit.quality_checks (
            run_id, table_name, check_name,
            status, affected_rows, details
        )
        VALUES (%s, %s, %s, %s, %s, %s)
    """, (
        run_id, table, name, status,
        affected, Jsonb(details)
    ))

    print(f"{status}: {table} | {name}")

    return status


def start_run():

    with get_connection() as conn:
        with conn.cursor() as cur:

            if scalar(cur, "SELECT current_database()") != "marketpulse":
                raise RuntimeError("Wrong database")

            cur.execute("""
                INSERT INTO audit.etl_runs (
                    pipeline_name, status
                )
                VALUES ('marketing_quality', 'RUNNING')
                RETURNING run_id
            """)

            return cur.fetchone()[0]


def finish_run(cur, run_id, status, error=None):

    cur.execute("""
        UPDATE audit.etl_runs
        SET finished_at = clock_timestamp(),
            status = %s,
            error_message = %s
        WHERE run_id = %s
    """, (status, error, run_id))


def run_marketing_quality_monitor():

    run_id = start_run()
    results = []

    try:

        with get_connection() as conn:
            with conn.cursor() as cur:

                # 1. RAW and CORE row counts

                for schema in ("raw", "core"):

                    for table, expected in [
                        ("marketing_leads", 8000),
                        ("closed_deals", 842)
                    ]:

                        full_name = f"{schema}.{table}"

                        actual = scalar(cur, f"""
                            SELECT COUNT(*)
                            FROM {full_name}
                        """)

                        results.append(save_check(
                            cur, run_id, full_name,
                            "row_count",
                            "PASS" if actual == expected else "FAIL",
                            None,
                            {
                                "expected": expected,
                                "actual": actual
                            }
                        ))

                # 2. Primary and unique keys

                for table, column in [
                    ("marketing_leads", "mql_id"),
                    ("closed_deals", "mql_id"),
                    ("closed_deals", "seller_id")
                ]:

                    bad_keys = scalar(cur, f"""
                        SELECT COUNT(*) -
                            COUNT(DISTINCT NULLIF(TRIM({column}), ''))
                        FROM core.{table}
                    """)

                    results.append(save_check(
                        cur, run_id, f"core.{table}",
                        f"valid_key_{column}",
                        "PASS" if bad_keys == 0 else "FAIL",
                        bad_keys, {}
                    ))

                # 3. Referential integrity

                orphan_deals = scalar(cur, """
                    SELECT COUNT(*)
                    FROM core.closed_deals AS d
                    LEFT JOIN core.marketing_leads AS l
                        ON d.mql_id = l.mql_id
                    WHERE l.mql_id IS NULL
                """)

                results.append(save_check(
                    cur, run_id, "core.closed_deals",
                    "lead_referential_integrity",
                    "PASS" if orphan_deals == 0 else "FAIL",
                    orphan_deals, {}
                ))

                # 4. Seller reconciliation

                cur.execute("""
                    SELECT
                        COUNT(*) FILTER (
                            WHERE s.seller_id IS NOT NULL
                        ),
                        COUNT(*) FILTER (
                            WHERE s.seller_id IS NULL
                        )
                    FROM core.closed_deals AS d
                    LEFT JOIN core.sellers AS s
                        ON d.seller_id = s.seller_id
                """)

                matched, unmatched = cur.fetchone()

                results.append(save_check(
                    cur, run_id, "core.closed_deals",
                    "seller_reconciliation",
                    "PASS" if (matched, unmatched) == (380, 462)
                    else "FAIL",
                    None,
                    {
                        "matched": matched,
                        "unmatched": unmatched,
                        "expected_matched": 380,
                        "expected_unmatched": 462
                    }
                ))

                # 5. Missing marketing attribution

                cur.execute("""
                    INSERT INTO audit.data_anomalies (
                        run_id, table_name, anomaly_type,
                        record_key, severity, description
                    )
                    SELECT
                        %s,
                        'core.marketing_leads',
                        'missing_origin',
                        jsonb_build_object('mql_id', mql_id),
                        'MEDIUM',
                        'Marketing origin is missing'
                    FROM core.marketing_leads
                    WHERE NULLIF(TRIM(origin), '') IS NULL
                """, (run_id,))

                missing_origin = cur.rowcount

                results.append(save_check(
                    cur, run_id, "core.marketing_leads",
                    "missing_origin",
                    "WARNING" if missing_origin else "PASS",
                    missing_origin, {}
                ))

                # 6. Deal chronology

                cur.execute("""
                    INSERT INTO audit.data_anomalies (
                        run_id, table_name, anomaly_type,
                        record_key, severity, description
                    )
                    SELECT
                        %s,
                        'core.closed_deals',
                        'deal_before_first_contact',
                        jsonb_build_object(
                            'mql_id', d.mql_id,
                            'seller_id', d.seller_id
                        ),
                        'MEDIUM',
                        'Deal date precedes first contact'
                    FROM core.closed_deals AS d
                    JOIN core.marketing_leads AS l
                        ON d.mql_id = l.mql_id
                    WHERE d.won_date::DATE < l.first_contact_date
                """, (run_id,))

                chronology = cur.rowcount

                results.append(save_check(
                    cur, run_id, "core.closed_deals",
                    "deal_chronology",
                    "WARNING" if chronology else "PASS",
                    chronology, {}
                ))

                summary = Counter(results)

                final_status = (
                    "FAILED" if summary["FAIL"] else "SUCCESS"
                )

                finish_run(
                    cur, run_id, final_status,
                    "Quality checks failed"
                    if summary["FAIL"] else None
                )

    except Exception as error:

        with get_connection() as conn:
            with conn.cursor() as cur:
                finish_run(
                    cur, run_id, "FAILED", str(error)
                )

        raise

    print("-" * 50)
    print("MARKETING QUALITY SUMMARY")
    print(f"Run ID: {run_id}")
    print(f"PASS: {summary['PASS']}")
    print(f"WARNING: {summary['WARNING']}")
    print(f"FAIL: {summary['FAIL']}")
    print(f"Missing origins: {missing_origin}")
    print(f"Chronology anomalies: {chronology}")
    print(f"FINAL STATUS: {final_status}")

    if final_status == "FAILED":
        raise SystemExit(1)


if __name__ == "__main__":
    run_marketing_quality_monitor()
