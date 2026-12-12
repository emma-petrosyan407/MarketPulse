# MarketPulse 2.0
# Marketing Funnel ELT

from psycopg import sql

from src.database import get_connection
from src.audit_marketing import read_dataset


DATASETS = {
    "marketing_leads": (
        "olist_marketing_qualified_leads_dataset.csv",
        8000
    ),
    "closed_deals": (
        "olist_closed_deals_dataset.csv",
        842
    )
}


LEAD_COLUMNS = [
    "mql_id",
    "first_contact_date",
    "landing_page_id",
    "origin"
]


DEAL_COLUMNS = [
    "mql_id",
    "seller_id",
    "sdr_id",
    "sr_id",
    "won_date",
    "business_segment",
    "lead_type",
    "lead_behaviour_profile",
    "has_company",
    "has_gtin",
    "average_stock",
    "business_type",
    "declared_product_catalog_size",
    "declared_monthly_revenue"
]


COLUMNS = {
    "marketing_leads": LEAD_COLUMNS,
    "closed_deals": DEAL_COLUMNS
}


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


def load_raw_marketing(cur):

    for table, (filename, expected) in DATASETS.items():

        rows, columns = read_dataset(filename)

        if set(columns) != set(COLUMNS[table]):
            raise ValueError(
                f"Unexpected CSV columns: {filename}"
            )

        if len(rows) != expected:
            raise ValueError(
                f"Unexpected row count: {filename}"
            )

        print(f"Loading {filename}...")

        query = sql.SQL(
            "COPY {} ({}) FROM STDIN"
        ).format(
            sql.Identifier("raw", table),
            sql.SQL(", ").join(
                sql.Identifier(column)
                for column in columns
            )
        )

        with cur.copy(query) as copy:

            for row in rows:

                copy.write_row([
                    row[column]
                    if row[column] not in ("", None)
                    else None
                    for column in columns
                ])

        actual = row_count(cur, "raw", table)

        if actual != expected:
            raise ValueError(
                f"RAW count mismatch: {table}"
            )

        print(f"PASS: raw.{table} | {actual:,} rows")


def transform_marketing(cur):

    for table, columns in COLUMNS.items():

        expressions = []

        for column in columns:

            identifier = sql.Identifier(column)

            if column == "first_contact_date":

                expression = sql.SQL(
                    "{}::DATE"
                ).format(identifier)

            elif column == "won_date":

                expression = sql.SQL(
                    "{}::TIMESTAMP"
                ).format(identifier)

            else:

                expression = identifier

            expressions.append(expression)

        query = sql.SQL("""
            INSERT INTO {} ({})
            SELECT {}
            FROM {}
        """).format(
            sql.Identifier("core", table),
            sql.SQL(", ").join(
                sql.Identifier(column)
                for column in columns
            ),
            sql.SQL(", ").join(expressions),
            sql.Identifier("raw", table)
        )

        cur.execute(query)

        actual = row_count(cur, "core", table)
        expected = DATASETS[table][1]

        if actual != expected:
            raise ValueError(
                f"CORE count mismatch: {table}"
            )

        print(f"PASS: core.{table} | {actual:,} rows")


def validate_marketing(cur):

    leads = row_count(
        cur, "core", "marketing_leads"
    )

    deals = row_count(
        cur, "core", "closed_deals"
    )

    matched = scalar(cur, """
        SELECT COUNT(*)
        FROM core.closed_deals AS d
        INNER JOIN core.sellers AS s
            ON d.seller_id = s.seller_id
    """)

    unmatched = deals - matched

    missing_origin = scalar(cur, """
        SELECT COUNT(*)
        FROM core.marketing_leads
        WHERE origin IS NULL
    """)

    chronology_anomalies = scalar(cur, """
        SELECT COUNT(*)
        FROM core.closed_deals AS d
        JOIN core.marketing_leads AS l
            ON d.mql_id = l.mql_id
        WHERE d.won_date::DATE < l.first_contact_date
    """)

    conversion = deals / leads * 100

    print("-" * 50)
    print("MARKETING VALIDATION")

    print(f"Total leads: {leads:,}")
    print(f"Closed deals: {deals:,}")
    print(f"Observed conversion: {conversion:.2f}%")

    print(f"Matched commercial sellers: {matched:,}")
    print(f"Unmatched commercial sellers: {unmatched:,}")

    if (matched, unmatched) != (380, 462):
        raise ValueError(
            "Seller matching differs from initial audit"
        )

    print("Seller reconciliation: PASS")

    print(f"Missing marketing origin: {missing_origin:,}")
    print(f"Chronology anomalies: {chronology_anomalies:,}")

    if chronology_anomalies > 0:
        print("WARNING: Deal dates require investigation")


def load_marketing():

    with get_connection() as conn:
        with conn.cursor() as cur:

            if scalar(
                cur, "SELECT current_database()"
            ) != "marketpulse":

                raise RuntimeError("Wrong database")

            # Prevent repeated loading

            for schema in ("raw", "core"):
                for table in DATASETS:

                    if row_count(cur, schema, table) != 0:

                        raise RuntimeError(
                            f"{schema}.{table} is not empty"
                        )

            print("=" * 50)
            print("MARKETPULSE MARKETING ELT")
            print("=" * 50)

            load_raw_marketing(cur)
            transform_marketing(cur)
            validate_marketing(cur)

    print("-" * 50)
    print("MARKETING ELT COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    load_marketing()
