# MarketPulse 2.0
# Commercial data transformation: RAW -> CORE

from psycopg import sql
from src.database import get_connection


TRANSFORMATIONS = {

    "customers": """
        INSERT INTO core.customers
        SELECT
            customer_id,
            customer_unique_id,
            customer_zip_code_prefix,
            customer_city,
            customer_state
        FROM raw.customers;
    """,

    "sellers": """
        INSERT INTO core.sellers
        SELECT
            seller_id,
            seller_zip_code_prefix,
            seller_city,
            seller_state
        FROM raw.sellers;
    """,

    "categories": """
        INSERT INTO core.categories
        SELECT
            product_category_name,
            product_category_name_english
        FROM raw.categories

        UNION ALL

        SELECT DISTINCT
            p.product_category_name,
            NULL
        FROM raw.products AS p
        WHERE p.product_category_name IS NOT NULL
          AND NOT EXISTS (
              SELECT 1
              FROM raw.categories AS c
              WHERE c.product_category_name =
                    p.product_category_name
          );
    """,

    "products": """
        INSERT INTO core.products
        SELECT
            product_id,
            product_category_name,
            product_name_lenght::NUMERIC::INTEGER,
            product_description_lenght::NUMERIC::INTEGER,
            product_photos_qty::NUMERIC::INTEGER,
            product_weight_g::NUMERIC,
            product_length_cm::NUMERIC,
            product_height_cm::NUMERIC,
            product_width_cm::NUMERIC
        FROM raw.products;
    """,

    "orders": """
        INSERT INTO core.orders
        SELECT
            order_id,
            customer_id,
            order_status,
            order_purchase_timestamp::TIMESTAMP,
            order_approved_at::TIMESTAMP,
            order_delivered_carrier_date::TIMESTAMP,
            order_delivered_customer_date::TIMESTAMP,
            order_estimated_delivery_date::TIMESTAMP
        FROM raw.orders;
    """,

    "order_items": """
        INSERT INTO core.order_items
        SELECT
            order_id,
            order_item_id::INTEGER,
            product_id,
            seller_id,
            shipping_limit_date::TIMESTAMP,
            price::NUMERIC(14,2),
            freight_value::NUMERIC(14,2)
        FROM raw.order_items;
    """,

    "payments": """
        INSERT INTO core.payments
        SELECT
            order_id,
            payment_sequential::INTEGER,
            payment_type,
            payment_installments::INTEGER,
            payment_value::NUMERIC(14,2)
        FROM raw.payments;
    """,

    "reviews": """
        INSERT INTO core.reviews
        SELECT
            review_id,
            order_id,
            review_score::SMALLINT,
            review_comment_title,
            review_comment_message,
            review_creation_date::TIMESTAMP,
            review_answer_timestamp::TIMESTAMP
        FROM raw.reviews;
    """
}


def get_row_count(cur, schema, table):

    cur.execute(
        sql.SQL("SELECT COUNT(*) FROM {}")
        .format(sql.Identifier(schema, table))
    )

    return cur.fetchone()[0]


def validate_product_integers(cur):

    cur.execute("""
        SELECT COUNT(*)
        FROM raw.products AS p
        CROSS JOIN LATERAL (
            VALUES
                (p.product_name_lenght::NUMERIC),
                (p.product_description_lenght::NUMERIC),
                (p.product_photos_qty::NUMERIC)
        ) AS v(value)
        WHERE v.value <> TRUNC(v.value);
    """)

    if cur.fetchone()[0] != 0:
        raise ValueError(
            "Unexpected fractional product attributes"
        )


def validate_financial_totals(cur):

    metrics = [
        ("order_items", "price"),
        ("order_items", "freight_value"),
        ("payments", "payment_value")
    ]

    for table, column in metrics:

        totals = []

        for schema in ("raw", "core"):

            cur.execute(
                sql.SQL(
                    "SELECT SUM({}::NUMERIC) FROM {}"
                ).format(
                    sql.Identifier(column),
                    sql.Identifier(schema, table)
                )
            )

            totals.append(cur.fetchone()[0])

        if totals[0] != totals[1]:
            raise ValueError(
                f"Financial mismatch: {table}.{column}"
            )

        print(
            f"PASS: {column} | "
            f"{totals[1]:,.2f} BRL"
        )


def transform_commercial_data():

    total_rows = 0

    with get_connection() as conn:
        with conn.cursor() as cur:

            cur.execute("SELECT current_database()")

            if cur.fetchone()[0] != "marketpulse":
                raise RuntimeError("Wrong database")

            # Prevent accidental repeated loading

            for table in TRANSFORMATIONS:

                if get_row_count(cur, "core", table) != 0:
                    raise RuntimeError(
                        f"Table core.{table} is not empty"
                    )

            validate_product_integers(cur)

            # Transform tables in dependency order

            for table, query in TRANSFORMATIONS.items():

                print(f"Transforming {table}...")

                raw_count = get_row_count(
                    cur, "raw", table
                )

                cur.execute(query)

                core_count = get_row_count(
                    cur, "core", table
                )

                expected_count = raw_count

                if table == "categories":
                    expected_count += 2

                if core_count != expected_count:
                    raise ValueError(
                        f"Row count mismatch: {table}"
                    )

                total_rows += core_count

                print(
                    f"PASS: core.{table} | "
                    f"{core_count:,} rows"
                )

            print("-" * 50)
            print("FINANCIAL VALIDATION")

            validate_financial_totals(cur)

    print("-" * 50)
    print("CORE TRANSFORMATION SUCCESSFUL")
    print(f"Total tables: {len(TRANSFORMATIONS)}")
    print(f"Total rows: {total_rows:,}")


if __name__ == "__main__":
    transform_commercial_data()
