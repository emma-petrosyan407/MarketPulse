# MarketPulse 2.0
# Geospatial Transformation Engine

from src.database import get_connection


GEOGRAPHY_SQL = """
    WITH source_counts AS (
        SELECT
            geolocation_zip_code_prefix AS zip_code_prefix,
            geolocation_state AS state,
            COUNT(*)::INTEGER AS source_row_count
        FROM raw.geolocation
        GROUP BY 1, 2
    ),

    deduplicated AS (
        SELECT DISTINCT *
        FROM raw.geolocation
    ),

    typed_coordinates AS (
        SELECT
            geolocation_zip_code_prefix AS zip_code_prefix,
            geolocation_state AS state,
            geolocation_lat::DOUBLE PRECISION AS latitude,
            geolocation_lng::DOUBLE PRECISION AS longitude
        FROM deduplicated
    ),

    valid_coordinates AS (
        SELECT *
        FROM typed_coordinates
        WHERE latitude BETWEEN -90 AND 90
          AND longitude BETWEEN -180 AND 180
    ),

    aggregated AS (
        SELECT
            zip_code_prefix,
            state,
            PERCENTILE_CONT(0.5)
                WITHIN GROUP (ORDER BY latitude)
                AS latitude,
            PERCENTILE_CONT(0.5)
                WITHIN GROUP (ORDER BY longitude)
                AS longitude,
            COUNT(*)::INTEGER AS valid_point_count
        FROM valid_coordinates
        GROUP BY zip_code_prefix, state
    )

    INSERT INTO core.geolocation_zip (
        zip_code_prefix,
        state,
        latitude,
        longitude,
        source_row_count,
        valid_point_count
    )
    SELECT
        s.zip_code_prefix,
        s.state,
        a.latitude,
        a.longitude,
        s.source_row_count,
        COALESCE(a.valid_point_count, 0)
    FROM source_counts AS s
    LEFT JOIN aggregated AS a
        ON s.zip_code_prefix = a.zip_code_prefix
       AND s.state = a.state;
"""


def transform_geography():

    with get_connection() as conn:
        with conn.cursor() as cur:

            cur.execute("SELECT current_database()")

            if cur.fetchone()[0] != "marketpulse":
                raise RuntimeError("Wrong database")

            cur.execute("""
                SELECT COUNT(*)
                FROM core.geolocation_zip
            """)

            if cur.fetchone()[0] != 0:
                raise RuntimeError(
                    "Geography table is not empty"
                )

            cur.execute("""
                SELECT COUNT(*)
                FROM raw.geolocation
            """)

            raw_count = cur.fetchone()[0]

            if raw_count == 0:
                raise RuntimeError("RAW geography is empty")

            print(f"Source rows: {raw_count:,}")

            cur.execute("""
                SELECT COUNT(*)
                FROM raw.geolocation
                WHERE geolocation_zip_code_prefix IS NULL
                   OR geolocation_state IS NULL
                   OR geolocation_zip_code_prefix
                       !~ '^[0-9]{1,5}$'
                   OR geolocation_state !~ '^[A-Z]{2}$'
            """)

            if cur.fetchone()[0] != 0:
                raise ValueError("Invalid geographic keys")

            print("Transforming geographic data...")

            cur.execute(GEOGRAPHY_SQL)

            cur.execute("""
                SELECT
                    COUNT(*),
                    SUM(source_row_count),
                    SUM(valid_point_count),
                    COUNT(*) FILTER (
                        WHERE valid_point_count = 0
                    )
                FROM core.geolocation_zip
            """)

            (
                unique_groups,
                source_rows,
                valid_points,
                groups_without_coordinates
            ) = cur.fetchone()

            if source_rows != raw_count:
                raise ValueError(
                    "Source row reconciliation failed"
                )

            cur.execute("""
                SELECT COUNT(*)
                FROM (
                    SELECT DISTINCT *
                    FROM raw.geolocation
                ) AS d
            """)

            distinct_rows = cur.fetchone()[0]
            duplicates = raw_count - distinct_rows
            invalid_points = distinct_rows - valid_points

            print("-" * 50)
            print("GEOGRAPHIC DATA QUALITY")
            print(f"Source rows: {raw_count:,}")
            print(f"Full duplicates: {duplicates:,}")
            print(f"Distinct source rows: {distinct_rows:,}")
            print(f"Valid points: {valid_points:,}")
            print(f"Invalid points: {invalid_points:,}")
            print(f"Unique ZIP-state groups: {unique_groups:,}")
            print(
                "Groups without coordinates: "
                f"{groups_without_coordinates:,}"
            )
            print("Source row reconciliation: PASS")

    print("-" * 50)
    print("GEOGRAPHY TRANSFORMATION SUCCESSFUL")


if __name__ == "__main__":
    transform_geography()
