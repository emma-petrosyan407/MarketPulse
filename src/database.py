# MarketPulse 2.0
# PostgreSQL connection module

import psycopg
from src.config import DB_CONFIG


def get_connection():
    """Create a PostgreSQL connection."""
    return psycopg.connect(**DB_CONFIG)


def test_connection():
    """Check database connectivity."""

    with get_connection() as conn:
        with conn.cursor() as cur:

            cur.execute("""
                SELECT
                    current_database(),
                    current_user,
                    version();
            """)

            database, user, version = cur.fetchone()

            print("Connection successful!")
            print(f"Database: {database}")
            print(f"User: {user}")
            print(f"Server: {version}")


if __name__ == "__main__":
    test_connection()
