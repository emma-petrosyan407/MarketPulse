# MarketPulse 2.0
# Marketing Funnel Data Quality Audit

import csv
import json
from collections import Counter
from datetime import datetime

from src.config import BASE_DIR, REPORTS_DIR
from src.database import get_connection


MARKETING_DIR = (
    BASE_DIR / "data" / "external" / "marketing_funnel"
)


def read_dataset(filename):

    path = MARKETING_DIR / filename

    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames
        rows = list(reader)

    if not columns or not rows:
        raise ValueError(f"Empty dataset: {filename}")

    return rows, columns


def get_ids(rows, column):

    return {
        row[column]
        for row in rows
        if row[column] and row[column].strip()
    }


def profile_dataset(rows, columns, key):

    missing = {
        column: sum(
            not (row[column] or "").strip()
            for row in rows
        )
        for column in columns
    }

    key_counts = Counter(
        row[key]
        for row in rows
        if row[key] and row[key].strip()
    )

    return {
        "rows": len(rows),
        "columns": len(columns),
        "column_names": columns,
        "missing_values": missing,
        "unique_keys": len(key_counts),
        "duplicate_keys": sum(
            count - 1
            for count in key_counts.values()
            if count > 1
        ),
        "null_keys": missing[key],
        "duplicate_rows": len(rows) - len({
            tuple(row[column] for column in columns)
            for row in rows
        })
    }


def profile_dates(rows, column):

    dates = []
    invalid = 0
    missing = 0

    for row in rows:

        value = row[column]

        if not value or not value.strip():
            missing += 1
            continue

        try:
            dates.append(datetime.fromisoformat(value))
        except ValueError:
            invalid += 1

    return {
        "min_date": str(min(dates)) if dates else None,
        "max_date": str(max(dates)) if dates else None,
        "invalid_dates": invalid,
        "missing_dates": missing
    }


def audit_marketing():

    leads, lead_columns = read_dataset(
        "olist_marketing_qualified_leads_dataset.csv"
    )

    deals, deal_columns = read_dataset(
        "olist_closed_deals_dataset.csv"
    )

    lead_profile = profile_dataset(
        leads, lead_columns, "mql_id"
    )

    deal_profile = profile_dataset(
        deals, deal_columns, "mql_id"
    )

    lead_ids = get_ids(leads, "mql_id")
    deal_ids = get_ids(deals, "mql_id")
    marketing_sellers = get_ids(deals, "seller_id")

    # Read commercial seller IDs from PostgreSQL

    with get_connection() as conn:
        with conn.cursor() as cur:

            cur.execute("SELECT current_database()")

            if cur.fetchone()[0] != "marketpulse":
                raise RuntimeError("Wrong database")

            cur.execute("""
                SELECT seller_id
                FROM core.sellers
            """)

            commercial_sellers = {
                row[0] for row in cur.fetchall()
            }

    matched_leads = lead_ids & deal_ids

    matched_sellers = (
        marketing_sellers & commercial_sellers
    )

    unmatched_sellers = (
        marketing_sellers - commercial_sellers
    )

    observed_conversion = (
        len(matched_leads) / len(lead_ids) * 100
        if lead_ids else None
    )

    report = {
        "leads": lead_profile,
        "deals": deal_profile,
        "lead_dates": profile_dates(
            leads, "first_contact_date"
        ),
        "deal_dates": profile_dates(
            deals, "won_date"
        ),
        "relationships": {
            "matched_leads": len(matched_leads),
            "deals_without_lead": len(deal_ids - lead_ids),
            "unique_marketing_sellers": len(marketing_sellers),
            "missing_seller_ids": deal_profile[
                "missing_values"
            ]["seller_id"],
            "matched_commercial_sellers": len(matched_sellers),
            "unmatched_commercial_sellers": len(unmatched_sellers),
            "observed_conversion_pct": (
                round(observed_conversion, 2)
                if observed_conversion is not None
                else None
            )
        }
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    report_path = REPORTS_DIR / "marketing_audit.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("=" * 50)
    print("MARKETPULSE MARKETING DATA AUDIT")
    print("=" * 50)

    for name in ("leads", "deals"):

        profile = report[name]

        print(f"\nDATASET: {name.upper()}")
        print(f"Rows: {profile['rows']:,}")
        print(f"Columns: {profile['columns']}")
        print(f"Unique keys: {profile['unique_keys']:,}")
        print(f"Duplicate keys: {profile['duplicate_keys']}")
        print(f"Null keys: {profile['null_keys']}")
        print(f"Duplicate rows: {profile['duplicate_rows']}")

    print("\nRELATIONSHIP AUDIT")

    for name, value in report["relationships"].items():
        print(f"{name}: {value}")

    print("\nDATE COVERAGE")
    print("Leads:", report["lead_dates"])
    print("Deals:", report["deal_dates"])

    print("\nReport: reports/marketing_audit.json")
    print("MARKETING AUDIT COMPLETED")


if __name__ == "__main__":
    audit_marketing()
