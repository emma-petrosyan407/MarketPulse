# MarketPulse 2.1
# Marketing Channel Statistical Intelligence

import csv
import json
from itertools import combinations
from pathlib import Path
from math import sqrt

from scipy.stats import chi2_contingency, fisher_exact

from src.database import get_connection


ALPHA = 0.05

REPORTS = Path("reports")


def get_channel_data():

    with get_connection() as conn:
        with conn.cursor() as cur:

            cur.execute("""
                SELECT
                    origin,
                    COUNT(*) AS leads,
                    COUNT(*) FILTER (
                        WHERE days_to_deal BETWEEN 0 AND 90
                    ) AS deals
                FROM mart.marketing_funnel
                WHERE first_contact_date
                    <= DATE '2018-11-14' - 90
                GROUP BY origin
                ORDER BY origin
            """)

            return cur.fetchall()


def global_test(rows):

    table = [
        [deals, leads - deals]
        for origin, leads, deals in rows
    ]

    chi2, p_value, dof, expected = (
        chi2_contingency(table, correction=False)
    )

    n = sum(leads for _, leads, _ in rows)

    cramers_v = sqrt(
        chi2 / (n * min(len(rows) - 1, 1))
    )

    return {
        "channels": len(rows),
        "sample_size": n,
        "chi_square": float(chi2),
        "degrees_of_freedom": int(dof),
        "p_value": float(p_value),
        "cramers_v": float(cramers_v),
        "min_expected_count": float(expected.min()),
        "expected_below_5_pct": float(
            (expected < 5).mean() * 100
        )
    }


def pairwise_tests(rows):

    results = []

    for a, b in combinations(rows, 2):

        name_a, n_a, k_a = a
        name_b, n_b, k_b = b

        _, p_value = fisher_exact([
            [k_a, n_a - k_a],
            [k_b, n_b - k_b]
        ])

        results.append({
            "channel_a": name_a,
            "channel_b": name_b,
            "leads_a": n_a,
            "leads_b": n_b,
            "conversion_a_pct": round(
                100 * k_a / n_a, 4
            ),
            "conversion_b_pct": round(
                100 * k_b / n_b, 4
            ),
            "difference_pp": round(
                100 * (k_a / n_a - k_b / n_b), 4
            ),
            "p_value": float(p_value)
        })

    # Holm correction

    results.sort(key=lambda x: x["p_value"])

    m = len(results)
    previous = 0.0

    for i, result in enumerate(results):

        adjusted = min(
            1.0,
            max(
                previous,
                (m - i) * result["p_value"]
            )
        )

        result["p_value_holm"] = adjusted
        result["significant"] = adjusted < ALPHA

        previous = adjusted

    return results


def run_analysis():

    all_rows = get_channel_data()

    known_rows = [
        row for row in all_rows
        if row[0] != "unknown"
    ]

    if sum(row[1] for row in all_rows) != 8000:
        raise ValueError("Unexpected lead count")

    primary = global_test(known_rows)
    sensitivity = global_test(all_rows)

    pairwise = pairwise_tests(known_rows)

    REPORTS.mkdir(exist_ok=True)

    report = {
        "alpha": ALPHA,
        "primary_known_channels": primary,
        "sensitivity_all_channels": sensitivity,
        "pairwise_comparisons": len(pairwise),
        "significant_comparisons": sum(
            r["significant"] for r in pairwise
        )
    }

    with open(
        REPORTS / "statistical_analysis.json",
        "w", encoding="utf-8"
    ) as f:

        json.dump(report, f, indent=4)

    with open(
        REPORTS / "channel_pairwise_tests.csv",
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(pairwise[0])
        )

        writer.writeheader()
        writer.writerows(pairwise)

    print("=" * 50)
    print("GLOBAL CHI-SQUARE TEST")

    for key, value in primary.items():
        print(f"{key}: {value}")

    print("-" * 50)
    print("PAID SEARCH VS ORGANIC SEARCH")

    for result in pairwise:

        if {
            result["channel_a"],
            result["channel_b"]
        } == {"paid_search", "organic_search"}:

            for key, value in result.items():
                print(f"{key}: {value}")

    print("-" * 50)
    print("PAIRWISE COMPARISONS:", len(pairwise))
    print(
        "SIGNIFICANT AFTER HOLM:",
        report["significant_comparisons"]
    )

    print("STATISTICAL ANALYSIS COMPLETED")


if __name__ == "__main__":
    run_analysis()
