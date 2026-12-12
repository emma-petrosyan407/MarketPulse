"""Review an explicit, source-only first-commit manifest. No network or commits."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from src.release_audit import scan

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ['.env.example', '.gitignore', '.streamlit/config.toml', 'README.md', 'dashboard/check_dashboard.py', 'dashboard/check_economics.py', 'dashboard/economic_panels.py', 'dashboard/export_datalens.py', 'dashboard/marketpulse_dashboard.py', 'dashboard/regional_map.py', 'dashboard/report_inventory.py', 'docs/BUSINESS_CASE.md', 'docs/RUNBOOK.md', 'docs/VALIDATION.md', 'docs/activation_model_card.md', 'docs/customer_intelligence_card.md', 'docs/decision_engine_card.md', 'docs/gmv_model_card.md', 'docs/logistics_intelligence_card.md', 'requirements.txt', 'sql/00_database_schema.sql', 'sql/09_create_marketing_tables.sql', 'sql/10_create_analytical_marts.sql', 'sql/11_validate_analytical_marts.sql', 'sql/12_marketing_channel_analysis.sql', 'sql/13_seller_activation_analysis.sql', 'sql/20_create_customer_marts.sql', 'sql/20_create_regional_economics.sql', 'sql/21_create_logistics_marts.sql', 'sql/21_create_logistics_marts_v2.sql', 'sql/21_create_regional_marts.sql', 'src/activation_horizons.py', 'src/activation_model.py', 'src/activation_prediction.py', 'src/allocation_risk.py', 'src/allocation_sensitivity.py', 'src/analytics_pipeline.py', 'src/audit_marketing.py', 'src/channel_commercial_value.py', 'src/config.py', 'src/customer_analytics.py', 'src/customer_clustering.py', 'src/customer_intelligence_card.py', 'src/customer_repeat_prediction.py', 'src/customer_retention_economics.py', 'src/customer_segmentation.py', 'src/customer_survival.py', 'src/customer_value.py', 'src/database.py', 'src/decision_engine_card.py', 'src/decision_parameters.py', 'src/gmv_analysis.py', 'src/gmv_baselines.py', 'src/gmv_distribution.py', 'src/gmv_econometrics.py', 'src/gmv_model_card.py', 'src/gmv_model_readiness.py', 'src/gmv_prediction_diagnostics.py', 'src/gmv_two_part_model.py', 'src/growth_strategy.py', 'src/integration_audit.py', 'src/load_ibge.py', 'src/load_marketing.py', 'src/load_raw.py', 'src/logistics_analytics.py', 'src/logistics_decision.py', 'src/logistics_econometrics.py', 'src/logistics_intelligence_card.py', 'src/logistics_risk_diagnostics.py', 'src/logistics_risk_prediction.py', 'src/marketing_quality.py', 'src/model_calibration.py', 'src/pipeline.py', 'src/prediction_diagnostics.py', 'src/prediction_error_analysis.py', 'src/prediction_model_card.py', 'src/prediction_uncertainty.py', 'src/prepare_ibge.py', 'src/publication_review.py', 'src/quality_checks.py', 'src/regional_analysis.py', 'src/regional_econometrics.py', 'src/regional_opportunity.py', 'src/release_audit.py', 'src/release_prep.py', 'src/reproducibility_check.py', 'src/resource_allocation.py', 'src/robust_allocation.py', 'src/seller_commercial_dataset.py', 'src/statistical_analysis.py', 'src/survival_analysis.py', 'src/transform.py', 'src/transform_geography.py', 'src/walk_forward_validation.py', 'tests/test_customer_intelligence.py', 'tests/test_decision_engine.py', 'tests/test_logistics_intelligence.py']
OPTIONAL = ['docs/decision_scenarios.json', 'src/__init__.py', 'dashboard/__init__.py', 'tests/__init__.py']
MANIFEST = Path("reports/publication_manifest.json")

def git(root, *args, check=True):
    return subprocess.run(["git", *args], cwd=root, capture_output=True, check=check)

def paths(proc):
    return {p.decode("utf-8") for p in proc.stdout.split(b"\0") if p}

def sha(data):
    return hashlib.sha256(data).hexdigest()

def review(root):
    root = root.resolve()
    top = git(root, "rev-parse", "--show-toplevel").stdout.decode().strip()
    if Path(top).resolve() != root:
        raise RuntimeError("Not at MarketPulse repository root")
    if git(root, "rev-parse", "--verify", "HEAD", check=False).returncode == 0:
        raise RuntimeError("This first-commit tool is not for repositories with existing commits")
    if paths(git(root, "ls-files", "-z", "--cached")):
        raise RuntimeError("Git index is not empty. Review staged paths before continuing.")
    candidates = paths(git(root, "ls-files", "-z", "--others", "--exclude-standard"))
    allowed = set(REQUIRED) | set(OPTIONAL)
    # A missing optional file is fine; an existing ignored one remains excluded.
    missing = sorted(set(REQUIRED) - candidates)
    entries, issues = [], []
    for name in sorted(candidates & allowed):
        p = root / name
        if p.is_symlink() or p.resolve() != p.absolute() or not p.is_file():
            issues.append({"path": name, "rule": "not_regular_local_file"})
            continue
        if p.stat().st_size > 2_000_000:
            issues.append({"path": name, "rule": "oversize"})
            continue
        data = p.read_bytes()
        try:
            content = data.decode("utf-8")
        except UnicodeDecodeError:
            issues.append({"path": name, "rule": "not_utf8_text"})
            continue
        if "\x00" in content:
            issues.append({"path": name, "rule": "binary_content"})
            continue
        for hit in scan(content):
            issues.append({"path": name, **hit})
        if name == ".env.example":
            env = dict(line.split("=", 1) for line in content.splitlines()
                       if line.strip() and not line.lstrip().startswith("#") and "=" in line)
            if set(env) - {"DB_HOST","DB_PORT","DB_NAME","DB_USER","DB_PASSWORD"}:
                issues.append({"path": name, "rule": "unexpected_environment_fields"})
            if env.get("DB_PASSWORD", "").strip() or env.get("DB_USER", "").strip():
                issues.append({"path": name, "rule": "nonempty_credential_template"})
        entries.append({"path": name, "bytes": len(data), "sha256": sha(data)})
    return {"status": "PASS" if not missing and not issues else "REVIEW",
            "scope": "Explicit source allowlist; heuristic text scan only, no license or security certification.",
            "selected_count": len(entries),
            "selected": entries,
            "excluded_untracked": sorted(candidates - allowed),
            "missing_or_ignored_required": missing,
            "review_findings": issues}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", action="store_true", help="Stage exactly the previously reviewed unchanged files, without commit")
    args = parser.parse_args()
    out = ROOT / MANIFEST
    result = review(ROOT)
    if args.stage:
        old = json.loads(out.read_text(encoding="utf-8"))
        if result != old or result["status"] != "PASS":
            raise SystemExit("Manifest changed or review required. Run without --stage and review again.")
        names = [entry["path"] for entry in result["selected"]]
        git(ROOT, "add", "--", *names)
        actual = paths(git(ROOT, "ls-files", "-z", "--cached"))
        if actual != set(names):
            raise SystemExit("Unexpected staged files. Do not commit; inspect git status.")
        for entry in result["selected"]:
            data = git(ROOT, "show", ":" + entry["path"]).stdout
            if sha(data) != entry["sha256"]:
                raise SystemExit("Staged content differs from manifest. Do not commit; inspect git status.")
        print(f"STAGED {len(names)} reviewed paths. No commit or network action.")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"PUBLICATION REVIEW {result['status']} | selected: {result['selected_count']} | excluded: {len(result['excluded_untracked'])}")
        print(f"Missing/ignored required: {len(result['missing_or_ignored_required'])} | findings: {len(result['review_findings'])}")
        print("Manifest: reports/publication_manifest.json")
        print("No files staged or published.")
    return 0 if result["status"] == "PASS" else 1

if __name__ == "__main__":
    raise SystemExit(main())
