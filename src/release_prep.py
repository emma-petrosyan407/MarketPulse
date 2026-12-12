"""Prepare a local MarketPulse repository. No staging, commits, or network."""
from pathlib import Path
import re
import subprocess
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[1]
BEGIN = "# BEGIN MarketPulse release safety"
END = "# END MarketPulse release safety"
BLOCK = """# BEGIN MarketPulse release safety
# Local credentials and environment
.env
.env.*
!.env.example
secrets.toml
.pgpass
credentials.json
*.pem
*.key
*.p12
*.pfx
id_rsa
id_ed25519
.venv/
venv/
.idea/
.vscode/
__pycache__/
*.py[cod]
.pytest_cache/
.ipynb_checkpoints/
.DS_Store
# Keep data and derived artifacts local until individually reviewed
/data/
/reports/
/models/
/dashboard/datalens_exports/
/dashboard/report_inventory.json
*.csv
*.parquet
*.pkl
*.joblib
*.gz
*.zip
*.log
*.sqlite*
*.duckdb
*.xlsx
*.pdf
# Local diagnostic outputs
/project_inventory.txt
/integration_audit.json
/integration_summary.json
/reproducibility_summary.json
/release_audit.json
/release_prep.py
# END MarketPulse release safety
"""
ENV = """# Copy to .env locally and fill in your PostgreSQL credentials.
DB_HOST=localhost
DB_PORT=5432
DB_NAME=marketpulse
DB_USER=
DB_PASSWORD=
"""
PACKAGES = ("altair", "streamlit", "requests", "pytest", "pyarrow", "certifi", "plotly")
def git(root, *args, check=True):
    return subprocess.run(["git", *args], cwd=root, text=True, capture_output=True, check=check)

def prepare(root, version_lookup=version):
    root = root.resolve()
    if not all((root / p).is_dir() for p in ("src", "sql", "dashboard", "tests")):
        raise RuntimeError("Run from the MarketPulse project (src, sql, dashboard, tests required).")
    if not (root / "requirements.txt").is_file():
        raise RuntimeError("Existing requirements.txt missing.")
    top = git(root, "rev-parse", "--show-toplevel", check=False)
    if top.returncode == 0 and Path(top.stdout.strip()).resolve() != root:
        raise RuntimeError("Project is inside a different Git repository; refusing nested initialization.")
    if (root / ".git").exists() and top.returncode != 0:
        raise RuntimeError("Existing Git metadata could not be opened.")
    for name in (".gitignore", ".env.example", "requirements.txt"):
        if (root / name).is_symlink():
            raise RuntimeError(f"Refusing to edit symlink {name}")
    req = root / "requirements.txt"
    old = req.read_text(encoding="utf-8")
    canon = lambda n: re.sub(r"[-_.]+", "-", n).lower()
    existing = {}
    for line in old.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = re.fullmatch(r"\s*([A-Za-z0-9_.-]+)(?:\[[A-Za-z0-9_,.-]+\])?==([A-Za-z0-9.*+!-]+)\s*", line)
        if not m:
            raise RuntimeError("Existing requirements are not simple pins; review manually.")
        k = canon(m[1])
        if k in existing:
            raise RuntimeError("Duplicate requirement: " + k)
        existing[k] = m[2]
    added = []
    for name in PACKAGES:
        installed = version_lookup(name)
        if not re.fullmatch(r"[A-Za-z0-9.+!-]+", installed):
            raise RuntimeError("Unexpected package version format")
        if canon(name) not in existing:
            added.append(f"{name}=={installed}")
    mismatches = [n for n, v in existing.items() if version_lookup(n) != v]
    if mismatches:
        print("Review version mismatches:", ", ".join(sorted(mismatches)))
    ignore = root / ".gitignore"
    original = ignore.read_text(encoding="utf-8") if ignore.exists() else ""
    if (BEGIN in original) != (END in original):
        raise RuntimeError("Incomplete managed ignore block; review manually.")
    if BEGIN in original and original.count(BEGIN) != 1:
        raise RuntimeError("Duplicate managed ignore blocks; review manually.")
    if BEGIN in original:
        original = original[:original.index(BEGIN)] + original[original.index(END)+len(END):]
    ignore.write_text(original.rstrip() + "\n\n" + BLOCK, encoding="utf-8")
    if added:
        req.write_text(old.rstrip() + "\n\n# BI, tests and export dependencies from tested local environment\n" + "\n".join(added) + "\n", encoding="utf-8")
    env = root / ".env.example"
    if not env.exists():
        env.write_text(ENV, encoding="utf-8")
    if top.returncode != 0:
        git(root, "init", "-b", "main")
        print("Git initialized locally (main)")
    else:
        print("Existing Git repository retained")
    probes = (".env", ".env.local", ".streamlit/secrets.toml", ".venv/bin/python", ".idea/workspace.xml", "data/raw/example.csv", "models/example.pkl", "reports/integration_runs/example.log", "integration_summary.json", "reproducibility_summary.json", "release_audit.json", "__pycache__/example.pyc", ".DS_Store", "dashboard/datalens_exports/example.csv")
    failures = [p for p in probes if git(root, "check-ignore", "--no-index", "-q", "--", p, check=False).returncode != 0]
    if git(root, "check-ignore", "--no-index", "-q", "--", ".env.example", check=False).returncode != 1:
        failures.append(".env.example (must be visible)")
    print(f"Added dependencies: {len(added)}")
    print(f"Ignore probes: {len(probes)+1-len(failures)}/{len(probes)+1}")
    if failures:
        raise RuntimeError("Unexpected ignore behavior: " + ", ".join(failures))
    print("No files staged, no commits, no remote operations.")
    print("Run release_audit again and review before staging.")

if __name__ == "__main__":
    prepare(ROOT)
