"""MarketPulse static integration audit. Run from repository root.
No project imports, database connections, network access or model execution.
Only writes integration_audit.json. Does not export configuration values.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ('numpy', 'pandas', 'scipy', 'scikit-learn', 'statsmodels', 'matplotlib',
            'seaborn', 'plotly', 'streamlit', 'psycopg', 'psycopg2',
            'psycopg2-binary', 'python-dotenv', 'pytest', 'requests', 'certifi',
            'joblib', 'sqlalchemy', 'lifelines', 'openpyxl', 'pyarrow', 'altair')
ARTIFACT = re.compile(r'(?:[A-Za-z0-9_][A-Za-z0-9_.-]*/)*[A-Za-z0-9_][A-Za-z0-9_.-]*\.(?:csv(?:\.gz)?|json|png|md|sql|joblib|parquet|pkl)\Z')
FLAG = re.compile(r'--[a-zA-Z][a-zA-Z0-9_-]*\Z')


def name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = name(node.value)
        return f'{parent}.{node.attr}' if parent else node.attr
    return ''


def main_guard(node):
    if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
        return False
    t = node.test
    if len(t.ops) != 1 or not isinstance(t.ops[0], ast.Eq):
        return False
    parts = [t.left, t.comparators[0]]
    return (any(isinstance(x, ast.Name) and x.id == '__name__' for x in parts)
            and any(isinstance(x, ast.Constant) and x.value == '__main__' for x in parts))


def call_names(nodes):
    return sorted({n for parent in nodes for x in ast.walk(parent)
                   if isinstance(x, ast.Call) and (n := name(x.func))})


def scan_python(path, root):
    rel = path.relative_to(root).as_posix()
    row = {'path': rel, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    try:
        tree = ast.parse(path.read_bytes(), filename=rel)
    except (SyntaxError, UnicodeError) as e:
        return dict(row, syntax='error', line=getattr(e, 'lineno', None))
    row['syntax'] = 'ok'
    if rel in {'src/config.py', 'src/database.py'}:
        return dict(row, detail='configuration excluded')
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.add('.' * node.level + (node.module or ''))
    guards = [x for x in tree.body if main_guard(x)]
    flags, artifacts = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if ARTIFACT.fullmatch(node.value):
                artifacts.add(node.value)
        if isinstance(node, ast.Call) and name(node.func).endswith('add_argument'):
            flags.update(a.value for a in node.args if isinstance(a, ast.Constant)
                         and isinstance(a.value, str) and FLAG.fullmatch(a.value))
    return dict(row, imports=sorted(imports),
                functions=[x.name for x in tree.body if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef))],
                main_guard_count=len(guards), main_calls=call_names([y for x in guards for y in x.body]),
                module_level_calls=call_names([x for x in tree.body if isinstance(x, (ast.Expr, ast.Assign, ast.AnnAssign))]),
                cli_flags=sorted(flags), artifact_literals=sorted(artifacts))


def audit(root):
    python = []
    for folder in ('src', 'dashboard', 'tests'):
        python.extend(scan_python(p, root) for p in sorted((root / folder).rglob('*.py'))
                      if p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts)
    sql = []
    for p in sorted((root / 'sql').glob('*.sql')):
        if p.is_symlink():
            continue
        s = p.read_text(encoding='utf-8-sig')
        sql.append({'path': p.relative_to(root).as_posix(),
                    'sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
                    'possible_write_operations': sorted(set(re.findall(r'\b(CREATE|ALTER|DROP|TRUNCATE|INSERT|UPDATE|DELETE|COPY|REFRESH)\b', s.upper())))})
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    reports = [{'path': p.relative_to(root).as_posix(), 'bytes': p.stat().st_size}
               for p in sorted((root / 'reports').rglob('*'))
               if p.is_file() and not p.is_symlink() and not p.name.startswith('.')]
    return {'audit_version': 1, 'python_version': '.'.join(map(str, sys.version_info[:3])),
            'packages': versions, 'python_files': python, 'sql_files': sql, 'reports': reports,
            'root_file_presence': {n: (root / n).is_file() for n in ('README.md', '.gitignore', 'requirements.txt', 'pyproject.toml', '.env.example', 'Makefile')},
            'notes': ['Static hints only; artifacts can be inputs or outputs; dynamic names may be absent.',
                      'SQL operation keywords can occur in comments or strings.',
                      'No config values, report contents or environment variables are collected.']}


def main():
    if not (ROOT / 'src' / 'pipeline.py').is_file():
        raise SystemExit('Place integration_audit.py in MarketPulse/src before running.')
    result = audit(ROOT)
    target = ROOT / 'integration_audit.json'
    target.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    failures = [r['path'] for r in result['python_files'] if r['syntax'] != 'ok']
    print(f"Python files: {len(result['python_files'])} | SQL files: {len(result['sql_files'])} | Report files: {len(result['reports'])}")
    print('Syntax errors:', ', '.join(failures) if failures else '0')
    print('Saved: integration_audit.json')
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
