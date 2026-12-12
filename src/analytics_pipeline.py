"""MarketPulse verification pipeline. Run from repository root.

This mode checks existing results; it does not rebuild PostgreSQL or retrain models.
DataLens export is regenerated in a temporary directory, never uploaded.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
STAGES = (
    ('unit_tests', ('-m', 'pytest', '-q', 'tests')),
    ('economics_checks', ('dashboard/check_economics.py',)),
    ('dashboard_smoke', ('dashboard/check_dashboard.py',)),
    ('datalens_export_check', ('-c', '''from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
from dashboard.export_datalens import export
with TemporaryDirectory(prefix="marketpulse_export_") as d:
    out = Path(d)
    frames = export(output=out)
    original = Path("dashboard/datalens_exports")
    for name in frames:
        filename = name + ".csv"
        old = original / filename
        new = out / filename
        status = "MATCH" if old.is_file() and old.read_bytes() == new.read_bytes() else ("DIFFERENT" if old.is_file() else "NOT_PRESENT")
        print(f"LOCAL EXPORT {filename}: {status}")
    print("Cloud DataLens is not checked or updated by this command.")
''')),
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def inspect(root):
    audit = json.loads((root / 'integration_audit.json').read_text(encoding='utf-8'))
    if audit.get('audit_version') != 1:
        raise ValueError('Unsupported integration audit version')
    changed, errors, missing = [], [], []
    files = sorted(p for folder in ('src','dashboard','tests') for p in (root/folder).rglob('*.py') if '__pycache__' not in p.parts)
    for p in files:
        try:
            ast.parse(p.read_bytes(), filename=str(p.relative_to(root)))
        except (SyntaxError, ValueError, UnicodeError) as exc:
            errors.append(f'{p.relative_to(root)}: {exc}')
    for row in audit['python_files'] + audit['sql_files']:
        f = root / row['path']
        if not f.is_file():
            missing.append(row['path'])
        elif hashlib.sha256(f.read_bytes()).hexdigest() != row['sha256']:
            changed.append(row['path'])
    reports = audit['reports']
    absent = [row['path'] for row in reports if not (root/row['path']).is_file() or not (root/row['path']).stat().st_size]
    return {'python_files':len(files), 'syntax_errors':errors, 'missing_source_files':missing,
            'changed_since_audit':changed, 'expected_reports':len(reports), 'missing_or_empty_reports':absent,
            'status':'FAIL' if errors or missing or absent else 'PASS'}


def execute(root, output, stages=STAGES, timeout=900):
    output.mkdir(parents=True, exist_ok=False)
    summary_path = output / 'summary.json'
    result = {'mode':'verify','started_at':utc_now(),'status':'RUNNING','checks':[],
              'scope':'Existing local artifacts and tests; no ETL, database schema rebuild, model retraining, or cloud DataLens verification.'}
    write_json(summary_path,result)
    def record(row):
        result['checks'].append(row)
        write_json(summary_path,result)
        print(f"{row['status']} {row['name']}", flush=True)
    try:
        try:
            row=inspect(root)
        except Exception as exc:
            row={'status':'FAIL','error':f'{type(exc).__name__}: {exc}'}
        record({'name':'inventory',**row})
        if row['status']=='PASS':
            env=os.environ.copy()
            env['MPLBACKEND']='Agg'
            env['PYTHONUNBUFFERED']='1'
            for name,args in stages:
                start=time.monotonic()
                logfile=output/f'{name}.log'
                code=None
                error=None
                print(f'RUN {name}',flush=True)
                with logfile.open('w',encoding='utf-8') as log:
                    try:
                        proc=subprocess.run([sys.executable,*args], cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=False)
                        code=proc.returncode
                    except (subprocess.TimeoutExpired,OSError) as exc:
                        error=f'{type(exc).__name__}: {exc}'
                        log.write('\n'+error+'\n')
                row={'name':name,'status':'PASS' if code==0 else 'FAIL','returncode':code,
                     'seconds':round(time.monotonic()-start,2),'log':logfile.name}
                if error: row['error']=error
                # Record only safe, selected summary lines; full logs stay local.
                lines=logfile.read_text(encoding='utf-8',errors='replace').splitlines()
                row['highlights']=[line.strip()[:300] for line in lines if line.startswith(('DASHBOARD SMOKE:', 'LOCAL EXPORT ', 'PASS: aggregate', 'Orders:', 'Matched GMV:', 'Leads:', 'DATALENS EXPORT COMPLETED')) or (' passed' in line and (' in ' in line or line.startswith('=')))][-20:]
                record(row)
        else:
            for name,_ in stages: record({'name':name,'status':'SKIP','reason':'Inventory failed'})
        result['status']='PASS' if all(r['status']=='PASS' for r in result['checks']) else 'FAIL'
    except KeyboardInterrupt:
        result['status']='INTERRUPTED'
    finally:
        result['finished_at']=utc_now()
        write_json(summary_path,result)
        print(f"PIPELINE {result['status']} | {summary_path}",flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('plan','verify'),default='plan')
    args=parser.parse_args()
    if args.mode=='plan':
        print('Inventory and syntax -> '+ ' -> '.join(n for n,_ in STAGES))
        print('No stage executed. Use --mode verify to run.')
        return 0
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    result=execute(ROOT,ROOT/'reports'/'integration_runs'/stamp)
    write_json(ROOT/'integration_summary.json',result)
    return 0 if result['status']=='PASS' else 1


if __name__=='__main__':
    raise SystemExit(main())
