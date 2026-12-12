"""Replay selected report-only MarketPulse modules in an isolated temporary directory.
No database, ETL, model fitting, cloud upload or changes to original reports/docs.
Run from project root: python -m src.reproducibility_check
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
# Cards first: compare with the exact archived input bytes before recomputation.
STAGES = {
    'customer_intelligence_card': ('docs/customer_intelligence_card.md',),
    'logistics_intelligence_card': ('docs/logistics_intelligence_card.md',),
    'customer_segmentation': tuple('reports/customer_'+n+'.csv' for n in (
        'retention_statistics','cohort_comparison','cohort_hypothesis','rfm_profiles',
        'rfm_summary','gmv_concentration','lorenz_points','abc_summary')),
    'customer_survival': tuple('reports/customer_survival_'+n+'.csv' for n in ('curves','summary','logrank')),
    'customer_retention_economics': tuple('reports/customer_retention_'+n+'.csv' for n in (
        'economic_anchor','scenarios','base_sensitivity','experiment_design')) + ('reports/customer_retention_economics_design.json',),
}
FIGURES = {
    'customer_segmentation': ('customer_lorenz_curve.png','customer_rfm_segments.png'),
    'customer_survival': ('customer_survival_curve.png','customer_survival_cohorts.png'),
    'customer_retention_economics': ('customer_retention_sensitivity.png',),
}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def compare(old, new):
    if not new.is_file() or not new.stat().st_size:
        return 'MISSING'
    if not old.is_file() or not old.stat().st_size:
        return 'NO_REFERENCE'
    if digest(old) == digest(new):
        return 'EXACT'
    if old.suffix == '.csv':
        import pandas as pd
        from pandas.api.types import is_float_dtype
        # Preserve text, row order and all integer counts exactly; allow only
        # small floating-point differences in columns parsed as numeric floats.
        try:
            a, b = pd.read_csv(old), pd.read_csv(new)
            if list(a.columns) != list(b.columns) or a.shape != b.shape:
                return 'DIFFERENT'
            for col in a.columns:
                floats = is_float_dtype(a[col]) and is_float_dtype(b[col])
                pd.testing.assert_series_equal(a[col], b[col], check_dtype=True,
                    check_exact=not floats, rtol=1e-9, atol=1e-10)
            return 'NUMERIC_MATCH'
        except (AssertionError, ValueError, TypeError):
            return 'DIFFERENT'
    if old.suffix == '.json':
        try:
            if json.loads(old.read_bytes()) == json.loads(new.read_bytes()):
                return 'JSON_MATCH'
        except ValueError:
            pass
    return 'DIFFERENT'


def write_json(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    temp.replace(path)


def run(root, out, stages=STAGES, figures=FIGURES, timeout=600):
    out.mkdir(parents=True, exist_ok=False)
    result = {'status':'RUNNING','scope':'Selected report-only replay from saved artifacts; no raw data rebuild, model retraining, or cloud verification.',
              'started_at':datetime.now(timezone.utc).isoformat(),'stages':[]}
    target = out/'summary.json'
    write_json(target,result)
    try:
        audit = json.loads((root/'integration_audit.json').read_bytes())
        hashes = {r['path']:r['sha256'] for r in audit['python_files']}
        with tempfile.TemporaryDirectory(prefix='marketpulse_replay_') as folder:
            work = Path(folder)
            for d in ('src','docs','reports/figures'):
                (work/d).mkdir(parents=True,exist_ok=True)
            for name in stages:
                rel = 'src/'+name+'.py'
                p = root/rel
                if p.is_symlink() or digest(p) != hashes.get(rel):
                    raise ValueError('Source changed since audit: '+rel)
                shutil.copyfile(p,work/rel)
            # Copy only the report families needed by the reviewed modules.
            for p in (root/'reports').iterdir():
                if p.name.startswith(('customer_','logistics_')) and p.is_file() and not p.is_symlink():
                    shutil.copyfile(p,work/'reports'/p.name)
            env = os.environ.copy()
            env.pop('PYTHONPATH',None)
            env.update(MPLBACKEND='Agg',PYTHONUNBUFFERED='1',PYTHONHASHSEED='0')
            for name, outputs in stages.items():
                print('RUN',name,flush=True)
                t=time.monotonic()
                # Remove archived target copies so a no-op cannot pass.
                for rel in outputs:
                    (work/rel).unlink(missing_ok=True)
                for fname in figures.get(name,()):
                    (work/'reports/figures'/fname).unlink(missing_ok=True)
                log=out/(name+'.log')
                code=None
                error=None
                with log.open('w',encoding='utf-8') as f:
                    try:
                        code=subprocess.run([sys.executable,'-m','src.'+name],cwd=work,env=env,
                            stdout=f,stderr=subprocess.STDOUT,timeout=timeout,check=False).returncode
                    except (OSError,subprocess.TimeoutExpired) as exc:
                        error=type(exc).__name__
                checks=[{'path':rel,'comparison':compare(root/rel,work/rel)} for rel in outputs]
                imgs=[]
                for fname in figures.get(name,()):
                    p=work/'reports/figures'/fname
                    ok=p.is_file() and p.stat().st_size>8
                    if ok:
                        with p.open('rb') as f: ok=f.read(8)==b'\x89PNG\r\n\x1a\n'
                    imgs.append({'name':fname,'generated':ok})
                passed=code==0 and all(c['comparison'] in ('EXACT','NUMERIC_MATCH','JSON_MATCH') for c in checks) and all(i['generated'] for i in imgs)
                row={'module':name,'status':'PASS' if passed else 'FAIL','returncode':code,
                     'seconds':round(time.monotonic()-t,2),'outputs':checks,'figures':imgs,'log':log.name}
                if error: row['error']=error
                result['stages'].append(row)
                write_json(target,result)
                print(row['status'],name,flush=True)
                if not passed:
                    # No downstream replay on partially regenerated artifacts.
                    break
        result['status']='PASS' if len(result['stages'])==len(stages) and all(r['status']=='PASS' for r in result['stages']) else 'FAIL'
    except (OSError,ValueError,KeyError) as exc:
        result['status']='FAIL'; result['error']=f'{type(exc).__name__}: {exc}'
    except KeyboardInterrupt:
        result['status']='INTERRUPTED'
    finally:
        result['finished_at']=datetime.now(timezone.utc).isoformat()
        write_json(target,result)
    return result


def main():
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    result=run(ROOT,ROOT/'reports'/'reproducibility_runs'/stamp)
    write_json(ROOT/'reproducibility_summary.json',result)
    print('REPRODUCIBILITY',result['status'],flush=True)
    return 0 if result['status']=='PASS' else 1


if __name__=='__main__':
    raise SystemExit(main())
