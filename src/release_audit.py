"""Read-only pre-publication inventory; writes a redacted JSON report only."""
from __future__ import annotations
import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ('numpy','pandas','scipy','scikit-learn','statsmodels','matplotlib','plotly','streamlit','psycopg','python-dotenv','pytest','requests','certifi','joblib','pyarrow','altair')
PROBES = ('.env','.env.local','.streamlit/secrets.toml','.venv/bin/python','.idea/workspace.xml','data/raw/example.csv','models/example.pkl','reports/integration_runs/example.log','integration_summary.json','reproducibility_summary.json','release_audit.json','__pycache__/example.pyc','.DS_Store')
SECRET_PATTERNS = {
    'private_key': re.compile(r'-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----'),
    'credential_url': re.compile(r'(?i)\b(?:postgres(?:ql)?|mysql|https?)://[^\s/@:]+:[^\s/@]+@'),
    'token_shape': re.compile(r'\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9_-]{20,}|AKIA[A-Z0-9]{16})\b'),
    'literal_credential': re.compile(r'''(?im)\b(?:password|passwd|db_password|api_key|access_token|secret_key|client_secret)\s*[:=]\s*["']([^"'\n]{1,})["']'''),
}
TEXT_EXT = {'.py','.sql','.md','.txt','.toml','.yaml','.yml','.ini','.cfg','.json','.ipynb','.sh'}

def git(root,*args):
    try:
        return subprocess.run(['git',*args],cwd=root,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,check=False,timeout=30)
    except (OSError,subprocess.TimeoutExpired):
        return None

def names(proc):
    if proc is None or proc.returncode!=0: return []
    return [s.decode('utf-8','replace') for s in proc.stdout.split(b'\0') if s]

def category(name):
    p=Path(name); parts=p.parts; b=p.name.lower()
    if (b.startswith('.env') and b not in {'.env.example','.env.sample','.env.template'}) or b in {'secrets.toml','.pgpass','credentials.json','id_rsa','id_ed25519'} or p.suffix.lower() in {'.pem','.key','.p12','.pfx'}: return 'credential_file'
    if any(x in parts for x in ('.venv','venv','.idea','__pycache__','.pytest_cache')) or b=='.ds_store': return 'local_environment'
    if parts and parts[0] in ('data','models'): return 'data_or_model_review'
    if b in {'integration_audit.json','integration_summary.json','reproducibility_summary.json','release_audit.json','project_inventory.txt','report_inventory.json'} or p.suffix.lower()=='.log' or 'integration_runs' in parts or 'reproducibility_runs' in parts: return 'local_diagnostics'
    if parts and parts[0]=='reports': return 'report_review'
    if p.suffix.lower() in {'.zip','.parquet','.pkl','.joblib','.gz','.csv','.xlsx','.pdf'}: return 'artifact_review'
    return None

def scan(text):
    result=[]
    for tag,rx in SECRET_PATTERNS.items():
        for m in rx.finditer(text):
            if tag=='literal_credential' and m.group(1).lower() in {'','password','changeme','your_password','none','example','<password>','***','redacted'}: continue
            result.append({'rule':tag,'line':text.count('\n',0,m.start())+1})
    return result

def env_names(path):
    try: tree=ast.parse(path.read_bytes())
    except (OSError,SyntaxError,ValueError): return []
    result=set()
    for node in ast.walk(tree):
        if isinstance(node,ast.Call):
            f=node.func
            if isinstance(f,ast.Attribute) and f.attr in {'getenv','get'} and (f.attr=='getenv' or isinstance(f.value,ast.Attribute) and f.value.attr=='environ') or isinstance(f,ast.Name) and f.id=='getenv':
                if node.args and isinstance(node.args[0],ast.Constant) and isinstance(node.args[0].value,str): result.add(node.args[0].value)
        if isinstance(node,ast.Subscript) and isinstance(node.value,ast.Attribute) and node.value.attr=='environ' and isinstance(node.slice,ast.Constant) and isinstance(node.slice.value,str): result.add(node.slice.value)
    return sorted(n for n in result if re.fullmatch(r'[A-Z][A-Z0-9_]{1,63}',n))

def audit(root):
    root=root.resolve()
    top=git(root,'rev-parse','--show-toplevel')
    valid=bool(top and top.returncode==0 and Path(top.stdout.decode().strip()).resolve()==root)
    tracked=set(names(git(root,'ls-files','-z','--cached'))) if valid else set()
    candidates=set(names(git(root,'ls-files','-z','--others','--exclude-standard'))) if valid else set()
    findings=[]; secret_hits=[]; skipped=[]
    # Audit source and config even if not yet in Git; do not enter data or environments.
    source={str(p.relative_to(root)) for folder in ('src','sql','dashboard','tests','docs','notebooks') for p in (root/folder).rglob('*') if p.is_file() and p.suffix.lower() in TEXT_EXT and '__pycache__' not in p.parts and not p.is_symlink()}
    source.update(n for n in ('README.md','requirements.txt','.gitignore','.env.example','.streamlit/config.toml') if (root/n).is_file())
    for n in sorted(tracked|candidates):
        c=category(n)
        if c: findings.append({'path':n,'category':c,'tracked':n in tracked})
    for n in sorted(source|{n for n in tracked|candidates if Path(n).suffix.lower() in TEXT_EXT and category(n) not in {'credential_file','local_environment','local_diagnostics'}}):
        p=root/n
        try:
            if p.is_symlink() or not p.resolve().is_relative_to(root) or not p.is_file() or p.stat().st_size>2_000_000:
                skipped.append(n); continue
            for hit in scan(p.read_text(encoding='utf-8',errors='replace')): secret_hits.append({'path':n,'location':'working_tree',**hit})
        except OSError: skipped.append(n)
    # Tracked staged text can differ from working tree. Never emit matched content.
    for n in sorted(tracked):
        if Path(n).suffix.lower() not in TEXT_EXT or category(n) in {'credential_file','local_environment','local_diagnostics'}: continue
        size=git(root,'cat-file','-s',':'+n)
        if not size or size.returncode or not size.stdout.strip().isdigit() or int(size.stdout)>2_000_000: continue
        blob=git(root,'show',':'+n)
        if blob and blob.returncode==0:
            for hit in scan(blob.stdout.decode('utf-8','replace')): secret_hits.append({'path':n,'location':'git_index',**hit})
    installed={}
    for pkg in PACKAGES:
        try: installed[pkg]=version(pkg)
        except PackageNotFoundError: installed[pkg]=None
    requirements=[]; other=0
    req=root/'requirements.txt'
    if req.is_file():
        for line in req.read_text(encoding='utf-8',errors='replace').splitlines():
            line=line.strip()
            if not line or line.startswith('#'): continue
            m=re.fullmatch(r'([A-Za-z0-9_.-]+)(?:\[[A-Za-z0-9_,.-]+\])?(?:\s*([=<>!~]{1,2})\s*([A-Za-z0-9.*+!-]+))?',line)
            if m: requirements.append({'package':m[1],'operator':m[2],'version':m[3]})
            else: other+=1
    ignore={}
    if valid:
        for n in PROBES:
            p=git(root,'check-ignore','--no-index','-q','--',n)
            ignore[n]=p.returncode==0 if p and p.returncode in (0,1) else None
    warning_types={}
    logs=sorted((root/'reports'/'integration_runs').glob('*/unit_tests.log'))
    if logs:
        for typ in re.findall(r'\b([A-Za-z_][A-Za-z0-9_]*Warning):',logs[-1].read_text(encoding='utf-8',errors='replace')): warning_types[typ]=warning_types.get(typ,0)+1
    history=git(root,'rev-list','--count','HEAD') if valid else None
    return {'scope':'Heuristic local working tree and index audit; no network, no Git history secret scan, no binary content scan. Findings need review; absence does not prove safety.', 'git_repository_at_root':valid,'commit_count':int(history.stdout) if history and history.returncode==0 and history.stdout.strip().isdigit() else None,'tracked_files':len(tracked),'untracked_not_ignored_files':len(candidates),'ignore_probes':ignore,'candidate_file_reviews':findings,'possible_secret_locations':secret_hits,'unscanned_text_paths':skipped,'configuration_environment_variable_names':sorted(set(env_names(root/'src/config.py')+env_names(root/'src/database.py'))),'requirements':requirements,'requirements_other_lines_count':other,'installed_packages':installed,'python_version':sys.version.split()[0],'latest_pytest_warning_categories':warning_types,'root_files':{n:(root/n).is_file() for n in ('.gitignore','requirements.txt','README.md','.env.example','pyproject.toml')}}

def main():
    result=audit(ROOT)
    out=ROOT/'release_audit.json'
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('Release inventory complete (not a security certification).')
    print(f"Git at root: {result['git_repository_at_root']} | tracked: {result['tracked_files']} | untracked: {result['untracked_not_ignored_files']}")
    print(f"File reviews: {len(result['candidate_file_reviews'])} | possible secret locations: {len(result['possible_secret_locations'])}")
    print('Report: release_audit.json')
if __name__=='__main__': main()
