"""Share report names and column headers only; no records, credentials or database access."""
from pathlib import Path
import csv
import json
ROOT=Path(__file__).resolve().parents[1]

def main():
    inventory={}
    for p in sorted((ROOT/'reports').glob('*')):
        if p.is_file() and p.suffix.lower()=='.csv':
            try:
                with p.open(encoding='utf-8-sig',newline='') as f: inventory[p.name]=next(csv.reader(f),[])
            except (OSError,UnicodeError,csv.Error) as e: inventory[p.name]={'read_error':type(e).__name__}
        elif p.is_file() and p.suffix.lower()=='.json':
            inventory[p.name]='JSON report (contents excluded)'
    dest=ROOT/'dashboard'/'report_inventory.json';dest.write_text(json.dumps(inventory,indent=2,ensure_ascii=False),encoding='utf-8')
    print(f'Inventory: {len(inventory)} files | {dest.relative_to(ROOT)}')

if __name__=='__main__': main()
