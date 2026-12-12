"""Local Streamlit smoke checks. Run from root: python dashboard/check_dashboard.py.
No server is needed; no reports or DB records are modified.
"""
from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().with_name('marketpulse_dashboard.py')
PAGES = ['Overview','Marketing','Sellers','Regions','Customers','Logistics','Decision Lab','Model Performance','Data Quality']


def problems(at):
    return [str(x.value) for x in at.exception] + [str(x.value) for x in at.error]


def main():
    failures=[]
    for page in PAGES:
        try:
            at=AppTest.from_file(str(APP),default_timeout=60).run()
            at.sidebar.radio[0].set_value(page).run()
            errors=problems(at)
            if not errors and page=='Regions':
                for mode in ['Matched GMV (BRL)','Late SLA (%)']:
                    next(r for r in at.radio if r.label=='Map metric').set_value(mode).run()
                    errors.extend(f'{mode}: {e}' for e in problems(at))
            if not errors and page=='Regions':
                for mode in ['GDP per capita','Sellers per 100k']:
                    next(r for r in at.radio if r.label=='Economic comparison').set_value(mode).run()
                    errors.extend(f'{mode}: {e}' for e in problems(at))
            if not errors and page=='Decision Lab':
                next(w for w in at.number_input if w.label=='Seller support budget (BRL)').set_value(0.0).run()
                errors.extend(f'Zero support budget: {e}' for e in problems(at))
                val=next(w.value for w in at.metric if w.label=='Supported sellers')
                if val!='0': errors.append('Zero budget must select zero sellers')
            if not errors and page=='Model Performance':
                for task in ['Repeat purchase','Customer GMV','Seller activation']:
                    next(r for r in at.radio if r.label=='Research task').set_value(task).run()
                    errors.extend(f'{task}: {e}' for e in problems(at))
            if errors:
                failures.append(page);print('FAIL',page,':',' | '.join(errors),flush=True)
            else:
                print('PASS',page,flush=True)
        except Exception as e:
            failures.append(page);print('FAIL',page,':',type(e).__name__,str(e),flush=True)
    print(f'DASHBOARD SMOKE: {len(PAGES)-len(failures)}/{len(PAGES)} pages passed',flush=True)
    if failures:
        print('Pages requiring attention: '+', '.join(failures));raise SystemExit(1)


if __name__=='__main__':
    main()
