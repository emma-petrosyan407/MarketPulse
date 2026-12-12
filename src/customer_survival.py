"""MarketPulse | Time to first observed later-day repeat purchase.
Run from project root: python -m src.customer_survival
Uses retrospective customer_profiles.csv; never changes PostgreSQL.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPORTS = Path('reports')
FIGURES = REPORTS / 'figures'
SNAPSHOT = pd.Timestamp('2018-08-31')
HORIZONS = [30, 60, 90, 180]
Z = 1.959963984540054


def load_events(path=REPORTS / 'customer_profiles.csv'):
    df = pd.read_csv(path, parse_dates=['first_purchase', 'last_purchase'])
    if df.empty or df['customer_unique_id'].isna().any() or not df['customer_unique_id'].is_unique:
        raise ValueError('Missing or duplicated customer identifiers')
    if df[['first_purchase', 'last_purchase']].isna().any().any():
        raise ValueError('Missing purchase dates')
    age = (SNAPSHOT - df['first_purchase'].dt.normalize()).dt.days
    if not age.eq(df['observation_age_days']).all() or (age < 0).any():
        raise ValueError('Invalid observation age')
    repeat = pd.to_numeric(df['days_to_repeat'], errors='raise')
    event = repeat.notna()
    if not np.isfinite(repeat[event]).all() or not repeat[event].between(1, age[event]).all():
        raise ValueError('Invalid repeat time')
    if not (repeat[event] % 1 == 0).all():
        raise ValueError('Repeat times must be integer days')
    if not event.eq(df['purchase_days'].gt(1)).all():
        raise ValueError('Event and purchase-day mismatch')
    last_age = (df['last_purchase'].dt.normalize() - df['first_purchase'].dt.normalize()).dt.days
    if not last_age.between(0, age).all() or (repeat[event] > last_age[event]).any():
        raise ValueError('Purchase chronology mismatch')
    out = df[['customer_unique_id', 'first_purchase']].copy()
    out['duration'] = repeat.where(event, age).astype(int)
    out['event'] = event.astype(int)
    out['age'] = age
    return out


def km_table(durations, events):
    t = np.asarray(durations, dtype=float)
    e = np.asarray(events)
    if (t.ndim != 1 or e.ndim != 1 or len(t) != len(e) or not len(t)
            or not np.isfinite(t).all() or (t < 0).any() or (t % 1 != 0).any()
            or not np.isin(e, [0, 1]).all()):
        raise ValueError('Invalid survival input')
    t = t.astype(int)
    e = e.astype(int)
    # Event and censoring ties: events occur before removals due to censoring.
    deaths = np.bincount(t, weights=e, minlength=t.max()+1).astype(int)
    censored = np.bincount(t, weights=1-e, minlength=t.max()+1).astype(int)
    risk = len(t) - np.r_[0, np.cumsum(deaths+censored)[:-1]]
    s, greenwood = 1., 0.
    rows = []
    for day, (n, d, c) in enumerate(zip(risk, deaths, censored)):
        if n <= 0:
            break
        if d:
            s *= 1-d/n
            if n > d:
                greenwood += d/(n*(n-d))
        # Pointwise 95% Greenwood log-log confidence interval.
        # At S=0 or 1 use NA, not misleading zero-width confidence bounds.
        lo = hi = np.nan
        if 0 < s < 1:
            a = np.log(-np.log(s))
            b = Z*np.sqrt(greenwood)/abs(np.log(s))
            lo = np.exp(-np.exp(a+b))
            hi = np.exp(-np.exp(a-b))
        rows.append(dict(day=day, at_risk=n, events=d, censored=c,
                         survival=s, repeat_probability=1-s,
                         repeat_ci_lower=1-hi, repeat_ci_upper=1-lo))
    result = pd.DataFrame(rows)
    assert result['events'].sum() == e.sum()
    assert result['censored'].sum() == len(e)-e.sum()
    assert (result['survival'].diff().dropna() <= 1e-12).all()
    assert result['survival'].between(0, 1).all()
    return result


def summarize(km, group, label, horizons):
    rows = []
    median = km.loc[km['survival'] <= .5, 'day']
    for h in horizons:
        found = km.loc[km['day'] == h]
        row = dict(sample=label, horizon_days=h, customers=len(group),
                   total_repeat_events=int(group['event'].sum()),
                   median_days_to_repeat=float(median.iloc[0]) if len(median) else np.nan)
        if found.empty:
            row.update(at_risk=0, repeat_pct=np.nan, ci_lower_pct=np.nan, ci_upper_pct=np.nan)
        else:
            r = found.iloc[0]
            row.update(at_risk=int(r['at_risk']), repeat_pct=100*r['repeat_probability'],
                       ci_lower_pct=100*r['repeat_ci_lower'], ci_upper_pct=100*r['repeat_ci_upper'])
        rows.append(row)
    return rows


def logrank_components(a, b):
    if a.empty or b.empty:
        return 0., 0.
    m = int(max(a['duration'].max(), b['duration'].max()))+1
    def counts(g):
        t = g['duration'].to_numpy(dtype=int)
        e = g['event'].to_numpy(dtype=int)
        all_counts = np.bincount(t, minlength=m)
        d = np.bincount(t, weights=e, minlength=m)
        n = len(g)-np.r_[0, np.cumsum(all_counts)[:-1]]
        return n.astype(float), d
    n1, d1 = counts(a)
    n2, d2 = counts(b)
    n, d = n1+n2, d1+d2
    valid = (n > 1) & (n1 > 0) & (n2 > 0) & (d > 0)
    n, d, n1, n2, d1 = [v[valid] for v in (n,d,n1,n2,d1)]
    score = np.sum(d1 - d*n1/n)
    var = np.sum(n1*n2*d*(n-d)/(n*n*(n-1)))
    return float(score), float(var)


def logrank_row(label, score, variance, a, b):
    statistic = score**2/variance if variance > 0 else np.nan
    return dict(test=label, customers_2017=len(a), customers_2018=len(b),
                events_2017=int(a['event'].sum()), events_2018=int(b['event'].sum()),
                chi_square=statistic, p_value=chi2.sf(statistic,1),
                informative_variance=variance)


def matched_cohorts(df):
    # Same calendar months, complete 90-day follow-up, administrative truncation at 90.
    sample = df.loc[df['first_purchase'].dt.year.isin([2017,2018])
                    & df['first_purchase'].dt.month.between(1,5)
                    & df['age'].ge(90)].copy()
    sample['event'] = (sample['event'].eq(1) & sample['duration'].le(90)).astype(int)
    sample['duration'] = sample['duration'].clip(upper=90)
    a = sample.loc[sample['first_purchase'].dt.year.eq(2017)]
    b = sample.loc[sample['first_purchase'].dt.year.eq(2018)]
    if a.empty or b.empty:
        raise ValueError('Empty year comparison group')
    score, var = logrank_components(a,b)
    rows = [logrank_row('unstratified_exploratory',score,var,a,b)]
    components = [logrank_components(a.loc[a['first_purchase'].dt.month.eq(m)],
                                     b.loc[b['first_purchase'].dt.month.eq(m)]) for m in range(1,6)]
    rows.append(logrank_row('stratified_by_calendar_month',sum(x[0] for x in components),
                             sum(x[1] for x in components),a,b))
    return a,b,pd.DataFrame(rows)


def create_figures(curves):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for labels, name, title in [
        (['all_customers'], 'customer_survival_curve.png', 'Time to observed later-day repeat purchase'),
        (['2017_jan_may_90d','2018_jan_may_90d'], 'customer_survival_cohorts.png', 'Matched calendar months | 90-day follow-up')]:
        fig, ax = plt.subplots(figsize=(9,5))
        for label in labels:
            g = curves[label]
            if label == 'all_customers':
                g = g.loc[g['day'] <= 180]
            x = g['day'].to_numpy(); y = 100*g['repeat_probability'].to_numpy()
            line, = ax.step(x,y,where='post',label=label.replace('_',' '))
            ax.fill_between(x,100*g['repeat_ci_lower'].to_numpy(),100*g['repeat_ci_upper'].to_numpy(),
                            step='post',alpha=.15,color=line.get_color())
        ax.set(xlabel='Days after first observed purchase',ylabel='Cumulative repeat probability (%)',title='MarketPulse | '+title)
        ax.set_ylim(bottom=0); ax.grid(alpha=.2); ax.legend(); fig.tight_layout()
        fig.savefig(FIGURES/name,dpi=180); plt.close(fig)


def self_test():
    # At day 1: one event from four; day 2: one event + one censor from three.
    k = km_table([1,2,2,3],[1,1,0,0]).set_index('day')
    np.testing.assert_allclose(k.loc[[0,1,2,3],'survival'],[1,.75,.5,.5])
    assert k.loc[2,'at_risk'] == 3
    assert k.loc[2,'events'] == k.loc[2,'censored'] == 1
    k = km_table([0,5],[0,0]); assert k['survival'].eq(1).all()
    k = km_table([1,1],[1,1]); assert k.iloc[-1]['survival'] == 0
    a = pd.DataFrame({'duration':[1,2,3],'event':[1,0,1]})
    score,var = logrank_components(a,a)
    assert abs(score)<1e-12 and var>0
    # A has an event on day 1, B is censored day 2: O-E=.5, V=.25.
    score,var = logrank_components(pd.DataFrame({'duration':[1],'event':[1]}),
                                   pd.DataFrame({'duration':[2],'event':[0]}))
    np.testing.assert_allclose([score,var],[.5,.25])
    print('PASS: Synthetic KM, tied events, boundary cases and log-rank')


def main():
    self_test()
    df = load_events()
    a,b,tests = matched_cohorts(df)
    groups = {'all_customers':df,'2017_jan_may_90d':a,'2018_jan_may_90d':b}
    curves = {}; summary = []
    for label, group in groups.items():
        k = km_table(group['duration'],group['event'])
        curves[label] = k
        summary += summarize(k,group,label,HORIZONS if label=='all_customers' else [30,60,90])
    # In complete follow-up samples, KM at the administrative endpoint
    # equals the direct observed proportion, independently of event timing.
    for label, group in [('2017_jan_may_90d',a),('2018_jan_may_90d',b)]:
        np.testing.assert_allclose(curves[label].iloc[-1]['repeat_probability'],group['event'].mean(),atol=1e-12)
    print('PASS: Complete-follow-up cohort reconciliation')
    print('PASS: Events, censoring and risk-set reconciliation')
    summary = pd.DataFrame(summary)
    pd.concat([v.assign(sample=k) for k,v in curves.items()],ignore_index=True).to_csv(REPORTS/'customer_survival_curves.csv',index=False)
    summary.to_csv(REPORTS/'customer_survival_summary.csv',index=False)
    tests.to_csv(REPORTS/'customer_survival_logrank.csv',index=False)
    create_figures(curves)
    print('SURVIVAL SUMMARY (percent)')
    print(summary.round(4).to_string(index=False))
    print('LOG-RANK COHORT COMPARISON')
    print(tests.round(6).to_string(index=False))
    print('Customers:',len(df),'| Repeat events:',int(df['event'].sum()),'| Right censored:',int((1-df['event']).sum()))
    print('STATUS: RETROSPECTIVE RESEARCH ONLY')
    print('CUSTOMER SURVIVAL ANALYSIS COMPLETED')


if __name__ == '__main__':
    main()
