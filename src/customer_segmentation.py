"""MarketPulse | Retention statistics, RFM and GMV concentration."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPORTS = Path('reports')
FIGURES = REPORTS / 'figures'
SNAPSHOT = pd.Timestamp('2018-08-31')
HORIZONS = [30, 60, 90, 180]
SEED = 42
N_BOOTSTRAP = 10000


def load_profiles():
    df = pd.read_csv(REPORTS / 'customer_profiles.csv',
                     parse_dates=['first_purchase', 'last_purchase'])
    assert not df.empty
    assert df['customer_unique_id'].notna().all()
    assert df['customer_unique_id'].is_unique
    required = ['recency_days', 'purchase_days', 'order_count',
                'observed_gmv_brl', 'observation_age_days']
    assert np.isfinite(df[required]).all().all()
    assert (df['observed_gmv_brl'] > 0).all()
    assert (df['recency_days'] >= 0).all()
    assert (df['observation_age_days'] >= df['recency_days']).all()
    assert (df['purchase_days'] >= 1).all()
    assert (df['purchase_days'] <= df['order_count']).all()
    assert df['first_purchase'].notna().all()
    assert df['last_purchase'].notna().all()
    repeats = df['days_to_repeat'].dropna()
    assert (repeats > 0).all()
    assert (repeats <= df.loc[repeats.index, 'observation_age_days']).all()
    assert df['days_to_repeat'].notna().eq(df['purchase_days'].gt(1)).all()
    return df


def wilson_interval(successes, n):
    if n == 0:
        return np.nan, np.nan
    p = successes / n
    z = 1.959963984540054
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2*n)) / denominator
    margin = z * np.sqrt(p*(1-p)/n + z**2/(4*n**2)) / denominator
    return max(0, center-margin), min(1, center+margin)


def retention_row(df, horizon):
    n = len(df)
    returned = int(df['days_to_repeat'].le(horizon).sum())
    lower, upper = wilson_interval(returned, n)
    return dict(horizon_days=horizon, customers=n, returned=returned,
                repeat_rate_pct=100*returned/n if n else np.nan,
                ci_lower_pct=100*lower, ci_upper_pct=100*upper)


def retention_statistics(df):
    rows = []
    for horizon in HORIZONS:
        eligible = df.loc[df['observation_age_days'] >= horizon]
        rows.append(dict(sample='all_eligible', **retention_row(eligible, horizon)))
    common = df.loc[df['observation_age_days'] >= max(HORIZONS)]
    for horizon in HORIZONS:
        rows.append(dict(sample='common_180_day_cohort', **retention_row(common, horizon)))
    result = pd.DataFrame(rows)
    common_rates = result.loc[result['sample'].eq('common_180_day_cohort'), 'repeat_rate_pct']
    assert (common_rates.diff().dropna() >= 0).all()
    return result


def compare_cohorts(df):
    sample = df.loc[df['first_purchase'].dt.year.isin([2017, 2018])
                    & df['first_purchase'].dt.month.between(1, 5)
                    & df['observation_age_days'].ge(90)]
    rows = [dict(year=year, **retention_row(sample.loc[sample['first_purchase'].dt.year.eq(year)], 90))
            for year in [2017, 2018]]
    a, b = rows
    n1, n2 = a['customers'], b['customers']
    k1, k2 = a['returned'], b['returned']
    if min(n1, n2) == 0:
        raise ValueError('Empty comparison cohort')
    _, p_value = fisher_exact([[k1, n1-k1], [k2, n2-k2]], alternative='two-sided')
    rng = np.random.default_rng(SEED)
    # Empirical bootstrap for binary observations.
    boot1 = rng.binomial(n1, k1/n1, N_BOOTSTRAP)/n1
    boot2 = rng.binomial(n2, k2/n2, N_BOOTSTRAP)/n2
    lower, upper = np.quantile(100*(boot2-boot1), [0.025, 0.975])
    comparison = pd.DataFrame([dict(comparison='2018_minus_2017_Jan_May',
        horizon_days=90, difference_pp=100*(k2/n2-k1/n1), ci_lower_pp=lower,
        ci_upper_pp=upper, fisher_p_value=p_value, bootstrap_iterations=N_BOOTSTRAP)])
    return pd.DataFrame(rows), comparison


def build_rfm(df):
    result = df.copy()
    monetary = result['observed_gmv_brl']
    q25, q50, q75, q90 = monetary.quantile([.25,.50,.75,.90])
    result['r_score'] = np.select([result['recency_days'].le(d) for d in [30,60,90,180]],
                                  [5,4,3,2], default=1)
    result['f_score'] = result['purchase_days'].clip(upper=5)
    result['m_score'] = np.select([monetary.ge(q) for q in [q90,q75,q50,q25]],
                                  [5,4,3,2], default=1)
    recent = result['recency_days'].le(60)
    repeat = result['purchase_days'].gt(1)
    high_value = monetary.ge(q75)
    inactive = result['recency_days'].gt(180)
    result['rfm_segment'] = np.select(
        [recent & repeat & high_value, repeat, recent & high_value, recent,
         inactive & high_value, inactive],
        ['Champions', 'Repeat Customers', 'Recent High Value', 'New / Recent',
         'Potential Re-engagement', 'Inactive Single Purchase'],
        default='Other Single Purchase')
    summary = result.groupby('rfm_segment', as_index=False).agg(
        customers=('customer_unique_id','size'), gmv_brl=('observed_gmv_brl','sum'),
        mean_gmv_brl=('observed_gmv_brl','mean'), median_gmv_brl=('observed_gmv_brl','median'),
        mean_recency_days=('recency_days','mean'), mean_purchase_days=('purchase_days','mean'),
        mean_observation_age_days=('observation_age_days','mean'))
    summary['customer_share_pct'] = 100*summary['customers']/len(result)
    summary['gmv_share_pct'] = 100*summary['gmv_brl']/monetary.sum()
    assert summary['customers'].sum() == len(result)
    np.testing.assert_allclose(summary['gmv_brl'].sum(), monetary.sum(), atol=.01, rtol=0)
    return result, summary


def gini_coefficient(values):
    x = np.sort(np.asarray(values, dtype=float))
    if len(x) == 0 or not np.isfinite(x).all() or (x < 0).any() or x.sum() <= 0:
        raise ValueError('Invalid GMV distribution')
    n = len(x)
    return float(np.clip(2*np.dot(np.arange(1,n+1),x)/(n*x.sum())-(n+1)/n,0,1))


def concentration_analysis(df):
    x = np.sort(df['observed_gmv_brl'].to_numpy())
    total, n = x.sum(), len(x)
    rows = [dict(metric='gini_coefficient', value=gini_coefficient(x))]
    for share in [1,5,10,20]:
        count = max(1,int(np.ceil(n*share/100)))
        rows.append(dict(metric=f'top_{share}_pct_gmv_share_pct', value=100*x[-count:].sum()/total))
    lorenz = pd.DataFrame(dict(cumulative_customer_share=np.arange(n+1)/n,
                              cumulative_gmv_share=np.r_[0,np.cumsum(x)/total]))
    return pd.DataFrame(rows), lorenz


def abc_analysis(df):
    result = df.sort_values(['observed_gmv_brl','customer_unique_id'], ascending=[False,True]).copy()
    gmv = result['observed_gmv_brl']
    before = (gmv.cumsum()-gmv)/gmv.sum()
    # Assign the customer crossing each threshold to the preceding class.
    result['abc_class'] = np.select([before.lt(.80),before.lt(.95)],['A','B'],default='C')
    summary = result.groupby('abc_class',as_index=False).agg(
        customers=('customer_unique_id','size'),gmv_brl=('observed_gmv_brl','sum'))
    summary['customer_share_pct'] = 100*summary['customers']/len(result)
    summary['gmv_share_pct'] = 100*summary['gmv_brl']/gmv.sum()
    assert summary['customers'].sum() == len(df)
    np.testing.assert_allclose(summary['gmv_brl'].sum(),gmv.sum(),atol=.01,rtol=0)
    return result, summary


def create_figures(lorenz, segments, gini):
    FIGURES.mkdir(parents=True,exist_ok=True)
    fig,ax = plt.subplots(figsize=(8,7))
    ax.plot(lorenz['cumulative_customer_share'],lorenz['cumulative_gmv_share'],
            label=f'Lorenz curve | Gini = {gini:.3f}')
    ax.plot([0,1],[0,1],linestyle='--',label='Perfect equality')
    ax.set(xlabel='Cumulative customer share',ylabel='Cumulative GMV share',
           title='MarketPulse | Customer GMV Concentration')
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(FIGURES/'customer_lorenz_curve.png',dpi=200); plt.close(fig)
    sample = segments.sort_values('gmv_share_pct')
    y = np.arange(len(sample))
    fig,ax = plt.subplots(figsize=(11,6))
    ax.barh(y-.18,sample['customer_share_pct'],height=.35,label='Customer share')
    ax.barh(y+.18,sample['gmv_share_pct'],height=.35,label='GMV share')
    ax.set_yticks(y,labels=sample['rfm_segment'])
    ax.set(xlabel='Share (%)',title='MarketPulse | RFM Segment Economics')
    ax.legend(); ax.grid(axis='x',alpha=.2); fig.tight_layout()
    fig.savefig(FIGURES/'customer_rfm_segments.png',dpi=200); plt.close(fig)


def main():
    df = load_profiles()
    retention = retention_statistics(df)
    cohorts, comparison = compare_cohorts(df)
    rfm, segments = build_rfm(df)
    concentration, lorenz = concentration_analysis(df)
    abc, abc_summary = abc_analysis(rfm)
    outputs = {
        'customer_retention_statistics.csv':retention,
        'customer_cohort_comparison.csv':cohorts,
        'customer_cohort_hypothesis.csv':comparison,
        'customer_rfm_profiles.csv':abc,
        'customer_rfm_summary.csv':segments,
        'customer_gmv_concentration.csv':concentration,
        'customer_lorenz_points.csv':lorenz,
        'customer_abc_summary.csv':abc_summary,
    }
    for name,result in outputs.items():
        result.to_csv(REPORTS/name,index=False)
    gini = concentration.loc[concentration['metric'].eq('gini_coefficient'),'value'].iloc[0]
    create_figures(lorenz,segments,gini)
    for name,result in [('RETENTION STATISTICS',retention),('COHORT COMPARISON',cohorts),
                        ('HYPOTHESIS TEST',comparison),('RFM SEGMENTS',segments),
                        ('ABC ANALYSIS',abc_summary),('GMV CONCENTRATION',concentration)]:
        print('='*60); print(name); print(result.round(4).to_string(index=False))
    print('='*60)
    print('PASS: Customer reconciliation')
    print('PASS: RFM GMV reconciliation')
    print('PASS: Common-cohort retention monotonicity')
    print('PASS: ABC customer and GMV reconciliation')
    print('Bootstrap iterations:',N_BOOTSTRAP)
    print('RFM segments:',len(segments))
    print('CUSTOMER SEGMENTATION COMPLETED')


if __name__ == '__main__':
    main()
