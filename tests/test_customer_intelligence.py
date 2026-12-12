"""Day 8: mathematical unit tests and reconciliation of locally generated reports.
Run from MarketPulse root: python -m pytest -q tests/test_customer_intelligence.py
No database writes or model retraining. Report tests require completed Day 8 modules.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
from src import customer_segmentation as seg
from src import customer_clustering as cl
from src import customer_survival as surv
from src import customer_repeat_prediction as pred
from src import customer_value as val
from src import customer_retention_economics as econ

REPORTS = Path('reports')


def report(name):
    p = REPORTS / name
    assert p.is_file(), f'Missing report: {p}'
    return pd.read_csv(p)


def test_unit_wilson():
    lo, hi = seg.wilson_interval(0, 100)
    assert lo == pytest.approx(0, abs=1e-12)
    assert hi == pytest.approx(.0369935, abs=1e-6)
    assert seg.wilson_interval(50, 100)[0] < .5 < seg.wilson_interval(50, 100)[1]


def test_unit_gini():
    assert seg.gini_coefficient([4, 4, 4]) == pytest.approx(0)
    assert seg.gini_coefficient([0, 0, 3]) == pytest.approx(2/3)


def test_unit_km_ties():
    k = surv.km_table([1, 2, 2, 3], [1, 1, 0, 0]).set_index('day')
    np.testing.assert_allclose(k.survival, [1, .75, .5, .5])
    assert k.loc[2, 'at_risk'] == 3
    assert k.events.sum() == k.censored.sum() == 2


def test_unit_km_no_events():
    assert surv.km_table([0, 5], [0, 0]).survival.eq(1).all()
    assert surv.km_table([1, 1], [1, 1]).survival.iloc[-1] == 0


def test_unit_logrank():
    a = pd.DataFrame({'duration':[1], 'event':[1]})
    b = pd.DataFrame({'duration':[2], 'event':[0]})
    assert surv.logrank_components(a, b) == pytest.approx((.5, .25))
    assert surv.logrank_components(b, a) == pytest.approx((-.5, .25))


def test_unit_tied_lift():
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    p = np.full(10, .1)
    np.testing.assert_allclose(pred.top_fraction_weights(p), .1)
    assert pred.metrics(y, p)['top10_lift'] == pytest.approx(1)


def placed_orders():
    rows = []
    for key, days, first in [('a', [0, 7, 8, 67, 68], '2018-01-01'),
                             ('b', [0, 7, 68], '2018-01-01'),
                             ('c', [0], '2018-08-01')]:
        for day in days:
            t = pd.Timestamp(first) + pd.Timedelta(days=day, hours=12)
            rows.append({'order_id': f'{key}_{day}', 'customer_unique_id':key,
                         'purchase_at':t, 'delivered_at':t + pd.Timedelta(hours=1),
                         'order_status':'delivered', 'gmv_brl':10.})
    return pd.DataFrame(rows)


def test_unit_prediction_windows():
    x, _ = pred.build_dataset(placed_orders())
    x = x.set_index('customer_unique_id')
    assert set(x.index) == {'a','b'}  # recent c has immature label
    assert x.loc['a','early_orders'] == 2
    assert x.loc['a','target'] == 1 and x.loc['b','target'] == 0
    assert (x.label_end-x.score_date).dt.days.eq(60).all()


def test_unit_future_orders_do_not_change_features():
    d = placed_orders()
    a, _ = pred.build_dataset(d)
    b, _ = pred.build_dataset(d.loc[~d.order_id.isin(['a_8','a_67'])])
    a, b = [v.set_index('customer_unique_id').sort_index() for v in (a,b)]
    pd.testing.assert_frame_equal(a[pred.FEATURES], b[pred.FEATURES])
    assert a.loc['a','target'] == 1 and b.loc['a','target'] == 0


def test_unit_value_delivery_cutoff():
    d = placed_orders()
    d.loc[d.order_id.eq('a_67'),'delivered_at'] += pd.Timedelta(days=1)
    x, _ = val.prepare(d)
    x = x.set_index('customer_unique_id')
    assert x.loc['a','future_gmv_brl'] == pytest.approx(10)
    assert x.loc['b','future_gmv_brl'] == 0


def test_unit_invalid_delivery_gmv():
    d = placed_orders()
    d.loc[d.order_id.eq('a_8'),'gmv_brl'] = -1
    with pytest.raises(ValueError):
        val.prepare(d)


def test_unit_cluster_windows():
    d = pd.DataFrame([{'order_id':f'{i}_{day}', 'customer_unique_id':str(i),
                       'purchase_at':pd.Timestamp('2018-01-01')+pd.Timedelta(days=day),
                       'gmv_brl':10.} for i in range(100) for day in [0,89,90,149,150]])
    x = cl.build_features(d)
    assert x.order_count.eq(2).all() and x.gmv_brl.eq(20).all()
    assert x.future_gmv_brl.eq(20).all() and x.future_observed.all()


def test_unit_economic_accounting():
    r = econ.economics(1000,.01,.02,100,.2,.1,2,50)
    assert r['incremental_gmv_brl'] == pytest.approx(2000)
    assert r['program_cost_brl'] == pytest.approx(210)
    assert r['net_contribution_brl'] == pytest.approx(190)
    u = r['break_even_uplift_pp']/100
    assert econ.economics(1000,.01,u,100,.2,.1,2,50)['net_contribution_brl'] == pytest.approx(0, abs=1e-9)
    assert econ.economics(0,.01,0,100,.2,.1,2,50)['net_contribution_brl'] == 0


def test_unit_economic_invalid_and_unreachable():
    with pytest.raises(ValueError):
        econ.economics(100,.9,.2,100,.1,.1)
    assert np.isnan(econ.economics(100,.01,.02,100,.01,.1,2)['break_even_uplift_pp'])


def test_unit_power():
    p = 104/12745
    assert econ.sample_size(p,.0025) > econ.sample_size(p,.005) > econ.sample_size(p,.01)
    assert econ.sample_size(p,.01,power=.9) > econ.sample_size(p,.01,power=.8)
    assert econ.sample_size(p,.01) == 2038


def test_report_profiles_and_kpis():
    x = report('customer_profiles.csv')
    k = report('customer_kpis.csv').set_index('metric').value
    assert x.customer_unique_id.notna().all() and x.customer_unique_id.is_unique
    assert len(x) == k['unique_customers']
    assert x.order_count.sum() == k['total_orders']
    assert x.observed_gmv_brl.sum() == pytest.approx(k['total_gmv_brl'], abs=.01, rel=0)
    assert x.purchase_days.gt(1).sum() == k['later_day_repeat_customers']
    assert x.days_to_repeat.notna().eq(x.purchase_days.gt(1)).all()


def test_report_retention_censoring_and_counts():
    r = report('customer_retention_matrix.csv').set_index('cohort_month')
    a = report('customer_cohort_active_counts.csv').set_index('cohort_month')
    n = report('customer_cohort_sizes.csv').set_index('cohort_month').cohort_size
    assert r.index.equals(a.index) and r.columns.equals(a.columns)
    np.testing.assert_allclose(r['0'], 100)
    np.testing.assert_allclose(r, a.div(n, axis=0)*100, equal_nan=True)
    for c in r.index:
        age = pd.Period('2018-08',freq='M').ordinal - pd.Period(c,freq='M').ordinal
        mask = np.array([int(h)>age for h in r.columns])
        assert r.loc[c].isna().to_numpy().tolist() == mask.tolist()
    assert n.sum() == len(report('customer_profiles.csv'))


def test_report_rfm_abc_reconciliation():
    x = report('customer_profiles.csv')
    for name in ['customer_rfm_summary.csv','customer_abc_summary.csv']:
        a = report(name)
        assert a.customers.sum() == len(x)
        assert a.gmv_brl.sum() == pytest.approx(x.observed_gmv_brl.sum(), abs=.01, rel=0)
    c = report('customer_gmv_concentration.csv').set_index('metric').value
    assert c['gini_coefficient'] == pytest.approx(seg.gini_coefficient(x.observed_gmv_brl))


def test_report_survival_reconciliation():
    p = report('customer_profiles.csv')
    k = report('customer_survival_curves.csv')
    k = k.loc[k['sample'].eq('all_customers')].sort_values('day')
    assert k.events.sum() == p.purchase_days.gt(1).sum()
    assert k.events.sum()+k.censored.sum() == len(p)
    assert k.survival.diff().dropna().le(1e-12).all()
    np.testing.assert_allclose(k.repeat_probability,1-k.survival)


def test_report_cluster_coverage():
    x = report('customer_cluster_profiles.csv')
    assert x.customer_unique_id.is_unique
    assert x.future_gmv_brl.notna().eq(x.future_observed).all()
    h = x.loc[x.split.eq('holdout')]
    s = report('customer_cluster_summary.csv')
    assert s.customers.sum() == len(h)
    assert s.future_eligible.sum() == h.future_observed.sum()


@pytest.mark.parametrize('name', ['customer_prediction_fold_audit.csv','customer_value_fold_audit.csv'])
def test_report_temporal_boundaries(name):
    x = report(name)
    u = x.loc[x.usable].copy()
    assert set(u.split) == {'development','holdout'}
    assert (pd.to_datetime(u.last_train_label_end) < pd.to_datetime(u.first_test_score)).all()
    assert set(u.loc[u.split.eq('holdout'),'month']).issubset({'2018-05','2018-06'})


def test_report_prediction_and_value_targets():
    p = report('customer_prediction_oof.csv.gz')
    v = report('customer_value_oof.csv.gz')
    for x, target, models in [(p,'target',pred.MODELS),(v,'future_gmv_brl',val.MODELS)]:
        assert not x.duplicated(['customer_unique_id','model']).any()
        assert x.groupby('customer_unique_id').model.nunique().eq(len(models)).all()
        assert x.groupby('customer_unique_id')[target].nunique().eq(1).all()
        assert (pd.to_datetime(x.score_date)+pd.Timedelta(days=60) <= pred.CUTOFF).all()
    assert p.probability.between(0,1).all() and v.predicted_gmv_brl.ge(0).all()
    a = p.loc[p.model.eq('historical_baseline'),['customer_unique_id','target','score_date','split']]
    b = v.loc[v.model.eq('historical_mean'),['customer_unique_id','future_gmv_brl','score_date','split']]
    x = a.merge(b,on=['customer_unique_id','score_date','split'],validate='one_to_one')
    # The monetary model can skip a development fold with too few
    # positive-GMV events even if the placed-order fold is usable.
    assert len(x) == len(b)
    assert len(x.loc[x.split.eq('holdout')]) == len(a.loc[a.split.eq('holdout')])
    assert x.future_gmv_brl.gt(0).le(x.target).all()


def test_report_model_selection():
    p = report('customer_prediction_summary.csv')
    v = report('customer_value_comparison.csv')
    pdsg = json.loads((REPORTS/'customer_prediction_design.json').read_text())
    vdsg = json.loads((REPORTS/'customer_value_design.json').read_text())
    d = p.loc[p.split.eq('development') & p.monthly_weighted_ap.notna()]
    assert pdsg['selected_on_development_monthly_weighted_ap'] == d.sort_values(['monthly_weighted_ap','model'],ascending=[False,True]).iloc[0].model
    d = v.loc[v.split.eq('development')].assign(complexity=lambda t:t.model.map({m:i for i,m in enumerate(val.MODELS)}))
    assert vdsg['selected_on_development_rmse'] == d.sort_values(['rmse_brl','complexity']).iloc[0].model


def test_report_economics_reconciliation():
    anchor = econ.load_anchor(REPORTS)
    a = report('customer_retention_economic_anchor.csv').iloc[0]
    for k in ['customers','positive_gmv_customers','baseline_positive_rate','conditional_gmv_brl','observed_total_gmv_brl']:
        assert a[k] == pytest.approx(anchor[k])
    s = report('customer_retention_scenarios.csv')
    assert len(s) == 270
    for r in s.itertuples(index=False):
        e = econ.economics(r.contacts,r.baseline_positive_rate,r.uplift_pp/100,r.incremental_gmv_per_success_brl,r.margin_rate,r.contact_cost_brl,r.coupon_brl,r.fixed_cost_brl)
        assert r.net_contribution_brl == pytest.approx(e['net_contribution_brl'],abs=1e-8)
    p = report('customer_retention_experiment_design.csv')
    assert len(p) == 8
    for r in p.itertuples(index=False):
        assert r.customers_per_arm == econ.sample_size(r.baseline_positive_rate,r.target_uplift_pp/100,r.alpha_two_sided,r.power)
        assert r.total_customers == 2*r.customers_per_arm
