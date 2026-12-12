"""MarketPulse Day 9: synthetic unit tests and local report contracts.
Run from repository root: python -m pytest tests/test_logistics_intelligence.py -v
No database writes, no model fitting, no report changes.
"""
from pathlib import Path
from itertools import combinations
import json
import numpy as np
import pandas as pd
import pytest
from src import logistics_analytics as analytics
from src import logistics_econometrics as econ
from src import logistics_risk_prediction as risk
from src import logistics_risk_diagnostics as diag
from src import logistics_decision as decision

REPORTS = Path('reports')

def report(name):
    path=REPORTS/f'{name}.csv'
    assert path.is_file(), f'Missing report: {path}'
    d=pd.read_csv(path)
    assert not d.empty, f'Empty report: {path}'
    return d

def design(name):
    return json.loads((REPORTS/f'{name}.json').read_text(encoding='utf-8'))

def sample_raw():
    return pd.DataFrame({'order_id':list('abcdefg'),
        'purchase_at':['2018-05-01 09:00:00']*5+['2018-08-30 09:00:00','2018-05-01 09:00:00'],
        'promised_at':['2018-05-03']*5+['2018-09-03','2018-04-30'],
        'delivered_at':['2018-05-03 23:59:59','2018-05-04 00:00:00',None,'2018-04-30 09:00:00','2018-05-02 09:00:00',None,None],
        'buyer_state':['SP']*7})

def test_unit_wilson():
    lo,hi=analytics.wilson([0,50,100,0],[100,100,100,0])
    assert lo[0]==pytest.approx(0,abs=1e-12)
    assert hi[2]==pytest.approx(1)
    assert lo[1]==pytest.approx(1-hi[1])
    assert np.isnan(lo[-1]) and np.isnan(hi[-1])

def test_unit_promised_day_boundary():
    d,a=risk.build_dataset(sample_raw()); d=d.set_index('order_id')
    assert d.target.to_dict()==dict(a=0,b=1,c=1,d=1,e=0)
    assert d.loc['b','outcome']=='observed_late'
    assert d.loc['c','outcome']==d.loc['d','outcome']=='no_valid_delivery_by_cutoff'
    assert a['excluded_immature']==1 and a['excluded_invalid_or_outside_0_60_day_promise']==1

def test_unit_no_future_features():
    raw=sample_raw(); a,_=risk.build_dataset(raw)
    raw['delivered_at']=None; raw['review_score']=1; raw['order_status']='cancelled'
    b,_=risk.build_dataset(raw)
    pd.testing.assert_frame_equal(a[risk.FEATURES],b[risk.FEATURES])
    assert not a.target.equals(b.target)

def test_unit_temporal_training():
    d=pd.DataFrame({'order_id':list('abcdex'),'purchase_at':pd.to_datetime(['2018-04-01']*3+['2018-05-01']*3),
        'label_ready':pd.to_datetime(['2018-04-10','2018-05-01','2018-05-02','2018-05-03','2018-05-03','2018-05-03']),
        'month':pd.PeriodIndex(['2018-04']*3+['2018-05']*3,freq='M'),'target':[0,1,1,0,1,0]})
    tr,te=risk.split_month(d,pd.Period('2018-05',freq='M'))
    assert set(tr.order_id)=={'a','b'} and set(te.order_id)=={'d','e','x'}

def test_unit_fractional_ties():
    w=risk.top_weight([.9,.8,.8,.1],.5)
    np.testing.assert_allclose(w,[1,.5,.5,0]); assert w.sum()==2

def test_unit_review_denominator():
    d=pd.DataFrame({'late':[0,0,1,1],'order_id':list('abcd'),'has_review':[True,False,True,True],
        'mean_review_score':[5,np.nan,1,4],'low_review':[0,np.nan,1,0],'delay_calendar_days':[-1,-1,2,2]})
    r=econ.describe_reviews(d,'late').set_index('late')
    assert r.loc[0,'review_coverage']==.5 and r.loc[1,'low_review_rate']==.5
    assert r.reviewed_orders.sum()==3

def test_unit_calibration_edges():
    d=pd.DataFrame({'probability':[0,.025,.5,1],'target':[0,1,0,1]})
    r=diag.reliability(d); assert r.orders.sum()==4 and r.events.sum()==2
    assert r.iloc[-1].mean_probability==.75

def test_unit_allocation_exact():
    rng=np.random.default_rng(42)
    for _ in range(30):
        p=rng.uniform(0,1,8); c=1; benefit=4
        w=decision.allocate(p,[str(i) for i in range(8)],c,20,.2,3,.5)
        for policy,scale in [('positive_ev',1),('conservative_ev',.25)]:
            v=p*benefit*scale-c
            expected=max(sum(v[i] for i in subset) for k in range(4) for subset in combinations(range(8),k))
            assert np.dot(w[policy],v)==pytest.approx(expected)

def test_unit_optional_and_matched():
    w=decision.allocate([.1,.2,.3,.4],list('abcd'),2,10,.1,10,1)
    assert w['positive_ev'].sum()==w['conservative_ev'].sum()==w['random_matched'].sum()==0
    assert w['no_action'].sum()==0 and w['risk_full'].sum()==4
    with pytest.raises(ValueError): decision.allocate([1.1],['x'],1,10,.1,10,1)

def test_unit_economic_accounting():
    g=pd.DataFrame({'probability':[.1,.4],'target':[0,1]})
    r=decision.evaluate(g,np.array([0,1]),1,50,.15)
    assert r['predicted_net_brl']==pytest.approx(2)
    assert r['retrospective_scenario_net_brl']==pytest.approx(6.5)
    assert r['worst_case_predicted_net_brl']==pytest.approx(-.25)

# Actual report contracts; deliberately fail if the required artifacts are missing.
def test_report_kpis():
    k=report('logistics_kpis').iloc[0]
    assert k.orders>=k.sla_orders>=k.late_orders>=0
    assert k.on_time_orders+k.late_orders==k.sla_orders
    assert k.late_rate==pytest.approx(k.late_orders/k.sla_orders)
    assert k.due_not_confirmed_on_time_rate==pytest.approx((k.due_late_orders+k.due_without_valid_delivery)/k.promised_due_orders)
    assert k.freight_to_gmv_ratio==pytest.approx(k.matched_freight_brl/k.matched_gmv_brl)

def test_report_group_totals():
    k=report('logistics_kpis').iloc[0]; a=report('logistics_coverage_audit').iloc[0]
    assert a.scope_orders==k.orders and a.all_orders==a.scope_orders+a.outside_scope_orders
    for name in ['logistics_monthly','logistics_customer_states']:
        r=report(name)
        for c in ['orders','sla_orders','late_orders','matched_gmv_brl','matched_freight_brl']:
            assert r[c].sum()==pytest.approx(k[c])
    for name in ['logistics_state_flows','logistics_route_types','logistics_seller_summary']:
        assert report(name).orders.sum()==a.single_seller_scope_orders

def test_report_reviews():
    k=report('logistics_kpis').iloc[0]; a=report('logistics_reviews_by_late'); b=report('logistics_reviews_by_delay_band')
    assert a.sla_orders.sum()==b.sla_orders.sum()==k.sla_orders
    assert a.reviewed_orders.sum()==b.reviewed_orders.sum()
    assert a.low_review_orders.sum()==b.low_review_orders.sum()
    assert (a.reviewed_orders<=a.sla_orders).all()

def test_report_regressions():
    f=report('logistics_econometric_focus'); c=report('logistics_econometric_coefficients')
    assert len(f)==6 and f.model.is_unique
    assert (f.ci_lower<=f.coefficient).all() and (f.ci_upper>=f.coefficient).all()
    for r in f.itertuples():
        a=c.loc[c.model.eq(r.model)&c.term.eq(r.term)]
        assert len(a)==1 and a.iloc[0].coefficient==pytest.approx(r.coefficient)

def test_report_time_boundaries():
    a=report('logistics_risk_fold_audit'); f=report('logistics_risk_folds')
    assert len(a)==len(risk.MONTHS) and len(f)==len(a)*len(risk.MODELS)
    assert (pd.to_datetime(a.train_latest_label_ready)<=pd.to_datetime(a.month+'-01')).all()
    assert (pd.to_datetime(a.train_latest_label_ready)<=pd.to_datetime(a.test_first_purchase)).all()
    assert (a.test_events==a.test_observed_late+a.test_no_valid_delivery).all()

def test_report_oof_selection():
    o,selected=diag.load_oof(REPORTS); s=report('logistics_risk_summary')
    for (split,model),g in o.groupby(['split','model']):
        r=s.loc[s.split.eq(split)&s.model.eq(model)].iloc[0]
        assert r.orders==len(g) and r.events==g.target.sum()
        assert r.brier==pytest.approx(np.mean((g.target-g.probability)**2))
    assert selected==design('logistics_risk_diagnostics')['selected_model']==design('logistics_decision_design')['selected_model']

def test_report_calibration():
    b=report('logistics_risk_calibration_bins'); s=report('logistics_risk_calibration_summary')
    for r in s.itertuples():
        x=b.loc[b.split.eq(r.split)&b.model.eq(r.model)]
        assert x.orders.sum()==r.orders and x.events.sum()==r.events
        assert np.average(abs(x.mean_probability-x.observed_rate),weights=x.orders)==pytest.approx(r.ece,abs=1e-12)

def test_report_uncertainty():
    o,selected=diag.load_oof(REPORTS); b=report('logistics_risk_paired_uncertainty')
    expected=diag.gains(diag.paired_frame(o,selected))
    names=['monthly_weighted_ap_gain','pooled_auc_gain','brier_gain','fixed_top10_event_rate_gain']
    b=b.set_index('metric').loc[names]
    np.testing.assert_allclose(b.gain,expected,atol=1e-10)
    assert (b.ci_low<=b.ci_high).all() and (b.draws>=950).all()

def test_report_decision_constraints():
    d=report('logistics_decision_monthly'); s=report('logistics_decision_summary'); m=design('logistics_decision_design')
    assert len(s)==2*m['scenarios_per_split']*len(decision.POLICIES)
    assert (d.contacts<=np.floor(d.orders*m['capacity_fraction'])+1e-8).all()
    assert (d.spend_brl<=d.monthly_budget_brl+1e-8).all()
    np.testing.assert_allclose(d.spend_brl,d.contacts*d.cost_per_contact_brl,atol=1e-8)
    np.testing.assert_allclose(d.retrospective_scenario_net_brl,d.observed_events_in_group*d.effective_prevention_fraction*d.value_per_avoided_event_brl-d.spend_brl,atol=1e-8)
    assert (d.loc[d.policy.eq('positive_ev'),'predicted_net_brl']>=-1e-8).all()
    assert (d.loc[d.policy.eq('conservative_ev'),'worst_case_predicted_net_brl']>=-1e-8).all()
    assert (d.loc[d.policy.eq('no_action'),'spend_brl']==0).all()
    keys=['split','policy','cost_per_contact_brl','value_per_avoided_event_brl','effective_prevention_fraction','monthly_budget_brl']
    a=d.groupby(keys).retrospective_scenario_net_brl.sum().sort_index()
    b=s.set_index(keys).retrospective_scenario_net_brl.sort_index()
    pd.testing.assert_series_equal(a,b,check_exact=False,rtol=1e-9,atol=1e-8)

def test_report_decision_risk_anchors():
    o,selected=diag.load_oof(REPORTS); a=report('logistics_decision_risk_anchors'); o=o.loc[o.model.eq(selected)]
    for r in a.itertuples():
        x=o.loc[o.split.eq(r.split)]; w=x.top10_weight.to_numpy() if r.group=='top10_fractional' else np.ones(len(x))
        assert r.contacts==pytest.approx(w.sum())
        assert r.observed_events==pytest.approx(np.dot(w,x.target))
        assert r.predicted_events==pytest.approx(np.dot(w,x.probability))
