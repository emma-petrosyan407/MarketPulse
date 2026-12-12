"""MarketPulse | Logistics intervention economics and constrained batch allocation.
Run from root: python -m src.logistics_decision. No database writes.
All intervention inputs are hypothetical; retrospective evaluation is not causal.
"""
from pathlib import Path
from itertools import product
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPORTS = Path('reports')
COSTS = (.5, 1., 2., 5.)
LOSSES = (10., 25., 50.)
EFFECTS = (.05, .15, .30)
BUDGETS = (250., 500., 1000.)
CAPACITY = .10
POLICIES = ('no_action','random_full','risk_full','positive_ev','random_matched','conservative_ev')


def allocate(probability, ids, cost, loss, efficacy, budget, capacity=CAPACITY):
    """Weights are deterministic binary decisions except expected randomized policies.
    Uniform intervention cost implies sorting by expected value solves the integer
    cardinality-constrained problem, with no obligation to spend the budget.
    """
    p = np.asarray(probability, dtype=float)
    ids = np.asarray(ids, dtype=str)
    if (not len(p) or len(ids)!=len(p) or len(set(ids))!=len(ids) or
            not np.isfinite(p).all() or ((p<0)|(p>1)).any() or
            not np.isfinite([cost,loss,efficacy,budget,capacity]).all() or
            cost<=0 or loss<0 or not 0<=efficacy<=1 or budget<0 or not 0<=capacity<=1):
        raise ValueError('Invalid allocation inputs')
    n = len(p)
    k = min(int(np.floor(n*capacity)),int(np.floor(budget/cost)),n)
    order = np.lexsort((ids,-p))
    def choose(value):
        w=np.zeros(n); eligible=order[value[order]>0][:k]; w[eligible]=1
        return w
    full=np.zeros(n); full[order[:k]]=1
    ev=choose(p*loss*efficacy-cost)
    # Uniform uncertainty rectangle: loss and efficacy may each be half nominal.
    # With nonnegative probability the lower corner is the worst case.
    robust=choose(p*(loss*.5)*(efficacy*.5)-cost)
    weights={'no_action':np.zeros(n),'random_full':np.full(n,k/n),
             'risk_full':full,'positive_ev':ev,'random_matched':np.full(n,ev.sum()/n),
             'conservative_ev':robust}
    for w in weights.values():
        if w.sum()>k+1e-8 or w.sum()*cost>budget+1e-8: raise ValueError('Budget/capacity exceeded')
    if np.dot(ev,p*loss*efficacy-cost)<-1e-8 or np.dot(robust,p*loss*efficacy*.25-cost)<-1e-8:
        raise ValueError('Optional allocation negative under its objective')
    return weights


def evaluate(g,w,cost,loss,efficacy):
    p=g.probability.to_numpy(float); y=g.target.to_numpy(float)
    n=float(w.sum()); spend=n*cost
    expected=float(np.dot(w,p)); observed=float(np.dot(w,y))
    return dict(orders=len(g),events=int(y.sum()),contacts=n,spend_brl=spend,
                predicted_events_in_group=expected,observed_events_in_group=observed,
                assumed_avoided_events_predicted=expected*efficacy,
                assumed_avoided_events_observed=observed*efficacy,
                predicted_net_brl=expected*efficacy*loss-spend,
                retrospective_scenario_net_brl=observed*efficacy*loss-spend,
                worst_case_predicted_net_brl=expected*efficacy*loss*.25-spend)


def run(oof,selected,reports=REPORTS):
    reports=Path(reports); reports.mkdir(parents=True,exist_ok=True)
    d=oof.loc[oof.model.eq(selected)].copy()
    if (d.empty or set(d.split)!={'development','holdout'} or d.order_id.isna().any() or
        d.order_id.duplicated().any() or not d.target.isin([0,1]).all() or
        not d.probability.between(0,1).all() or not d.top10_weight.between(0,1).all() or
        not np.allclose(d.groupby('month').top10_weight.sum(),d.groupby('month').size()*.1)):
        raise ValueError('Invalid selected OOF records')
    groups=list(d.groupby(['split','month'],sort=True)); rows=[]; anchors=[]
    for (split,month),g in groups:
        w=g.top10_weight.to_numpy(float); y=g.target.to_numpy(float); p=g.probability.to_numpy(float)
        for name,a in [('all_orders',np.ones(len(g))),('top10_fractional',w)]:
            anchors.append(dict(split=split,month=month,group=name,orders=len(g),contacts=a.sum(),
                observed_events=np.dot(a,y),predicted_events=np.dot(a,p)))
        for cost,loss,eff,budget in product(COSTS,LOSSES,EFFECTS,BUDGETS):
            ws=allocate(p,g.order_id,cost,loss,eff,budget)
            for name,w in ws.items():
                rows.append(dict(split=split,month=month,policy=name,cost_per_contact_brl=cost,
                    value_per_avoided_event_brl=loss,effective_prevention_fraction=eff,
                    monthly_budget_brl=budget,**evaluate(g,w,cost,loss,eff)))
    detail=pd.DataFrame(rows)
    keys=['split','policy','cost_per_contact_brl','value_per_avoided_event_brl','effective_prevention_fraction','monthly_budget_brl']
    summary=detail.groupby(keys,as_index=False).sum(numeric_only=True)
    summary['observed_event_capture_fraction']=summary.observed_events_in_group/summary.events.replace(0,np.nan)
    summary['observed_contact_event_rate']=summary.observed_events_in_group/summary.contacts.replace(0,np.nan)
    summary['predicted_contact_event_rate']=summary.predicted_events_in_group/summary.contacts.replace(0,np.nan)
    summary['break_even_effectiveness_predicted']=summary.spend_brl/(summary.predicted_events_in_group*summary.value_per_avoided_event_brl).replace(0,np.nan)
    summary['break_even_effectiveness_observed']=summary.spend_brl/(summary.observed_events_in_group*summary.value_per_avoided_event_brl).replace(0,np.nan)
    if not np.allclose(summary.loc[summary.policy.eq('no_action'),['contacts','spend_brl','predicted_net_brl','retrospective_scenario_net_brl']],0): raise ValueError('No action mismatch')
    a=pd.DataFrame(anchors).groupby(['split','group'],as_index=False).sum(numeric_only=True)
    a['observed_event_rate']=a.observed_events/a.contacts
    a['predicted_event_rate']=a.predicted_events/a.contacts
    frontier=[]
    for r in a.itertuples():
        for loss,eff in product(LOSSES,EFFECTS):
            frontier.append(dict(split=r.split,group=r.group,value_per_avoided_event_brl=loss,
                effective_prevention_fraction=eff,observed_event_rate=r.observed_event_rate,
                predicted_event_rate=r.predicted_event_rate,
                max_cost_predicted_brl=r.predicted_event_rate*loss*eff,
                max_cost_observed_scenario_brl=r.observed_event_rate*loss*eff))
    frontier=pd.DataFrame(frontier)
    for name,frame in [('monthly',detail),('summary',summary),('risk_anchors',a),('break_even',frontier)]:
        frame.to_csv(reports/f'logistics_decision_{name}.csv',index=False)
    example=summary.loc[summary.cost_per_contact_brl.eq(1)&summary.value_per_avoided_event_brl.eq(50)&summary.effective_prevention_fraction.eq(.15)&summary.monthly_budget_brl.eq(500)&summary.split.eq('holdout')].copy()
    fig,ax=plt.subplots(figsize=(9,4)); pos=np.arange(len(example));
    ax.bar(pos-.18,example.predicted_net_brl,width=.36,label='Forecast scenario')
    ax.bar(pos+.18,example.retrospective_scenario_net_brl,width=.36,label='Observed-risk scenario')
    ax.set_xticks(pos,example.policy,rotation=25,ha='right'); ax.axhline(0,color='gray'); ax.set_ylabel('Scenario net benefit (BRL)'); ax.legend(); fig.tight_layout(); fig.savefig(reports/'logistics_decision_example.png',dpi=150); plt.close(fig)
    meta=dict(status='SCENARIO AND PILOT PLANNING ONLY',selected_model=selected,
        scenarios_per_split=len(COSTS)*len(LOSSES)*len(EFFECTS)*len(BUDGETS),
        costs_brl=COSTS,losses_brl=LOSSES,effects=EFFECTS,monthly_budgets_brl=BUDGETS,capacity_fraction=CAPACITY,
        objective='risk * effective_prevention_fraction * value_per_avoided_event - intervention_cost; optional allocation',
        conservative='maximin over hypothetical rectangle: value and efficacy each 50%-100% nominal, fixed cost',
        example={'cost_brl':1,'value_brl':50,'effective_prevention_fraction':.15,'monthly_budget_brl':500},
        limitations=['Monthly retrospective batch ranking uses full month score distribution and volume; not an online purchase-time policy. Daily or queue-based pilot required.',
            'The endpoint is lack of confirmed timely delivery, including missing/invalid records, not necessarily real delay. Effective prevention fraction must include nonpreventable cases.',
            'No intervention effects, costs or loss amounts observed. No causal estimates; review coefficients and freight are not financial loss.',
            'Observed-risk scenario applies assumed prevention to retrospective events; not realized profit. Random policies use expected fractional assignments.',
            'Probability calibration and point-in-time feature availability not established for production; conservative input range does not address all model uncertainty.',
            'Uniform per-contact cost, benefit and efficacy, no fixed cost or interference; integer capacity floor; ties broken by order ID.',
            'No model or scenario selection on holdout; example is illustrative, not a recommended deployment.'])
    (reports/'logistics_decision_design.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('DEVELOPMENT SELECTED:',selected)
    print('RISK ANCHORS\n',a.round(5).to_string(index=False))
    print('HOLDOUT ILLUSTRATIVE SCENARIO (cost 1, value 50, effect 15%, monthly budget 500)')
    print(example[['policy','contacts','spend_brl','observed_events_in_group','predicted_net_brl','retrospective_scenario_net_brl','worst_case_predicted_net_brl']].round(3).to_string(index=False))
    print('Scenarios per split:',meta['scenarios_per_split'],'| Policies:',len(POLICIES))
    print('PASS: budget, capacity, optional allocation and no-action reconciliation')
    print('STATUS: SCENARIO AND PILOT PLANNING ONLY\nLOGISTICS DECISION ANALYSIS COMPLETED')
    return detail,summary,a,frontier,meta

if __name__=='__main__':
    from src.logistics_risk_diagnostics import load_oof
    oof,selected=load_oof(REPORTS)
    run(oof,selected)
