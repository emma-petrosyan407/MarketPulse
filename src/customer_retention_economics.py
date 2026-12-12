"""MarketPulse | Retention economics and prospective experiment planning.
Run from project root: python -m src.customer_retention_economics
Historical delivered GMV is a scale anchor, not a causal intervention effect.
"""
from pathlib import Path
from itertools import product
import json
import math
import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPORTS = Path('reports')
BASE = 'historical_mean'
N_CONTACTS = 1000
UPLIFTS_PP = [0, .25, .5, 1, 2]
MARGINS = [.10, .15, .20]
CONTACT_COSTS = [.10, .50, 1.00]
COUPONS = [0., 2.]
AMOUNT_MULTIPLIERS = [.5, 1., 1.5]
FIXED_COST = 100.


def load_anchor(reports=REPORTS):
    reports = Path(reports)
    pred = pd.read_csv(reports/'customer_value_oof.csv.gz',
                       usecols=['customer_unique_id','month','split','model','future_gmv_brl'])
    h = pred.loc[pred.split.eq('holdout') & pred.model.eq(BASE)].copy()
    if h.empty or h.customer_unique_id.isna().any() or h.customer_unique_id.duplicated().any():
        raise ValueError('Missing or duplicate holdout customers')
    y = h.future_gmv_brl.to_numpy(float)
    if not np.isfinite(y).all() or (y<0).any() or not (y>0).any():
        raise ValueError('Invalid or empty positive-GMV outcomes')
    comp = pd.read_csv(reports/'customer_value_comparison.csv')
    row = comp.loc[comp.split.eq('holdout') & comp.model.eq(BASE)]
    if len(row)!=1:
        raise ValueError('Expected exactly one holdout baseline row')
    r = row.iloc[0]
    if int(r.customers)!=len(y) or int(r.positive_gmv_customers)!=int((y>0).sum()):
        raise ValueError('Holdout counts do not reconcile')
    if not np.isclose(float(r.actual_total_brl),y.sum(),rtol=0,atol=.01):
        raise ValueError('Holdout GMV does not reconcile')
    design = json.loads((reports/'customer_value_design.json').read_text(encoding='utf-8'))
    if design.get('landmark_days')!=7 or design.get('target_horizon_days')!=60:
        raise ValueError('Unexpected value-model horizons')
    p = float((y>0).mean()); m = float(y[y>0].mean())
    if not np.isclose(p*m,y.mean(),rtol=0,atol=1e-10):
        raise ValueError('GMV decomposition failed')
    z = norm.ppf(.975); n=len(y); den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    anchor = {'customers':n,'positive_gmv_customers':int((y>0).sum()),
              'baseline_positive_rate':p,'baseline_rate_ci_lower':max(0.,center-half),
              'baseline_rate_ci_upper':min(1.,center+half),
              'conditional_gmv_brl':m,'observed_mean_gmv_brl':float(y.mean()),
              'observed_total_gmv_brl':float(y.sum()),'holdout_months':sorted(h.month.astype(str).unique().tolist())}
    return anchor


def economics(n,p0,u,m,margin,contact,coupon=0.,fixed=0.):
    """Coupon is paid once per customer with positive realized GMV in treatment.
    No coupon in control. No effect on already-expected GMV except coupon cost.
    u is absolute causal lift in positive-GMV probability (assumed, not fitted).
    """
    vals = np.array([n,p0,u,m,margin,contact,coupon,fixed],float)
    if not np.isfinite(vals).all() or n<0 or int(n)!=n or not 0<=p0<=1 or not 0<=u<=1-p0 or m<=0 or not 0<=margin<=1 or min(contact,coupon,fixed)<0:
        raise ValueError('Invalid economics parameters')
    if n==0:
        return {'incremental_gmv_brl':0.,'incremental_contribution_brl':0.,'program_cost_brl':0.,'net_contribution_brl':0.,'break_even_uplift_pp':0.,'max_contact_cost_brl':0.}
    extra=n*u*m
    costs=n*contact+n*(p0+u)*coupon+fixed
    contribution=extra*margin
    denom=m*margin-coupon
    required=(contact+p0*coupon+fixed/n)/denom if denom>0 else np.inf
    return {'incremental_gmv_brl':extra,'incremental_contribution_brl':contribution,
            'program_cost_brl':costs,'net_contribution_brl':contribution-costs,
            'break_even_uplift_pp':100*required if required<=1-p0 else np.nan,
            'max_contact_cost_brl':u*m*margin-(p0+u)*coupon-fixed/n}


def sample_size(p0,delta,alpha=.05,power=.80):
    """Normal-approximation two-sided equal-arm test of independent proportions."""
    if not 0<p0<1 or not 0<delta<1-p0 or not 0<alpha<1 or not .5<power<1:
        raise ValueError('Invalid experiment assumptions')
    p1=p0+delta; pbar=(p0+p1)/2
    a=norm.ppf(1-alpha/2)*math.sqrt(2*pbar*(1-pbar))
    b=norm.ppf(power)*math.sqrt(p0*(1-p0)+p1*(1-p1))
    n=math.ceil(((a+b)/delta)**2)
    return n


def run(reports=REPORTS):
    reports=Path(reports); anchor=load_anchor(reports)
    p0=anchor['baseline_positive_rate']; m=anchor['conditional_gmv_brl']
    rows=[]
    for uplift,margin,cost,coupon,mult in product(UPLIFTS_PP,MARGINS,CONTACT_COSTS,COUPONS,AMOUNT_MULTIPLIERS):
        if p0+uplift/100>1: continue
        rows.append({'contacts':N_CONTACTS,'baseline_positive_rate':p0,'uplift_pp':uplift,
                     'margin_rate':margin,'contact_cost_brl':cost,'coupon_brl':coupon,
                     'fixed_cost_brl':FIXED_COST,'incremental_gmv_per_success_brl':m*mult,'amount_multiplier':mult,
                     **economics(N_CONTACTS,p0,uplift/100,m*mult,margin,cost,coupon,FIXED_COST)})
    grid=pd.DataFrame(rows)
    no=economics(0,p0,0,m,.15,.5,0,FIXED_COST)
    assert no['net_contribution_brl']==0
    assert (grid.loc[grid.uplift_pp.eq(0),'net_contribution_brl']<0).all()
    assert np.allclose(grid.net_contribution_brl,grid.incremental_contribution_brl-grid.program_cost_brl)
    base=grid.loc[grid.margin_rate.eq(.15)&grid.coupon_brl.eq(0)&grid.amount_multiplier.eq(1)].copy()
    plans=[]
    for delta_pp in [.25,.5,1,2]:
        if p0+delta_pp/100>=1: continue
        for power in [.8,.9]:
            n=sample_size(p0,delta_pp/100,power=power)
            plans.append({'baseline_positive_rate':p0,'target_uplift_pp':delta_pp,'alpha_two_sided':.05,'power':power,
                          'customers_per_arm':n,'total_customers':2*n,
                          'expected_control_events':n*p0,'expected_treatment_events':n*(p0+delta_pp/100),
                          'approximation_warning':min(n*p0,n*(1-p0),n*(p0+delta_pp/100),n*(1-p0-delta_pp/100))<10,
                          'within_historical_holdout_size':2*n<=anchor['customers']})
    plans=pd.DataFrame(plans)
    pd.DataFrame([anchor]).to_csv(reports/'customer_retention_economic_anchor.csv',index=False)
    grid.to_csv(reports/'customer_retention_scenarios.csv',index=False)
    base.to_csv(reports/'customer_retention_base_sensitivity.csv',index=False)
    plans.to_csv(reports/'customer_retention_experiment_design.csv',index=False)
    design={'status':'SCENARIO AND EXPERIMENT PLANNING ONLY','anchor':anchor,'contacts':N_CONTACTS,'fixed_cost_brl':FIXED_COST,
            'assumptions':{'uplifts_pp':UPLIFTS_PP,'margin_rates':MARGINS,'contact_costs_brl':CONTACT_COSTS,'coupons_brl':COUPONS,'amount_multipliers':AMOUNT_MULTIPLIERS},
            'notes':['All intervention parameters are illustrative, not estimated causal effects or observed costs.','Coupon charged once for every treated customer with positive delivered GMV, including baseline purchasers; no coupon in control.','No support is a feasible zero incremental contribution benchmark.','Baseline GMV is observed in the holdout of the 60-day realized-GMV target; it is not lifetime CLV.','Assumes no spillovers, no displacement of baseline GMV, constant marginal contribution, and no effect beyond the modeled window.','Sample sizes are approximate for equal-arm individual randomized tests of the positive-GMV endpoint; not powered for net contribution. Validate with exact/simulation methods if events are sparse.','Historical holdout size comparison is illustrative, not a statement of future recruitment capacity.']}
    (reports/'customer_retention_economics_design.json').write_text(json.dumps(design,indent=2,allow_nan=False),encoding='utf-8')
    figdir=reports/'figures';figdir.mkdir(exist_ok=True)
    pivot=base.pivot(index='contact_cost_brl',columns='uplift_pp',values='net_contribution_brl')
    v=pivot.to_numpy(); vmax=max(float(np.abs(v).max()),1.)
    fig,ax=plt.subplots(figsize=(9,4.8)); im=ax.imshow(v,aspect='auto',cmap='RdYlGn',vmin=-vmax,vmax=vmax)
    ax.set_xticks(range(len(pivot.columns)),labels=[str(x) for x in pivot.columns]);ax.set_yticks(range(len(pivot.index)),labels=[str(x) for x in pivot.index])
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):ax.text(j,i,f'{v[i,j]:.0f}',ha='center',va='center',fontsize=9)
    ax.set_xlabel('Assumed causal uplift (percentage points)');ax.set_ylabel('Contact cost (BRL/customer)');ax.set_title('MarketPulse | Illustrative retention net contribution\n15% margin, no coupon, 100 BRL fixed cost, 1,000 contacts');fig.colorbar(im,ax=ax,label='BRL');fig.tight_layout();fig.savefig(figdir/'customer_retention_sensitivity.png',dpi=180);plt.close(fig)
    print('HISTORICAL ANCHOR'); print(pd.DataFrame([anchor]).round(6).to_string(index=False))
    print('BASE SCENARIO NET CONTRIBUTION (BRL)');print(pivot.round(2).to_string())
    print('BREAK-EVEN UPLIFT (PP) | 15% MARGIN, NO COUPON');print(base[['contact_cost_brl','break_even_uplift_pp']].drop_duplicates().round(4).to_string(index=False))
    print('EXPERIMENT SAMPLE SIZE | 80% POWER');print(plans.loc[plans.power.eq(.8),['target_uplift_pp','customers_per_arm','total_customers']].to_string(index=False))
    print('PASS: Holdout GMV and count reconciliation');print('PASS: No-program and scenario accounting');print('Scenarios:',len(grid));print('STATUS: SCENARIO AND EXPERIMENT PLANNING ONLY');print('CUSTOMER RETENTION ECONOMICS COMPLETED')
    return anchor,grid,plans


if __name__=='__main__':
    run()
