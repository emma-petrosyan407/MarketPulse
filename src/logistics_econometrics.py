"""MarketPulse | Delivery risk and review associations (retrospective).
Run from root: python -m src.logistics_econometrics
No database writes. Order-weighted descriptions; seller-clustered OLS/LPM.
Not causal, not a point-in-time prediction dataset.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.logistics_analytics import load_data, prepare, wilson, CUTOFF

REPORTS = Path('reports')
BANDS = ['early_7plus','early_1_6','on_promise_day','late_1_3','late_4_7','late_8_14','late_15plus']
BASE = 'interstate + log_gmv + log_items + C(customer_state) + C(purchase_month)'
FULL = BASE + ' + log_promised_days'


def analysis_frame(d):
    x = d.loc[d.sla_eligible].copy()
    if x.empty or not x.order_id.is_unique:
        raise ValueError('SLA sample empty or order grain invalid')
    x['late'] = x.is_late.astype(int)
    x['has_review'] = x.valid_review_rows.gt(0)
    if not x.has_review.eq(x.mean_review_score.notna()).all():
        raise ValueError('Review availability mismatch')
    if not x.loc[x.has_review,'mean_review_score'].between(1,5).all():
        raise ValueError('Invalid aggregated review score')
    x['low_review'] = x.mean_review_score.le(2).astype(float).where(x.has_review)
    x['delay_band'] = pd.cut(x.delay_calendar_days, [-np.inf,-7,-1,0,3,7,14,np.inf], labels=BANDS)
    if x.delay_band.isna().any():
        raise ValueError('Missing delay band for SLA order')
    x['promised_days'] = (x.promised_at.dt.normalize()-x.purchase_at.dt.normalize()).dt.days
    if x.promised_days.lt(0).any():
        raise ValueError('Invalid promised days')
    for c in ['customer_state','seller_state']:
        x[c] = x[c].astype('string').str.strip().str.upper().fillna('UNKNOWN')
        x[c] = x[c].replace('', 'UNKNOWN')
    # Use the same known-route, single-seller, financially valid sample in both specifications.
    x['adjustment_eligible'] = (x.seller_id.notna() & x.customer_state.ne('UNKNOWN') & x.seller_state.ne('UNKNOWN')
                                & x.merchandise_gmv_brl.gt(0) & x.item_rows.gt(0) & x.purchase_month.notna())
    x['interstate'] = x.customer_state.ne(x.seller_state).astype(int)
    x['log_gmv'] = np.log1p(x.merchandise_gmv_brl.where(x.merchandise_gmv_brl.gt(0)))
    x['log_items'] = np.log1p(x.item_rows.where(x.item_rows.gt(0)))
    x['log_promised_days'] = np.log1p(x.promised_days)
    # Plain strings for patsy, including compatibility with newer pandas string dtypes.
    for c in ['customer_state','purchase_month','seller_id']:
        x[c] = x[c].astype(object)
    return x


def describe_reviews(x, key):
    g = x.groupby(key, observed=True, sort=True).agg(
        sla_orders=('order_id','size'), reviewed_orders=('has_review','sum'),
        mean_review_score=('mean_review_score','mean'), low_review_orders=('low_review','sum'),
        mean_delay_days=('delay_calendar_days','mean')) .reset_index()
    g['review_coverage'] = g.reviewed_orders/g.sla_orders
    g['low_review_rate'] = g.low_review_orders/g.reviewed_orders.replace(0,np.nan)
    g['low_review_ci_lower'],g['low_review_ci_upper'] = wilson(g.low_review_orders,g.reviewed_orders)
    g['coverage_ci_lower'],g['coverage_ci_upper'] = wilson(g.reviewed_orders,g.sla_orders)
    return g


def fit_model(d, name, outcome, rhs, focal):
    # Cluster by seller to account for within-seller dependence. Not a seller fixed effect.
    groups = d.seller_id.astype(str)
    if len(d)<100 or groups.nunique()<30 or d[outcome].nunique()<2 or d[focal].nunique()<2:
        raise ValueError(f'Insufficient variation/independent seller clusters: {name}')
    model = smf.ols(f'{outcome} ~ {rhs}', data=d, missing='raise')
    if np.linalg.matrix_rank(model.exog) < model.exog.shape[1]:
        raise ValueError(f'Rank deficient specification: {name}')
    fit = model.fit(cov_type='cluster',cov_kwds={'groups':groups.to_numpy(), 'use_correction':True},use_t=True)
    ci=fit.conf_int()
    rows=[]
    for term in fit.params.index:
        rows.append({'model':name,'outcome':outcome,'term':term,'coefficient':fit.params[term],
                     'std_error':fit.bse[term],'ci_lower':ci.loc[term,0],'ci_upper':ci.loc[term,1],
                     'p_value':fit.pvalues[term],'orders':int(fit.nobs),'seller_clusters':groups.nunique(),
                     'r_squared':fit.rsquared,'outcome_mean':d[outcome].mean(),
                     'focal_term':term==focal,'unit':'score points' if outcome=='mean_review_score' else 'probability'})
    result=pd.DataFrame(rows)
    if not np.isfinite(result.loc[result.focal_term,['coefficient','std_error','ci_lower','ci_upper','p_value']]).all().all():
        raise ValueError(f'Non-finite focal estimate: {name}')
    return result


def analyze(d):
    x=analysis_frame(d)
    by_late=describe_reviews(x,'late'); by_band=describe_reviews(x,'delay_band')
    base=x.loc[x.adjustment_eligible].copy()
    rev=base.loc[base.has_review].copy()
    one=rev.loc[rev.valid_review_rows.eq(1)].copy()
    specs=[(base,'late_route_base','late',BASE,'interstate'),
           (base,'late_route_promise_adjusted','late',FULL,'interstate'),
           (base.assign(review_observed=base.has_review.astype(int)), 'review_availability','review_observed','late + '+FULL,'late'),
           (rev,'review_score_adjusted','mean_review_score','late + '+FULL,'late'),
           (rev,'low_review_adjusted','low_review','late + '+FULL,'late'),
           (one,'review_score_single_review','mean_review_score','late + '+FULL,'late')]
    coef=pd.concat([fit_model(*s) for s in specs],ignore_index=True)
    focus=coef.loc[coef.focal_term].copy()
    # Convert LPM coefficients to percentage points, keep rating differences in points.
    scale=np.where(focus.unit.eq('probability'),100,1)
    for c in ['coefficient','ci_lower','ci_upper']:
        focus[c+'_display']=focus[c]*scale
    focus['display_unit']=np.where(focus.unit.eq('probability'),'percentage points','score points')
    coverage=pd.DataFrame([{'sample':name,'orders':len(a),'late_orders':int(a.late.sum()),
                            'reviewed_orders':int(a.has_review.sum()),'seller_clusters':a.seller_id.nunique(),
                            'late_rate':a.late.mean(),'review_coverage':a.has_review.mean()}
                           for name,a in [('all_sla',x),('adjustment_sample',base),('reviewed_adjustment',rev),('single_valid_review',one)]])
    if by_late.sla_orders.sum()!=len(x) or by_band.sla_orders.sum()!=len(x) or by_late.reviewed_orders.sum()!=x.has_review.sum():
        raise ValueError('Review denominator reconciliation failed')
    return {'logistics_reviews_by_late':by_late,'logistics_reviews_by_delay_band':by_band,
            'logistics_econometric_coefficients':coef,'logistics_econometric_focus':focus,
            'logistics_econometric_coverage':coverage}


def save(results, reports=REPORTS):
    reports.mkdir(parents=True,exist_ok=True)
    for name,frame in results.items():
        frame.to_csv(reports/(name+'.csv'),index=False)
    b=results['logistics_reviews_by_delay_band']
    fig,ax=plt.subplots(figsize=(11,4.5))
    v=b.low_review_rate*100
    ax.bar(range(len(b)),v)
    ok=v.notna()
    ax.errorbar(np.arange(len(b))[ok],v[ok],yerr=[(v-b.low_review_ci_lower*100)[ok].clip(lower=0),(b.low_review_ci_upper*100-v)[ok].clip(lower=0)],fmt='none',color='black',capsize=3)
    ax.set_xticks(range(len(b)),b.delay_band.astype(str),rotation=25,ha='right')
    ax.set_ylabel('Orders with mean rating <= 2 (%)'); ax.set_title('Review dissatisfaction by calendar-day delay | reviewed SLA orders')
    fig.tight_layout(); fig.savefig(reports/'logistics_review_delay.png',dpi=150); plt.close(fig)
    design={'status':'ASSOCIATIONAL RESEARCH ONLY','observation_cutoff_exclusive':str(CUTOFF.date()),
            'unit':'order','review_definition':'Mean of valid 1-5 reviews per order; low if mean <=2; single-valid-review sensitivity.',
            'review_timing':'Final review snapshot; no timing restriction in current view. Reviews may post after observation cutoff; not predictive features.',
            'sla':'Observed valid delivered orders with valid promise; excludes unresolved orders.',
            'adjustment':'Single seller, known origin/destination, positive merchandise GMV, positive item count; order-weighted, customer-state and purchase-month fixed effects; seller-clustered standard errors.',
            'specifications':{'base':BASE,'promise_adjusted':FULL},
            'limitations':['No causal identification or random assignment','Seller clustering adjusts uncertainty, not seller confounding','Review selection and nonresponse may bias estimates','Promised duration may reflect route and operational policy; conditioning changes estimand','LPM can predict outside [0,1]; used for association only','Descriptive Wilson intervals ignore seller clustering','Nominal 95% intervals and p-values are exploratory, not multiplicity-adjusted','Final basket values and route not certified as available at order creation']}
    (reports/'logistics_econometric_design.json').write_text(json.dumps(design,indent=2),encoding='utf-8')


def main():
    print('Loading validated logistics view...',flush=True)
    d=prepare(*load_data())
    print('Fitting six seller-clustered association models...',flush=True)
    r=analyze(d); save(r)
    print('REVIEW COVERAGE AND SCORES\n',r['logistics_reviews_by_late'][['late','sla_orders','reviewed_orders','review_coverage','mean_review_score','low_review_rate']].to_string(index=False))
    print('ADJUSTED ASSOCIATIONS | 95% CI\n',r['logistics_econometric_focus'][['model','orders','seller_clusters','coefficient_display','ci_lower_display','ci_upper_display','display_unit','p_value']].to_string(index=False))
    print('PASS: review denominator reconciliation and focal estimate checks')
    print('STATUS: ASSOCIATIONAL RESEARCH ONLY')
    print('LOGISTICS ECONOMETRICS COMPLETED')

if __name__=='__main__':
    main()
