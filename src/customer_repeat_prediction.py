"""MarketPulse | Repeat order prediction (research only).
Landmark: end of day 7 after first observed placed order; next 60 days.
Run from repository root: python -m src.customer_repeat_prediction
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPORTS = Path('reports')
CUTOFF = pd.Timestamp('2018-08-31')
FIRST_COHORT = pd.Timestamp('2017-01-01')
LANDMARK, HORIZON, SEED = 7, 60, 42
MONTHS = pd.period_range('2017-07', '2018-06', freq='M')
HOLDOUT = pd.Period('2018-05', freq='M')
FEATURES = ['early_orders', 'early_days', 'active_span', 'first_hour_sin',
            'first_hour_cos', 'first_weekend', 'month_sin', 'month_cos']
MODELS = ['historical_baseline', 'segmented_baseline', 'logistic', 'random_forest', 'gradient_boosting']


def load_orders():
    from src.database import get_connection
    sql = '''SELECT o.order_id, c.customer_unique_id,
                    o.order_purchase_timestamp AS purchase_at
             FROM core.orders o LEFT JOIN core.customers c
               ON o.customer_id = c.customer_id
             WHERE o.order_purchase_timestamp < TIMESTAMP '2018-09-01'
                OR o.order_purchase_timestamp IS NULL'''
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            return pd.DataFrame(cur.fetchall(), columns=[c[0] for c in cur.description])


def build_dataset(orders):
    d = orders[['order_id', 'customer_unique_id', 'purchase_at']].copy()
    if d.order_id.isna().any() or not d.order_id.is_unique:
        raise ValueError('Missing or duplicated order identifier')
    d['purchase_at'] = pd.to_datetime(d.purchase_at, errors='raise')
    valid = (d.customer_unique_id.notna() & d.customer_unique_id.astype(str).str.strip().ne('')
             & d.purchase_at.notna() & (d.purchase_at < CUTOFF + pd.Timedelta(days=1)))
    excluded = int((~valid).sum())
    d = d.loc[valid].copy()
    if d.empty:
        raise ValueError('No valid orders')
    d['purchase_day'] = d.purchase_at.dt.normalize()
    d = d.sort_values(['purchase_at','order_id'])
    key = 'customer_unique_id'
    first = d.groupby(key, sort=False).purchase_at.first().rename('first_at')
    d = d.join(first, on=key)
    d['age'] = (d.purchase_day - d.first_at.dt.normalize()).dt.days
    early = d.loc[d.age.between(0, LANDMARK)]
    x = early.groupby(key).agg(early_orders=('order_id','size'), early_days=('purchase_day','nunique'), active_span=('age','max'))
    x = x.join(first)
    target = d.loc[d.age.gt(LANDMARK) & d.age.le(LANDMARK + HORIZON)].groupby(key).size()
    x['target'] = x.index.isin(target.index).astype(int)
    x['score_date'] = x.first_at.dt.normalize() + pd.Timedelta(days=LANDMARK)
    x['label_end'] = x.score_date + pd.Timedelta(days=HORIZON)
    x = x.loc[(x.first_at >= FIRST_COHORT) & (x.label_end <= CUTOFF)].copy()
    hour = x.first_at.dt.hour + x.first_at.dt.minute / 60
    x['first_hour_sin'] = np.sin(2*np.pi*hour/24)
    x['first_hour_cos'] = np.cos(2*np.pi*hour/24)
    x['first_weekend'] = (x.first_at.dt.dayofweek >= 5).astype(int)
    month = x.score_date.dt.month
    x['month_sin'] = np.sin(2*np.pi*(month-1)/12)
    x['month_cos'] = np.cos(2*np.pi*(month-1)/12)
    x['early_repeat'] = x.early_days.gt(1).astype(int)
    assert x.index.is_unique and x.early_days.le(x.early_orders).all()
    assert x.active_span.between(0, LANDMARK).all() and x.label_end.le(CUTOFF).all()
    assert np.isfinite(x[FEATURES]).all().all()
    return x.reset_index(), {'input_orders':len(orders),'excluded_invalid_or_outside_orders':excluded,'eligible_customers':len(x),'positive_customers':int(x.target.sum())}


def predict_models(train, test):
    y = train.target.to_numpy()
    p = float(y.mean())
    outputs = {'historical_baseline':np.full(len(test),p)}
    # Shrink sparse group rates toward the overall training rate (50 pseudo-observations).
    group = train.groupby('early_repeat').target.agg(['sum','count'])
    rates = (group['sum'] + 50*p)/(group['count']+50)
    outputs['segmented_baseline'] = test.early_repeat.map(rates).fillna(p).to_numpy()
    models = {
        'logistic':make_pipeline(StandardScaler(), LogisticRegression(C=0.3,max_iter=500)),
        'random_forest':RandomForestClassifier(n_estimators=100,max_depth=5,min_samples_leaf=50,random_state=SEED,n_jobs=2),
        'gradient_boosting':HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=7,min_samples_leaf=50,l2_regularization=5,random_state=SEED),
    }
    for name, model in models.items():
        model.fit(train[FEATURES],y)
        outputs[name] = model.predict_proba(test[FEATURES])[:,1]
    return outputs


def top_fraction_weights(p, fraction=.10):
    """Fractional tie handling: expected selection under random tie breaking."""
    p = np.asarray(p, dtype=float)
    k = max(1, int(np.ceil(len(p)*fraction)))
    threshold = np.partition(p, len(p)-k)[len(p)-k]
    above, tied = p > threshold, p == threshold
    w = above.astype(float)
    w[tied] = (k-above.sum())/tied.sum()
    assert np.isclose(w.sum(), k)
    return w


def metrics(y,p,weights=None):
    y,p = np.asarray(y),np.asarray(p,dtype=float)
    if len(y)==0 or not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all():
        raise ValueError('Invalid evaluation inputs')
    w = top_fraction_weights(p) if weights is None else np.asarray(weights)
    prevalence = y.mean()
    precision = float(w@y/w.sum())
    return {'customers':len(y),'events':int(y.sum()),'actual_rate_pct':100*prevalence,
            'mean_prediction_pct':100*p.mean(),
            'roc_auc':roc_auc_score(y,p) if np.unique(y).size==2 else np.nan,
            'average_precision':average_precision_score(y,p) if y.sum() else np.nan,
            'brier_score':brier_score_loss(y,p),
            'log_loss':log_loss(y,np.clip(p,1e-8,1-1e-8),labels=[0,1]),
            'top10_precision_pct':100*precision,'top10_lift':precision/prevalence if prevalence else np.nan,
            'top10_expected_events':float(w@y)}


def walk_forward(x, months=MONTHS):
    folds, predictions, audit = [], [], []
    for month in months:
        start = month.start_time
        end = (month+1).start_time
        train = x.loc[x.label_end < start].copy()
        test = x.loc[x.score_date.ge(start)&x.score_date.lt(end)].copy()
        split = 'holdout' if month >= HOLDOUT else 'development'
        usable = len(train)>=100 and train.target.sum()>=10 and train.target.nunique()==2 and len(test)>0
        audit.append({'month':str(month),'split':split,'train_n':len(train),'train_events':int(train.target.sum()),
                      'test_n':len(test),'test_events':int(test.target.sum()),'last_train_label_end':train.label_end.max(),
                      'first_test_score':test.score_date.min(),'usable':usable})
        if not usable:
            continue
        assert train.label_end.max()<test.score_date.min()
        assert not set(train.customer_unique_id).intersection(test.customer_unique_id)
        for name,p in predict_models(train,test).items():
            weights = top_fraction_weights(p)
            folds.append({'month':str(month),'split':split,'model':name,**metrics(test.target,p,weights)})
            part = test[['customer_unique_id','score_date','target']].copy()
            part['month'],part['split'],part['model'] = str(month),split,name
            part['probability'],part['top10_weight'] = p,weights
            predictions.append(part)
    if not predictions:
        raise ValueError('No usable time folds')
    pred = pd.concat(predictions,ignore_index=True)
    assert not pred.duplicated(['customer_unique_id','model']).any()
    assert pred.groupby('customer_unique_id').model.nunique().eq(len(MODELS)).all()
    return pd.DataFrame(folds),pred,pd.DataFrame(audit)


def monthly_ap(y,p,groups):
    # Within-month ranking; months without positive events are not informative for AP.
    values,weights=[],[]
    for idx in groups:
        if y[idx].sum():
            values.append(average_precision_score(y[idx],p[idx]));weights.append(len(idx))
    return float(np.average(values,weights=weights)) if weights else np.nan


def summarize(pred):
    rows=[]
    for (split,model),g in pred.groupby(['split','model']):
        g=g.reset_index(drop=True)
        groups=[v.index.to_numpy() for _,v in g.groupby('month')]
        ap=monthly_ap(g.target.to_numpy(),g.probability.to_numpy(),groups)
        rows.append({'split':split,'model':model,'folds':g.month.nunique(),'monthly_weighted_ap':ap,**metrics(g.target,g.probability,g.top10_weight)})
    result=pd.DataFrame(rows)
    dev=result.loc[result.split.eq('development') & result.monthly_weighted_ap.notna()]
    hold=result.loc[result.split.eq('holdout')]
    if dev.empty or hold.empty:
        raise ValueError('Both development and holdout are required')
    # Selection is made only on development predictions; holdout is not used to tune.
    selected=dev.sort_values(['monthly_weighted_ap','model'],ascending=[False,True]).iloc[0].model
    return result,selected


def paired_bootstrap(pred,selected,n_draws=1000):
    """Conditional on fitted models and observed months; stratified by month."""
    h=pred.loc[pred.split.eq('holdout') & pred.model.isin([selected,'historical_baseline'])]
    wide=h.pivot(index=['month','customer_unique_id','target'],columns='model',values='probability').reset_index()
    y=wide.target.to_numpy(); a=wide[selected].to_numpy(); b=wide.historical_baseline.to_numpy()
    groups=[g.index.to_numpy() for _,g in wide.groupby('month')]
    rng=np.random.default_rng(SEED)
    gains=[]
    for _ in range(n_draws):
        draw_groups=[rng.choice(g,len(g),replace=True) for g in groups]
        idx=np.concatenate(draw_groups)
        yy,aa,bb=y[idx],a[idx],b[idx]
        if yy.sum()==0:
            continue
        gains.append([monthly_ap(y,a,draw_groups)-monthly_ap(y,b,draw_groups),
                      np.mean((yy-bb)**2)-np.mean((yy-aa)**2)])
    rows=[]
    for j,(metric,point) in enumerate([('monthly_weighted_ap_gain',monthly_ap(y,a,groups)-monthly_ap(y,b,groups)),('brier_gain',np.mean((y-b)**2)-np.mean((y-a)**2))]):
        lo,hi=np.quantile(np.asarray(gains)[:,j],[.025,.975]) if gains else (np.nan,np.nan)
        rows.append({'selected_model':selected,'metric':metric,'gain':point,'ci_lower':lo,'ci_upper':hi,'valid_draws':len(gains)})
    return pd.DataFrame(rows)


def run(orders, reports=REPORTS):
    reports=Path(reports); reports.mkdir(parents=True,exist_ok=True)
    x,audit=build_dataset(orders)
    folds,pred,fold_audit=walk_forward(x)
    summary,selected=summarize(pred)
    uncertainty=paired_bootstrap(pred,selected)
    outputs={'customer_prediction_folds.csv':folds,'customer_prediction_summary.csv':summary,
             'customer_prediction_fold_audit.csv':fold_audit,'customer_prediction_oof.csv.gz':pred,
             'customer_prediction_uncertainty.csv':uncertainty}
    for name,frame in outputs.items():
        frame.to_csv(reports/name,index=False)
    audit.update({'selected_on_development_monthly_weighted_ap':selected,'landmark_days':LANDMARK,'target_horizon_days':HORIZON,
                  'holdout_months':['2018-05','2018-06'],'target':'placed order regardless of final status',
                  'features':FEATURES,'status':'RESEARCH ONLY','note':'No delivery outcomes, costs or basket amounts used. Holdout is temporal within the same historical extract.'})
    (reports/'customer_prediction_design.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    figdir=reports/'figures';figdir.mkdir(exist_ok=True)
    sample=summary.loc[summary.split.eq('holdout')].sort_values('monthly_weighted_ap')
    fig,ax=plt.subplots(figsize=(9,5));ax.barh(sample.model,sample.monthly_weighted_ap)
    baseline=sample.loc[sample.model.eq('historical_baseline'),'monthly_weighted_ap'].iloc[0]
    ax.axvline(baseline,linestyle='--',label='Historical baseline')
    ax.set_xlabel('Within-month weighted average precision');ax.set_title('MarketPulse | Temporal holdout');ax.legend();fig.tight_layout()
    fig.savefig(figdir/'customer_prediction_holdout.png',dpi=180);plt.close(fig)
    print('ELIGIBLE CUSTOMERS:',audit['eligible_customers'],'| EVENTS:',audit['positive_customers'])
    print('USABLE FOLDS:',int(fold_audit.usable.sum()),'of',len(fold_audit))
    print('DEVELOPMENT SELECTED:',selected)
    cols=['model','customers','events','monthly_weighted_ap','roc_auc','brier_score','top10_lift']
    print('HOLDOUT MODEL COMPARISON');print(sample[cols].round(5).to_string(index=False))
    print('PAIRED HOLDOUT BOOTSTRAP');print(uncertainty.round(6).to_string(index=False))
    print('PASS: Mature labels and disjoint fold customers')
    print('STATUS: RESEARCH ONLY');print('CUSTOMER REPEAT PREDICTION COMPLETED')
    return summary,uncertainty


if __name__=='__main__':
    run(load_orders())
