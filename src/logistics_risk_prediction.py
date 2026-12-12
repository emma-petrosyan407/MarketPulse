"""MarketPulse | Purchase-time risk of no recorded delivery by promised day.
Run: python -m src.logistics_risk_prediction. Research only, no DB writes.
Retrospective timestamps, no historical snapshots of promise or ingestion time.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPORTS = Path('reports')
CUTOFF = pd.Timestamp('2018-09-01')
FIRST = pd.Timestamp('2017-01-01')
MONTHS = pd.period_range('2017-07', '2018-06', freq='M')
HOLDOUT = pd.Period('2018-05', freq='M')
MAX_PROMISE = 60
SEED = 42
NUM = ['promise_days', 'hour_sin', 'hour_cos', 'weekday_sin', 'weekday_cos', 'month_sin', 'month_cos']
CAT = ['buyer_state']
FEATURES = NUM + CAT
MODELS = ['historical_baseline', 'segment_baseline', 'logistic', 'gradient_boosting']


def load_orders():
    from src.database import get_connection
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
            cur.execute("SET LOCAL statement_timeout = '120s'")
            cur.execute('''SELECT o.order_id, o.order_purchase_timestamp AS purchase_at,
                o.order_estimated_delivery_date AS promised_at,
                o.order_delivered_customer_date AS delivered_at,
                c.customer_state AS buyer_state
                FROM core.orders o LEFT JOIN core.customers c USING(customer_id)''')
            return pd.DataFrame(cur.fetchall(), columns=[c[0] for c in cur.description])


def build_dataset(raw):
    d = raw[['order_id','purchase_at','promised_at','delivered_at','buyer_state']].copy()
    if d.empty or d.order_id.isna().any() or not d.order_id.is_unique:
        raise ValueError('Invalid order grain')
    for c in ['purchase_at','promised_at','delivered_at']:
        d[c] = pd.to_datetime(d[c], errors='raise')
    d['label_ready'] = d.promised_at.dt.normalize() + pd.Timedelta(days=1)
    d['promise_days'] = (d.promised_at.dt.normalize()-d.purchase_at.dt.normalize()).dt.days
    scope = d.purchase_at.ge(FIRST) & d.purchase_at.lt(CUTOFF)
    valid = d.promise_days.between(0, MAX_PROMISE)
    mature = d.label_ready.le(CUTOFF)
    keep = scope & valid & mature
    audit = {'source_orders': len(d), 'purchase_scope_orders': int(scope.sum()),
             'excluded_invalid_or_outside_0_60_day_promise': int((scope & ~valid).sum()),
             'excluded_immature': int((scope & valid & ~mature).sum()), 'eligible_orders': int(keep.sum())}
    d = d.loc[keep].copy()
    if d.empty:
        raise ValueError('No mature orders with valid promise')
    observed = d.delivered_at.ge(d.purchase_at) & d.delivered_at.lt(CUTOFF)
    timely = observed & d.delivered_at.lt(d.label_ready)
    d['target'] = (~timely).astype(int)
    d['outcome'] = np.select([timely, observed], ['on_time','observed_late'], default='no_valid_delivery_by_cutoff')
    audit['outcome_counts'] = {str(k): int(v) for k,v in d.outcome.value_counts().items()}
    # Strict allowlist: no item aggregates, fulfillment events, review or status columns.
    d['buyer_state'] = d.buyer_state.astype('string').str.strip().str.upper().fillna('UNKNOWN').replace('', 'UNKNOWN').astype(str)
    hour = d.purchase_at.dt.hour + d.purchase_at.dt.minute/60
    for name, vals, period in [('hour',hour,24),('weekday',d.purchase_at.dt.day_of_week,7),('month',d.purchase_at.dt.month-1,12)]:
        d[name+'_sin'] = np.sin(2*np.pi*vals/period)
        d[name+'_cos'] = np.cos(2*np.pi*vals/period)
    d['promise_band'] = pd.cut(d.promise_days, [-1,7,14,21,30,45,60], labels=False).astype(int)
    d['month'] = d.purchase_at.dt.to_period('M')
    return d, audit


def split_month(d, month):
    start = month.start_time
    train = d.loc[d.purchase_at.lt(start) & d.label_ready.le(start)].copy()
    test = d.loc[d.month.eq(month)].copy()
    if train.empty or test.empty or train.target.nunique()!=2 or test.target.nunique()!=2:
        raise ValueError(f'Insufficient binary variation for {month}')
    if train.label_ready.max() > test.purchase_at.min() or set(train.order_id)&set(test.order_id):
        raise ValueError('Temporal overlap')
    return train,test


def segment_prediction(train,test):
    prior = train.target.mean()
    g = train.groupby(['buyer_state','promise_band'], observed=True).target.agg(['sum','count'])
    g['p'] = (g['sum']+100*prior)/(g['count']+100)
    keys = pd.MultiIndex.from_frame(test[['buyer_state','promise_band']])
    return g.p.reindex(keys).fillna(prior).to_numpy()


def fit_predict(train,test):
    pre = lambda: ColumnTransformer([('num',StandardScaler(),NUM),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CAT)])
    out = {'historical_baseline': np.full(len(test),train.target.mean()), 'segment_baseline':segment_prediction(train,test)}
    for name, estimator in [('logistic',LogisticRegression(max_iter=1000)),('gradient_boosting',HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=2,early_stopping=False,random_state=SEED))]:
        model=make_pipeline(pre(),estimator)
        model.fit(train[FEATURES],train.target)
        out[name]=model.predict_proba(test[FEATURES])[:,1]
    return out


def top_weight(p, fraction=.1):
    p=np.asarray(p,float)
    if not len(p) or not np.isfinite(p).all() or not 0<fraction<=1:
        raise ValueError('Invalid scores/fraction')
    budget=len(p)*fraction
    threshold=np.sort(p)[::-1][int(np.ceil(budget))-1]
    above=p>threshold; equal=p==threshold
    return above.astype(float)+equal*(budget-above.sum())/equal.sum()


def metrics(y,p,w):
    y=np.asarray(y); p=np.asarray(p); w=np.asarray(w)
    return dict(orders=len(y),events=int(y.sum()),event_rate=y.mean(),average_precision=average_precision_score(y,p),roc_auc=roc_auc_score(y,p),brier=brier_score_loss(y,p),log_loss=log_loss(y,p,labels=[0,1]),top10_event_rate=np.dot(y,w)/w.sum(),lift10=np.dot(y,w)/w.sum()/y.mean())


def walk_forward(d):
    folds=[]; predictions=[]; audit=[]
    for month in MONTHS:
        train,test=split_month(d,month)
        split='holdout' if month>=HOLDOUT else 'development'
        audit.append(dict(month=str(month),split=split,train_orders=len(train),train_events=int(train.target.sum()),train_latest_label_ready=train.label_ready.max().isoformat(),test_first_purchase=test.purchase_at.min().isoformat(),test_orders=len(test),test_events=int(test.target.sum()),test_observed_late=int(test.outcome.eq('observed_late').sum()),test_no_valid_delivery=int(test.outcome.eq('no_valid_delivery_by_cutoff').sum())))
        for name,p in fit_predict(train,test).items():
            if not np.isfinite(p).all() or ((p<0)|(p>1)).any(): raise ValueError('Invalid probabilities')
            w=top_weight(p)
            folds.append(dict(month=str(month),split=split,model=name,**metrics(test.target,p,w)))
            o=test[['order_id','purchase_at','label_ready','target','outcome','buyer_state','promise_days']].copy()
            o=o.assign(month=str(month),split=split,model=name,probability=p,top10_weight=w)
            predictions.append(o)
        print(f'{month}: {len(train):,} train | {len(test):,} score | {split}',flush=True)
    return pd.DataFrame(folds),pd.concat(predictions,ignore_index=True),pd.DataFrame(audit)


def summarize(folds,oof):
    rows=[]
    for (split,name),g in oof.groupby(['split','model']):
        f=folds.loc[folds.split.eq(split)&folds.model.eq(name)]
        m=metrics(g.target,g.probability,g.top10_weight)
        rows.append(dict(split=split,model=name,**m,monthly_weighted_ap=np.average(f.average_precision,weights=f.orders)))
    s=pd.DataFrame(rows)
    dev=s.loc[s.split.eq('development')].sort_values(['monthly_weighted_ap','brier','model'],ascending=[False,True,True])
    return s,str(dev.iloc[0].model)


def run(raw,reports=REPORTS):
    reports=Path(reports); reports.mkdir(parents=True,exist_ok=True)
    d,audit=build_dataset(raw)
    f,o,a=walk_forward(d); s,selected=summarize(f,o)
    if o.duplicated(['order_id','model']).any(): raise ValueError('Duplicate OOF scores')
    if not o.groupby('order_id').target.nunique().eq(1).all(): raise ValueError('Inconsistent labels')
    if not np.allclose(o.groupby(['month','model']).top10_weight.sum(),o.groupby(['month','model']).size()*.1): raise ValueError('Top decile budget mismatch')
    for name,frame in [('folds',f),('summary',s),('fold_audit',a)]: frame.to_csv(reports/f'logistics_risk_{name}.csv',index=False)
    o.to_csv(reports/'logistics_risk_oof.csv.gz',index=False,compression='gzip')
    design=dict(status='RESEARCH ONLY',selected_model=selected,selection='development order-weighted monthly average precision; Brier and name tie breakers',features=FEATURES,cutoff=str(CUTOFF.date()),max_promise_days=MAX_PROMISE,score_time='purchase timestamp',target='no valid delivery timestamp on or before end of promised calendar day',training='label_ready <= scoring month start; expanding window; monthly refits including matured earlier holdout outcomes, no reselection',limitations=['Retrospective snapshot: promise revisions and event recording times unavailable. Point-in-time availability not proven.','Missing and invalid delivery timestamps are counted as no confirmed timely delivery, not confirmed late.','Late vs unresolved breakdown uses later cutoff information only for retrospective audit, never a feature.','No item or seller attributes used because assignment time is not verified.','Purchase dates and promises use recorded local calendar, no time-zone conversion.'],audit=audit)
    (reports/'logistics_risk_design.json').write_text(json.dumps(design,indent=2,ensure_ascii=False),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(9,4))
    for name,g in f.groupby('model'): ax.plot(g.month,g.average_precision,marker='o',label=name)
    ax.axvline(str(HOLDOUT),ls='--',color='gray'); ax.set_ylabel('Average precision'); ax.tick_params(axis='x',rotation=45); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(reports/'logistics_risk_monthly_ap.png',dpi=140); plt.close(fig)
    print('TARGET AUDIT',json.dumps(audit,ensure_ascii=False))
    print('SELECTED ON DEVELOPMENT:',selected)
    print(s.loc[s.split.eq('holdout'),['model','orders','events','event_rate','monthly_weighted_ap','roc_auc','brier','lift10']].round(6).to_string(index=False))
    print('PASS: time boundaries, order grain, target and top-decile reconciliation')
    print('STATUS: RESEARCH ONLY\nLOGISTICS RISK PREDICTION COMPLETED')
    return f,o,a,s,design

if __name__=='__main__':
    run(load_orders())
