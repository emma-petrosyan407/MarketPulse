"""MarketPulse | Fixed-horizon customer value, not financial lifetime CLV.
Run from project root: python -m src.customer_value
The monetary target is new orders placed on days 8..67 and delivered by
end of day 67. Only recorded merchandise value is counted, not freight.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.customer_repeat_prediction import (
    build_dataset, FEATURES, CUTOFF, LANDMARK, HORIZON, MONTHS, HOLDOUT
)

REPORTS = Path('reports')
SEED = 42
CALIBRATION = pd.Timestamp('2018-03-31')
BASE = 'historical_mean'
MODELS = [BASE, 'segmented_mean', 'two_part_logistic', 'direct_random_forest']


def load_orders():
    from src.database import get_connection
    sql = '''SELECT o.order_id, c.customer_unique_id,
                    o.order_purchase_timestamp AS purchase_at,
                    o.order_delivered_customer_date AS delivered_at,
                    o.order_status,
                    s.item_value::double precision AS gmv_brl
             FROM core.orders o LEFT JOIN core.customers c
               ON o.customer_id = c.customer_id
             LEFT JOIN mart.order_summary s ON o.order_id = s.order_id
             WHERE o.order_purchase_timestamp < TIMESTAMP '2018-09-01'
                OR o.order_purchase_timestamp IS NULL'''
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            return pd.DataFrame(cur.fetchall(), columns=[c[0] for c in cur.description])


def prepare(orders):
    # Reuse the placed-order universe and feature definitions from day 8.
    x, audit = build_dataset(orders)
    d = orders.copy()
    d['purchase_at'] = pd.to_datetime(d.purchase_at, errors='raise')
    d['delivered_at'] = pd.to_datetime(d.delivered_at, errors='raise')
    d['gmv_brl'] = pd.to_numeric(d.gmv_brl, errors='raise')
    d = d.merge(x[['customer_unique_id','score_date','label_end']],
                on='customer_unique_id', how='inner', validate='many_to_one')
    day = d.purchase_at.dt.normalize()
    future = d.loc[day.gt(d.score_date) & day.le(d.label_end)].copy()
    by_end = future.delivered_at.lt(future.label_end + pd.Timedelta(days=1))
    chronological = future.delivered_at.ge(future.purchase_at)
    valid_gmv = np.isfinite(future.gmv_brl) & future.gmv_brl.gt(0)
    # If recorded delivery in the window has invalid amounts or chronology,
    # stop rather than silently encode that financial outcome as zero.
    bad = by_end & (~chronological | ~valid_gmv)
    if bad.any():
        raise ValueError(f'{int(bad.sum())} future deliveries have invalid chronology/GMV; audit required')
    fulfilled = future.loc[by_end & chronological & valid_gmv]
    realized = fulfilled.groupby('customer_unique_id').gmv_brl.sum()
    x['future_gmv_brl'] = x.customer_unique_id.map(realized).fillna(0.0)
    x['positive_gmv'] = x.future_gmv_brl.gt(0).astype(int)
    if not np.isclose(x.future_gmv_brl.sum(), fulfilled.gmv_brl.sum(), rtol=0, atol=.01):
        raise ValueError('Future GMV reconciliation failed')
    if not x.positive_gmv.le(x.target).all():
        raise ValueError('Fulfilled order without placed-order event')
    audit.update({'future_placed_orders':len(future), 'future_delivered_by_horizon_orders':len(fulfilled),
                  'future_delivered_status_missing_timestamp':int((future.order_status.eq('delivered') & future.delivered_at.isna()).sum()),
                  'future_delivery_after_horizon':int((future.delivered_at.ge(future.label_end + pd.Timedelta(days=1))).sum()),
                  'future_deliveries_with_non_delivered_final_status':int((~fulfilled.order_status.eq('delivered')).sum()),
                  'positive_gmv_customers':int(x.positive_gmv.sum()), 'total_future_gmv_brl':float(x.future_gmv_brl.sum())})
    return x, audit


def readiness(orders):
    """Diagnostics for day-level transaction frequency on a fixed calibration date.
    Use placed order dates and count repeat-day GMV only for orders whose delivery
    was observed by calibration end. This is a screen, not a fitted BG/NBD test.
    """
    d = orders.copy()
    d['purchase_at'] = pd.to_datetime(d.purchase_at)
    d['delivered_at'] = pd.to_datetime(d.delivered_at)
    d['gmv_brl'] = pd.to_numeric(d.gmv_brl)
    d = d.loc[d.customer_unique_id.notna() & d.customer_unique_id.astype(str).str.strip().ne('') &
              d.purchase_at.lt(CALIBRATION + pd.Timedelta(days=1))].copy()
    d['day'] = d.purchase_at.dt.normalize()
    d['first_day'] = d.groupby('customer_unique_id').day.transform('min')
    # Exclude tiny early cohorts and require at least 90 days of calibration exposure.
    d = d.loc[d.first_day.ge('2017-01-01') & d.first_day.le(CALIBRATION - pd.Timedelta(days=90))]
    frequency = d.groupby('customer_unique_id').day.nunique() - 1
    repeat = d.loc[d.day.gt(d.first_day) & d.delivered_at.ge(d.purchase_at) &
                   d.delivered_at.lt(CALIBRATION + pd.Timedelta(days=1)) &
                   np.isfinite(d.gmv_brl) & d.gmv_brl.gt(0)]
    daily = repeat.groupby(['customer_unique_id','day']).gmv_brl.sum()
    m = daily.groupby(level=0).agg(['mean','size']).join(frequency.rename('placed_frequency'))
    enough = m.loc[m['size'].ge(2)]
    rho = np.nan
    if len(enough)>=3 and enough.placed_frequency.nunique()>1 and enough['mean'].nunique()>1:
        rho = float(spearmanr(enough.placed_frequency, enough['mean']).statistic)
    return pd.DataFrame([{'calibration_end':str(CALIBRATION.date()), 'customers':len(frequency),
        'zero_repeat_days':int(frequency.eq(0).sum()), 'one_or_more_repeat_days':int(frequency.ge(1).sum()),
        'two_or_more_repeat_days':int(frequency.ge(2).sum()), 'repeaters_with_fulfilled_repeat_day_gmv':len(m),
        'two_or_more_fulfilled_repeat_days':len(enough), 'spearman_frequency_vs_mean_repeat_day_gmv':rho,
        'status':'DIAGNOSTIC ONLY - no BG/NBD or Gamma-Gamma fit or lifetime extrapolation'}])


def predict(train,test):
    y = train.future_gmv_brl.to_numpy(float)
    mean = float(y.mean())
    outputs = {BASE:np.full(len(test),mean)}
    g = train.groupby('early_repeat').future_gmv_brl.agg(['sum','count'])
    rates = (g['sum']+100*mean)/(g['count']+100)
    outputs['segmented_mean'] = test.early_repeat.map(rates).fillna(mean).to_numpy()
    positive = train.loc[train.positive_gmv.eq(1)]
    conditional = float(positive.future_gmv_brl.mean())
    # A deliberately simple conditional amount model: limited positive samples.
    classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    classifier.fit(train[FEATURES], train.positive_gmv)
    outputs['two_part_logistic'] = classifier.predict_proba(test[FEATURES])[:,1]*conditional
    direct = RandomForestRegressor(n_estimators=80,max_depth=4,min_samples_leaf=100,
                                   random_state=SEED,n_jobs=2)
    direct.fit(train[FEATURES],y)
    outputs['direct_random_forest'] = direct.predict(test[FEATURES])
    for name,p in outputs.items():
        if not np.isfinite(p).all() or (p<0).any():
            raise ValueError(f'Invalid monetary prediction: {name}')
    return outputs


def evaluate(y,p):
    y,p = np.asarray(y,float),np.asarray(p,float)
    err = p-y
    return {'customers':len(y), 'positive_gmv_customers':int((y>0).sum()),
            'actual_total_brl':float(y.sum()), 'predicted_total_brl':float(p.sum()),
            'actual_mean_brl':float(y.mean()), 'predicted_mean_brl':float(p.mean()),
            'mae_brl':float(np.abs(err).mean()), 'rmse_brl':float(np.sqrt(np.mean(err**2))),
            'aggregate_bias_pct':float(100*err.sum()/y.sum()) if y.sum()>0 else np.nan}


def walk_forward(x):
    preds, audits, metrics = [], [], []
    for month in MONTHS:
        start, end = month.start_time,(month+1).start_time
        train = x.loc[x.label_end.lt(start)]
        test = x.loc[x.score_date.ge(start)&x.score_date.lt(end)]
        split = 'holdout' if month>=HOLDOUT else 'development'
        usable = len(train)>=100 and train.positive_gmv.sum()>=10 and train.positive_gmv.nunique()==2 and len(test)>0
        audits.append({'month':str(month),'split':split,'train_n':len(train),'train_positive':int(train.positive_gmv.sum()),
                       'test_n':len(test),'test_positive':int(test.positive_gmv.sum()),'usable':usable,
                       'last_train_label_end':train.label_end.max(),'first_test_score':test.score_date.min()})
        if not usable:
            continue
        assert train.label_end.max()<test.score_date.min()
        assert not set(train.customer_unique_id)&set(test.customer_unique_id)
        for model,p in predict(train,test).items():
            metrics.append({'month':str(month),'split':split,'model':model,**evaluate(test.future_gmv_brl,p)})
            part = test[['customer_unique_id','score_date','future_gmv_brl']].copy()
            part['month'],part['split'],part['model'],part['predicted_gmv_brl']=str(month),split,model,p
            preds.append(part)
    if not preds:
        raise ValueError('No usable folds')
    pred = pd.concat(preds,ignore_index=True)
    assert not pred.duplicated(['customer_unique_id','model']).any()
    assert pred.groupby('customer_unique_id').model.nunique().eq(len(MODELS)).all()
    summary = pd.DataFrame([{'split':split,'model':model,**evaluate(g.future_gmv_brl,g.predicted_gmv_brl)}
                           for (split,model),g in pred.groupby(['split','model'])])
    dev = summary.loc[summary.split.eq('development')].copy()
    hold = summary.loc[summary.split.eq('holdout')]
    if dev.empty or hold.empty:
        raise ValueError('Both development and holdout are required')
    dev['complexity'] = dev.model.map({m:i for i,m in enumerate(MODELS)})
    selected = dev.sort_values(['rmse_brl','complexity']).iloc[0].model
    return pd.DataFrame(metrics),pred,pd.DataFrame(audits),summary,selected


def uncertainty(pred,selected,draws=1000):
    h=pred.loc[pred.split.eq('holdout') & pred.model.isin([selected,BASE])]
    w=h.pivot(index=['month','customer_unique_id','future_gmv_brl'],columns='model',values='predicted_gmv_brl').reset_index()
    y=w.future_gmv_brl.to_numpy(float); a=w[selected].to_numpy(float); b=w[BASE].to_numpy(float)
    groups=[g.index.to_numpy() for _,g in w.groupby('month')]
    rng=np.random.default_rng(SEED)
    def gains(idx):
        ya,aa,bb=y[idx],a[idx],b[idx]
        return [np.sqrt(np.mean((ya-bb)**2))-np.sqrt(np.mean((ya-aa)**2)),
                np.mean(np.abs(ya-bb))-np.mean(np.abs(ya-aa))]
    point=gains(np.arange(len(y)))
    boot=np.array([gains(np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])) for _ in range(draws)])
    return pd.DataFrame([{'model':selected,'metric':metric,'gain_brl':point[i],
                          'ci_lower_brl':np.quantile(boot[:,i],.025),'ci_upper_brl':np.quantile(boot[:,i],.975),
                          'draws':draws} for i,metric in enumerate(['rmse_gain','mae_gain'])])


def run(orders,reports=REPORTS):
    reports=Path(reports);reports.mkdir(parents=True,exist_ok=True)
    x,audit=prepare(orders)
    diag=readiness(orders)
    folds,pred,fold_audit,summary,selected=walk_forward(x)
    intervals=uncertainty(pred,selected)
    outputs={'customer_value_folds.csv':folds,'customer_value_fold_audit.csv':fold_audit,
             'customer_value_comparison.csv':summary,'customer_value_uncertainty.csv':intervals,
             'customer_value_oof.csv.gz':pred,'customer_clv_readiness.csv':diag}
    for name,data in outputs.items():
        data.to_csv(reports/name,index=False)
    audit.update({'selected_on_development_rmse':selected,'landmark_days':LANDMARK,'target_horizon_days':HORIZON,
                  'target':'recorded merchandise GMV of orders placed on days 8-67 and delivered by end of day 67',
                  'status':'RESEARCH ONLY','note':'No lifetime extrapolation, no causal effects or observed contribution margin. Missing delivery evidence is not counted as realized GMV. Bootstrap conditional on fitted models and observed months.'})
    (reports/'customer_value_design.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    hold=summary.loc[summary.split.eq('holdout')].sort_values('rmse_brl')
    figdir=reports/'figures';figdir.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(9,5)); y=np.arange(len(hold)); ax.barh(y-.18,hold.actual_mean_brl,height=.34,label='Observed');ax.barh(y+.18,hold.predicted_mean_brl,height=.34,label='Predicted')
    ax.set_yticks(y,labels=hold.model);ax.set_xlabel('BRL per customer');ax.set_title('MarketPulse | Fixed-horizon customer GMV');ax.legend();fig.tight_layout();fig.savefig(figdir/'customer_value_holdout.png',dpi=180);plt.close(fig)
    print('CLV READINESS');print(diag.to_string(index=False))
    print('TARGET AUDIT');print(json.dumps(audit,indent=2))
    print('DEVELOPMENT SELECTED:',selected)
    print('HOLDOUT CUSTOMER VALUE');print(hold[['model','customers','positive_gmv_customers','actual_mean_brl','predicted_mean_brl','rmse_brl','aggregate_bias_pct']].round(5).to_string(index=False))
    print('PAIRED HOLDOUT BOOTSTRAP');print(intervals.round(6).to_string(index=False))
    print('PASS: Target GMV reconciliation and temporal validation')
    print('STATUS: RESEARCH ONLY');print('CUSTOMER VALUE ANALYSIS COMPLETED')
    return summary,intervals


if __name__=='__main__':
    run(load_orders())
