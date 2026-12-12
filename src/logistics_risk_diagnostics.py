"""MarketPulse | OOF calibration, paired uncertainty and grouped permutation diagnostics.
Run from project root: python -m src.logistics_risk_diagnostics.
Research only. No writes to DB, no model reselection or recalibration on holdout.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src import logistics_risk_prediction as risk

REPORTS = Path('reports')
BASE = 'historical_baseline'
BINS = np.array([0,.025,.05,.075,.10,.15,.20,.30,.50,1.000001])
GROUPS = {'promise_days':['promise_days'], 'buyer_state':['buyer_state'],
          'purchase_hour':['hour_sin','hour_cos'], 'purchase_weekday':['weekday_sin','weekday_cos'],
          'purchase_month':['month_sin','month_cos']}
SEED = 42


def load_oof(reports):
    design=json.loads((reports/'logistics_risk_design.json').read_text(encoding='utf-8'))
    selected=design['selected_model']
    o=pd.read_csv(reports/'logistics_risk_oof.csv.gz', dtype={'order_id':str,'buyer_state':str})
    s=pd.read_csv(reports/'logistics_risk_summary.csv')
    dev=s.loc[s.split.eq('development')].sort_values(['monthly_weighted_ap','brier','model'],ascending=[False,True,True])
    if dev.empty or selected!=dev.iloc[0].model or selected not in risk.MODELS:
        raise ValueError('Saved model selection does not reconcile with development summary')
    if o.duplicated(['order_id','model']).any() or not o.groupby('order_id').size().eq(len(risk.MODELS)).all():
        raise ValueError('OOF grain or model coverage mismatch')
    if set(o.model)!=set(risk.MODELS) or not o.groupby('order_id').target.nunique().eq(1).all():
        raise ValueError('OOF models or labels inconsistent')
    if not o.target.isin([0,1]).all() or not o.probability.between(0,1).all():
        raise ValueError('Invalid outcomes or probabilities')
    if not np.allclose(o.groupby(['month','model']).top10_weight.sum(),o.groupby(['month','model']).size()*.1):
        raise ValueError('OOF top-decile budget mismatch')
    if set(o.loc[o.split.eq('holdout'),'month'])!=set(str(m) for m in risk.MONTHS if m>=risk.HOLDOUT):
        raise ValueError('Holdout months mismatch')
    return o,selected


def reliability(g):
    rows=[]
    for i,(lo,hi) in enumerate(zip(BINS[:-1],BINS[1:])):
        x=g.loc[g.probability.ge(lo)&g.probability.lt(hi)]
        if not len(x): continue
        p=x.target.mean(); n=len(x); z=1.95996398454
        center=(p+z*z/(2*n))/(1+z*z/n)
        half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
        rows.append(dict(bin=i,lower=lo,upper=min(hi,1.),orders=n,events=int(x.target.sum()),
                         mean_probability=x.probability.mean(),observed_rate=p,ci_low=max(0,center-half),ci_high=min(1,center+half)))
    r=pd.DataFrame(rows)
    if r.orders.sum()!=len(g): raise ValueError('Calibration bins do not reconcile')
    return r


def calibration(o):
    bins=[]; summaries=[]
    for (split,model),g in o.groupby(['split','model']):
        r=reliability(g); bins.append(r.assign(split=split,model=model))
        p=g.probability.to_numpy(); y=g.target.to_numpy()
        summaries.append(dict(split=split,model=model,orders=len(g),events=int(y.sum()),mean_probability=p.mean(),
                              observed_rate=y.mean(),calibration_bias_pp=100*(p.mean()-y.mean()),
                              ece=np.average(abs(r.mean_probability-r.observed_rate),weights=r.orders),
                              brier=brier_score_loss(y,p)))
    return pd.concat(bins,ignore_index=True),pd.DataFrame(summaries)


def paired_frame(o,selected):
    h=o.loc[o.split.eq('holdout')]
    a=h.loc[h.model.eq(selected),['order_id','month','target','probability','top10_weight']].copy()
    b=h.loc[h.model.eq(BASE),['order_id','month','target','probability','top10_weight']].copy()
    d=a.merge(b,on=['order_id','month','target'],suffixes=('_model','_base'),validate='one_to_one')
    if len(d)!=len(a) or len(a)!=len(b) or d.empty: raise ValueError('Unpaired holdout')
    return d


def gains(d):
    y=d.target.to_numpy(); p=d.probability_model.to_numpy(); b=d.probability_base.to_numpy()
    ap=0.
    for _,g in d.groupby('month'):
        ap+=len(g)*(average_precision_score(g.target,g.probability_model)-average_precision_score(g.target,g.probability_base))
    return np.array([ap/len(d),roc_auc_score(y,p)-roc_auc_score(y,b),
                     np.mean((y-b)**2-(y-p)**2),
                     np.dot(y,d.top10_weight_model)/d.top10_weight_model.sum()-np.dot(y,d.top10_weight_base)/d.top10_weight_base.sum()])


def paired_bootstrap(d,draws=1000):
    rng=np.random.default_rng(SEED); d=d.reset_index(drop=True)
    parts=[g.index.to_numpy() for _,g in d.groupby('month')]
    observed=gains(d); results=[]
    for _ in range(draws):
        i=np.concatenate([rng.choice(g,len(g),replace=True) for g in parts]); x=d.iloc[i]
        if x.target.nunique()!=2 or x.groupby('month').target.nunique().min()!=2: continue
        if x.top10_weight_model.sum()==0 or x.top10_weight_base.sum()==0: continue
        results.append(gains(x))
    if len(results)<.95*draws: raise ValueError('Too few valid bootstrap draws')
    low,high=np.quantile(results,[.025,.975],axis=0)
    return pd.DataFrame(dict(metric=['monthly_weighted_ap_gain','pooled_auc_gain','brier_gain','fixed_top10_event_rate_gain'],gain=observed,ci_low=low,ci_high=high,draws=len(results)))


def predictor(train,selected):
    if selected==BASE:
        return lambda x: np.full(len(x),train.target.mean())
    if selected=='segment_baseline':
        return lambda x: risk.segment_prediction(train,x)
    pre=risk.ColumnTransformer([('num',risk.StandardScaler(),risk.NUM),('cat',risk.OneHotEncoder(handle_unknown='ignore',sparse_output=False),risk.CAT)])
    if selected=='logistic': est=risk.LogisticRegression(max_iter=1000)
    elif selected=='gradient_boosting':
        est=risk.HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=2,early_stopping=False,random_state=risk.SEED)
    else: raise ValueError('Unknown model')
    model=risk.make_pipeline(pre,est); model.fit(train[risk.FEATURES],train.target)
    return lambda x: model.predict_proba(x[risk.FEATURES])[:,1]


def permutation(raw,o,selected,repeats=10):
    d,_=risk.build_dataset(raw); rng=np.random.default_rng(SEED); rows=[]; verification=[]
    for month in risk.MONTHS:
        if month<risk.HOLDOUT: continue
        train,test=risk.split_month(d,month)
        saved=o.loc[o.model.eq(selected)&o.month.eq(str(month))].set_index('order_id')
        if set(test.order_id)!=set(saved.index): raise ValueError('Holdout source changed; rerun prediction')
        a=saved.loc[test.order_id]
        if not np.array_equal(a.target.to_numpy(),test.target.to_numpy()): raise ValueError('Holdout labels changed')
        predict=predictor(train,selected); p=predict(test)
        delta=float(np.max(abs(p-a.probability.to_numpy())))
        if delta>1e-7: raise ValueError(f'Refit differs from saved OOF: {month}, {delta}')
        verification.append(dict(month=str(month),orders=len(test),max_refit_probability_difference=delta))
        y=test.target; ap=average_precision_score(y,p); brier=brier_score_loss(y,p)
        for name,cols in GROUPS.items():
            for rep in range(repeats):
                x=test.copy(); ix=rng.permutation(len(x)); x[cols]=test[cols].to_numpy()[ix]
                if name=='promise_days':
                    x['promise_band']=pd.cut(x.promise_days,[-1,7,14,21,30,45,60],labels=False).astype(int)
                q=predict(x)
                rows.append(dict(month=str(month),group=name,repeat=rep,orders=len(x),
                                 ap_drop=ap-average_precision_score(y,q),brier_increase=brier_score_loss(y,q)-brier))
        print(f'{month}: refit reconciled; permutation completed',flush=True)
    r=pd.DataFrame(rows); out=[]
    for name,g in r.groupby('group'):
        a=g.groupby('repeat').apply(lambda x: pd.Series({'ap_drop':np.average(x.ap_drop,weights=x.orders),'brier_increase':np.average(x.brier_increase,weights=x.orders)}),include_groups=False)
        out.append(dict(group=name,mean_ap_drop=a.ap_drop.mean(),sd_ap_drop=a.ap_drop.std(ddof=1),mean_brier_increase=a.brier_increase.mean(),repeats=repeats))
    return r,pd.DataFrame(out).sort_values('mean_ap_drop',ascending=False),pd.DataFrame(verification)


def run(reports=REPORTS,raw=None,draws=1000,repeats=10):
    reports=Path(reports); o,selected=load_oof(reports)
    print('DEVELOPMENT SELECTED:',selected,flush=True)
    bins,cal=calibration(o); paired=paired_frame(o,selected)
    boot=paired_bootstrap(paired,draws)
    print('Paired uncertainty completed',flush=True)
    detail,importance,verify=permutation(risk.load_orders() if raw is None else raw,o,selected,repeats)
    for name,frame in [('calibration_bins',bins),('calibration_summary',cal),('paired_uncertainty',boot),('permutation_detail',detail),('permutation_summary',importance),('refit_audit',verify)]:
        frame.to_csv(reports/f'logistics_risk_{name}.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,5)); h=bins.loc[bins.split.eq('holdout')]
    for name,g in h.groupby('model'):
        ax.plot(g.mean_probability,g.observed_rate,'o-',label=name)
    upper=max(.1,float(h[['mean_probability','observed_rate']].max().max())*1.05)
    ax.plot([0,upper],[0,upper],'--',color='gray'); ax.set(xlabel='Mean predicted probability',ylabel='Observed event rate',xlim=(0,upper),ylim=(0,upper)); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(reports/'logistics_risk_calibration.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4)); g=importance.sort_values('mean_ap_drop'); ax.barh(g.group,g.mean_ap_drop); ax.axvline(0,color='gray'); ax.set_xlabel('Mean monthly AP drop after permutation'); fig.tight_layout(); fig.savefig(reports/'logistics_risk_permutation.png',dpi=150); plt.close(fig)
    meta={'status':'RESEARCH ONLY','selected_model':selected,'baseline':BASE,'bootstrap':'paired orders resampled within month; conditional on fitted models; fixed fractional top-decile weights, no policy reranking; no clustering correction or temporal extrapolation','calibration':'fixed probability bins; descriptive Wilson intervals; no recalibration fitted on holdout','permutation':'held-out monthly models refit and reconciled to saved probabilities; shuffle groups jointly within month; correlated features and unrealistic combinations limit interpretation; repeat SD is not a confidence interval; purchase month is constant within each fold','limitations':['Prediction target includes missing/invalid delivery records.','Promise timestamp availability is not verified.','No causal interpretation or production approval.']}
    (reports/'logistics_risk_diagnostics.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('HOLDOUT CALIBRATION\n',cal.loc[cal.split.eq('holdout')].round(6).to_string(index=False))
    print('PAIRED HOLDOUT BOOTSTRAP\n',boot.round(6).to_string(index=False))
    print('GROUPED PERMUTATION\n',importance.round(6).to_string(index=False))
    print('PASS: OOF selection, pairing, calibration coverage and refit reconciliation')
    print('STATUS: RESEARCH ONLY\nLOGISTICS RISK DIAGNOSTICS COMPLETED')
    return bins,cal,boot,importance,verify

if __name__=='__main__': run()
