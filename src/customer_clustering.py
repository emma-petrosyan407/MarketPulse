"""MarketPulse | Fixed-window customer clustering and stability.
Run from project root: python -m src.customer_clustering
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, silhouette_score,
                             calinski_harabasz_score, davies_bouldin_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler
from threadpoolctl import threadpool_limits

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPORTS = Path('reports')
FIGURES = REPORTS / 'figures'
SNAPSHOT = pd.Timestamp('2018-08-31')
WINDOW = 90  # days 0..89, inclusive
FUTURE = 60  # days 90..149, inclusive
SEED = 42
K_VALUES = range(2, 7)
N_REFITS = 5
MAX_METRIC_SAMPLE = 2500
MIN_CLUSTER_SHARE = 0.01
FEATURES = ['log_gmv', 'log_purchase_days', 'active_span_fraction']


def build_features(history):
    df = history[['order_id', 'customer_unique_id', 'purchase_at', 'gmv_brl']].copy()
    if df.isna().any().any() or not df['order_id'].is_unique:
        raise ValueError('Missing values or duplicate orders in history')
    df['date'] = pd.to_datetime(df['purchase_at']).dt.normalize()
    df['gmv_brl'] = pd.to_numeric(df['gmv_brl'], errors='raise')
    if not np.isfinite(df['gmv_brl']).all() or (df['gmv_brl'] <= 0).any():
        raise ValueError('Invalid GMV')
    if (df['date'] > SNAPSHOT).any():
        raise ValueError('History exceeds snapshot')
    first = df.groupby('customer_unique_id')['date'].min().rename('first_purchase')
    df = df.join(first, on='customer_unique_id')
    df['day'] = (df['date'] - df['first_purchase']).dt.days
    df['age'] = (SNAPSHOT - df['first_purchase']).dt.days
    eligible = df.loc[df['age'].ge(WINDOW - 1)]
    base = eligible.loc[eligible['day'].lt(WINDOW)]
    out = base.groupby('customer_unique_id').agg(
        first_purchase=('first_purchase', 'first'),
        order_count=('order_id', 'size'), purchase_days=('date', 'nunique'),
        gmv_brl=('gmv_brl', 'sum'), active_span_days=('day', 'max'))
    out['recency_days'] = WINDOW - 1 - out['active_span_days']
    out['log_gmv'] = np.log1p(out['gmv_brl'])
    out['log_purchase_days'] = np.log1p(out['purchase_days'])
    out['active_span_fraction'] = out['active_span_days'] / (WINDOW - 1)
    age = (SNAPSHOT - out['first_purchase']).dt.days
    out['future_observed'] = age.ge(WINDOW + FUTURE - 1)
    future = eligible.loc[eligible['day'].between(WINDOW, WINDOW + FUTURE - 1)]
    future_gmv = future.groupby('customer_unique_id')['gmv_brl'].sum()
    out['future_gmv_brl'] = future_gmv.reindex(out.index).fillna(0).where(out['future_observed'])
    out['future_purchase'] = out['future_gmv_brl'].gt(0).astype(float).where(out['future_observed'])
    if len(out) < 100:
        raise ValueError('Insufficient eligible customers for clustering')
    np.testing.assert_allclose(out['gmv_brl'].sum(), base['gmv_brl'].sum(), atol=.01, rtol=0)
    assert out['order_count'].sum() == len(base)
    assert out.index.is_unique and (out['purchase_days'] <= out['order_count']).all()
    assert out['recency_days'].between(0, WINDOW - 1).all()
    assert out['future_gmv_brl'].notna().eq(out['future_observed']).all()
    return out.reset_index()


def fit_model(x, scaler_name, k, seed):
    scaler = StandardScaler() if scaler_name == 'standard' else RobustScaler()
    z = scaler.fit_transform(x)
    model = KMeans(n_clusters=k, n_init=10, random_state=seed)
    model.fit(z)
    return scaler, model


def evaluate_model(x_train, x_holdout, scaler_name, k):
    scaler, model = fit_model(x_train, scaler_name, k, SEED)
    z = scaler.transform(x_holdout)
    labels = model.predict(z)
    counts = np.bincount(labels, minlength=k)
    share = counts.min() / len(labels)
    valid = len(np.unique(labels)) == k
    rng = np.random.default_rng(SEED)
    # Same evaluation customers for all candidates; no refit uses them.
    sample = rng.choice(len(labels), min(len(labels), MAX_METRIC_SAMPLE), replace=False)
    sz, sl = z[sample], labels[sample]
    valid_metrics = valid and 1 < len(np.unique(sl)) < len(sl)
    sil = silhouette_score(sz, sl) if valid_metrics else np.nan
    ch = calinski_harabasz_score(sz, sl) if valid_metrics else np.nan
    db = davies_bouldin_score(sz, sl) if valid_metrics else np.nan
    scores = []
    details = []
    for i in range(N_REFITS):
        subset = rng.choice(len(x_train), max(k, int(.8 * len(x_train))), replace=False)
        s, m = fit_model(x_train[subset], scaler_name, k, SEED + i + 1)
        other = m.predict(s.transform(x_holdout))
        ari = adjusted_rand_score(labels, other)
        scores.append(ari)
        details.append(dict(scaler=scaler_name, k=k, refit=i+1, ari=ari))
    result = dict(scaler=scaler_name, k=k, silhouette=sil, calinski_harabasz=ch,
                  davies_bouldin=db, min_cluster_share_pct=100*share,
                  mean_ari=np.mean(scores), min_ari=np.min(scores),
                  eligible=bool(valid_metrics and share >= MIN_CLUSTER_SHARE))
    return result, details, (scaler, model)


def compare_models(x_train, x_holdout):
    rows, details, models = [], [], {}
    with threadpool_limits(limits=2):
        for scaler_name in ['standard', 'robust']:
            for k in K_VALUES:
                row, refits, model = evaluate_model(x_train, x_holdout, scaler_name, k)
                rows.append(row)
                details.extend(refits)
                models[(scaler_name, k)] = model
    comparison = pd.DataFrame(rows)
    eligible = comparison.loc[comparison['eligible']].copy()
    # Transparent selection rule: prioritize stability-adjusted separation.
    comparison['selection_score'] = comparison['silhouette'] * comparison['mean_ari'].clip(lower=0)
    comparison['selected'] = False
    if eligible.empty:
        raise ValueError('No candidate satisfies cluster coverage threshold; inspect data')
    best = comparison.loc[comparison['eligible']].sort_values(
        ['selection_score', 'mean_ari', 'k', 'scaler'], ascending=[False, False, True, True]).iloc[0]
    key = (best['scaler'], int(best['k']))
    comparison.loc[comparison['scaler'].eq(key[0]) & comparison['k'].eq(key[1]), 'selected'] = True
    return comparison, pd.DataFrame(details), models[key]


def rfm_rules(df, q75):
    recent = df['recency_days'].le(30)
    repeat = df['purchase_days'].gt(1)
    high = df['gmv_brl'].ge(q75)
    return np.select([recent & repeat & high, recent & repeat, repeat, high],
                     ['recent_high_repeat', 'recent_other_repeat', 'older_repeat',
                      'high_value_single_day'], default='other_single_day')


def summarize(df, key):
    out = df.groupby(key, as_index=False).agg(
        customers=('customer_unique_id', 'size'),
        mean_gmv_brl=('gmv_brl', 'mean'), median_gmv_brl=('gmv_brl', 'median'),
        total_gmv_brl=('gmv_brl', 'sum'), mean_purchase_days=('purchase_days', 'mean'),
        mean_recency_days=('recency_days', 'mean'),
        later_day_repeat_pct=('purchase_days', lambda s: 100*s.gt(1).mean()),
        future_eligible=('future_observed', 'sum'),
        future_purchase_pct=('future_purchase', lambda s: 100*s.mean()),
        mean_future_gmv_brl=('future_gmv_brl', 'mean'))
    out['customer_share_pct'] = 100*out['customers']/len(df)
    assert out['customers'].sum() == len(df)
    np.testing.assert_allclose(out['total_gmv_brl'].sum(), df['gmv_brl'].sum(), atol=.01, rtol=0)
    return out


def figures(comparison, summary):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    for scaler, g in comparison.groupby('scaler'):
        ax.plot(g['k'], g['silhouette'], marker='o', label=scaler)
    ax.set(xlabel='Number of clusters', ylabel='Sampled silhouette', title='MarketPulse | Cluster separation')
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(FIGURES/'customer_cluster_selection.png', dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(summary['cluster'].astype(str), summary['future_purchase_pct'])
    ax.set(xlabel='Cluster', ylabel='Observed purchase rate (%)',
           title='MarketPulse | Next 60 days (eligible held-out customers)')
    ax.grid(axis='y', alpha=.2); fig.tight_layout()
    fig.savefig(FIGURES/'customer_cluster_future_repeat.png', dpi=180); plt.close(fig)


def run(history):
    data = build_features(history)
    train, holdout = train_test_split(data, test_size=.25, random_state=SEED)
    x_train = train[FEATURES].to_numpy(dtype=float)
    x_holdout = holdout[FEATURES].to_numpy(dtype=float)
    comparison, stability, (scaler, model) = compare_models(x_train, x_holdout)
    # Assign stable human-readable cluster IDs by training-set mean GMV.
    train = train.copy(); holdout = holdout.copy()
    train['raw_label'] = model.predict(scaler.transform(x_train))
    order = train.groupby('raw_label')['gmv_brl'].mean().sort_values().index
    mapping = {label: i+1 for i, label in enumerate(order)}
    train['cluster'] = train['raw_label'].map(mapping)
    holdout['cluster'] = pd.Series(model.predict(scaler.transform(x_holdout)), index=holdout.index).map(mapping)
    q75 = train['gmv_brl'].quantile(.75)
    for frame, split in [(train, 'train'), (holdout, 'holdout')]:
        frame['rfm_window_segment'] = rfm_rules(frame, q75)
        frame['split'] = split
    assert set(train['customer_unique_id']).isdisjoint(holdout['customer_unique_id'])
    assert holdout['cluster'].notna().all()
    cluster_summary = summarize(holdout, 'cluster')
    rfm_summary = summarize(holdout, 'rfm_window_segment')
    feature_audit = pd.DataFrame(dict(feature=FEATURES, train_unique=train[FEATURES].nunique().values,
                                      train_iqr=(train[FEATURES].quantile(.75)-train[FEATURES].quantile(.25)).values))
    # No claim of better predictive utility: holdout was used in candidate selection.
    agreement = adjusted_rand_score(holdout['cluster'], holdout['rfm_window_segment'])
    REPORTS.mkdir(exist_ok=True)
    outputs = {'customer_cluster_comparison.csv': comparison, 'customer_cluster_stability.csv': stability,
               'customer_cluster_summary.csv': cluster_summary, 'customer_window_rfm_summary.csv': rfm_summary,
               'customer_cluster_feature_audit.csv': feature_audit,
               'customer_cluster_profiles.csv': pd.concat([train, holdout], ignore_index=True).drop(columns=['raw_label'])}
    for name, result in outputs.items():
        result.to_csv(REPORTS/name, index=False)
    figures(comparison, cluster_summary)
    print('Eligible customers:', len(data), '| Train:', len(train), '| Holdout:', len(holdout))
    print('Full future window (holdout):', int(holdout['future_observed'].sum()))
    print('\nFEATURE AUDIT'); print(feature_audit.to_string(index=False))
    print('\nMODEL COMPARISON'); print(comparison.round(4).to_string(index=False))
    print('\nSELECTED MODEL'); print(comparison.loc[comparison['selected'], ['scaler','k','silhouette','mean_ari','min_ari','min_cluster_share_pct']].round(4).to_string(index=False))
    print('\nHOLDOUT CLUSTERS'); print(cluster_summary[['cluster','customers','mean_gmv_brl','future_eligible','future_purchase_pct']].round(4).to_string(index=False))
    print('ARI vs fixed-window RFM:', round(agreement, 4))
    print('PASS: Window, GMV and customer reconciliation')
    print('PASS: Disjoint fit and evaluation customers')
    print('STATUS: EXPLORATORY SEGMENTATION ONLY')
    print('CUSTOMER CLUSTERING COMPLETED')
    return comparison, stability, cluster_summary


def main():
    from src.customer_analytics import load_purchase_history
    run(load_purchase_history())


if __name__ == '__main__':
    main()
