"""Generate an English research card from MarketPulse Day 8 aggregate reports.
Run from project root: python -m src.customer_intelligence_card
No database access, model fitting or individual customer exports.
"""
from pathlib import Path
import hashlib
import json
import math
import pandas as pd


def fmt(v):
    if pd.isna(v):
        return 'NA'
    if isinstance(v, float):
        return f'{v:.8g}'
    return str(v).replace('|', r'\|').replace('\n', ' ')


def table(frame, cols=None):
    if cols is not None:
        frame = frame.loc[:, cols]
    if frame.empty:
        raise ValueError('Empty report section')
    return '\n'.join(['| ' + ' | '.join(map(str, frame.columns)) + ' |',
                      '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |'] +
                     ['| ' + ' | '.join(fmt(v) for v in row) + ' |'
                      for row in frame.itertuples(index=False, name=None)])


def one(frame):
    if len(frame) != 1:
        raise ValueError(f'Expected one report row, got {len(frame)}')
    return frame.iloc[0]


def generate(reports=Path('reports'), docs=Path('docs')):
    reports, docs = Path(reports), Path(docs)
    sources = {}

    def read(name):
        p = reports / name
        raw = p.read_bytes()
        sources[name] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw) if name.endswith('.json') else pd.read_csv(p)

    kpis = read('customer_kpis.csv')
    k = kpis.set_index('metric').value
    n = int(k['unique_customers'])
    repeat = int(k['later_day_repeat_customers'])
    if n <= 0 or not 0 <= repeat <= n:
        raise ValueError('Invalid customer counts')
    behaviour = read('customer_behaviour_summary.csv')
    retention = read('customer_retention_statistics.csv')
    hypothesis = read('customer_cohort_hypothesis.csv')
    rfm = read('customer_rfm_summary.csv')
    abc = read('customer_abc_summary.csv')
    concentration = read('customer_gmv_concentration.csv')
    cluster = read('customer_cluster_comparison.csv')
    chosen_cluster = cluster.loc[cluster.selected.eq(True)]
    one(chosen_cluster)
    clusters = read('customer_cluster_summary.csv')
    survival = read('customer_survival_summary.csv')
    logrank = read('customer_survival_logrank.csv')
    pred = read('customer_prediction_summary.csv')
    pu = read('customer_prediction_uncertainty.csv')
    pdsg = read('customer_prediction_design.json')
    value = read('customer_value_comparison.csv')
    vu = read('customer_value_uncertainty.csv')
    vdsg = read('customer_value_design.json')
    readiness = read('customer_clv_readiness.csv')
    anchor = one(read('customer_retention_economic_anchor.csv'))
    scenarios = read('customer_retention_scenarios.csv')
    base = read('customer_retention_base_sensitivity.csv')
    plans = read('customer_retention_experiment_design.csv')
    edsg = read('customer_retention_economics_design.json')
    p_hold = pred.loc[pred.split.eq('holdout')]
    v_hold = value.loc[value.split.eq('holdout')]
    p_name = pdsg['selected_on_development_monthly_weighted_ap']
    v_name = vdsg['selected_on_development_rmse']
    pr = one(p_hold.loc[p_hold.model.eq(p_name)])
    vr = one(v_hold.loc[v_hold.model.eq(v_name)])
    if int(vr.customers) != int(anchor.customers) or int(vr.positive_gmv_customers) != int(anchor.positive_gmv_customers):
        raise ValueError('Value and economics counts disagree')
    if not math.isclose(float(anchor.baseline_positive_rate), int(anchor.positive_gmv_customers)/int(anchor.customers), abs_tol=1e-10):
        raise ValueError('Invalid economic anchor')
    if int(behaviour.customers.sum()) != n or int(rfm.customers.sum()) != n or int(abc.customers.sum()) != n:
        raise ValueError('Customer counts disagree across reports')
    if len(scenarios) != 270 or len(plans) != 8:
        raise ValueError('Unexpected economic scenario/design counts')
    gini = one(concentration.loc[concentration.metric.eq('gini_coefficient')]).value
    ap = one(pu.loc[pu.metric.eq('monthly_weighted_ap_gain')])
    brier = one(pu.loc[pu.metric.eq('brier_gain')])
    rmse = one(vu.loc[vu.metric.eq('rmse_gain')])
    mae = one(vu.loc[vu.metric.eq('mae_gain')])
    def evidence(row, lo, hi):
        if pd.isna(row[lo]) or pd.isna(row[hi]):
            return 'Interval unavailable.'
        if row[lo] > 0:
            return 'Positive gain within the conditional bootstrap interval.'
        if row[hi] < 0:
            return 'Negative gain within the conditional bootstrap interval.'
        return 'The conditional interval includes zero.'

    blocks = [
        '# MarketPulse | Customer Intelligence Card',
        '**Status: RESEARCH ONLY — descriptive analysis and experiment planning; no automated targeting.**',
        '## 1. Scope and data contract',
        'Historical Olist extract; retrospective observation ends 2018-08-31. Customer identity uses customer_unique_id. GMV is recorded merchandise value, not revenue, margin or profit. First observed purchase is not necessarily the first lifetime purchase. Coverage and left truncation may bias all estimates.',
        '| Analysis | Event and observation window |\n| --- | --- |\n| Retrospective retention | Eligible delivered positive-GMV orders, repeat purchase on a later calendar day (or all repeat orders when explicitly labelled) |\n| Clustering | First 90 calendar days (days 0–89), subsequent 60 days (90–149) |\n| Repeat prediction | Orders placed on days 0–7 for features; new placed order on days 8–67 for target, regardless of final status |\n| Customer value | Same scoring window; merchandise GMV of orders placed on days 8–67 and delivered by end of day 67 |',
        '## 2. Customer metrics and retention',
        f'{n:,} customers; {repeat:,} later-day repeat customers ({100*repeat/n:.4f}% observed over unequal exposure). This is not a lifetime churn rate.',
        table(kpis), table(behaviour),
        'Fixed-horizon results; the common 180-day sample permits within-sample comparisons. Monthly retention is activity in each month, not cumulative return probability.',
        table(retention), 'Exploratory Jan–May 2017 vs 2018 comparison with a complete 90-day window:', table(hypothesis),
        'Confidence intervals assume the sampled customers are independent; they do not capture systematic missingness or market changes. Year comparisons are not causal.',
        '## 3. RFM and concentration',
        f'Observed GMV Gini: {gini:.4f}. RFM thresholds are analyst-defined, not optimized treatment rules; unequal observation ages affect cumulative GMV and frequency.',
        table(rfm, ['rfm_segment','customers','customer_share_pct','gmv_share_pct','mean_gmv_brl']),
        table(abc), table(concentration),
        '## 4. Exploratory clustering', table(chosen_cluster, ['scaler','k','silhouette','mean_ari','min_ari','min_cluster_share_pct']),
        table(clusters, ['cluster','customers','mean_gmv_brl','future_eligible','future_purchase_pct']),
        'The evaluation split was used for configuration selection. Stability and separation do not establish future purchase lift or incremental campaign value; small clusters have substantial uncertainty.',
        '## 5. Time to first later-day repeat purchase', table(survival), table(logrank),
        'Kaplan–Meier estimates assume noninformative censoring. Administrative censoring and differing cohort composition may affect interpretation. Failure to reject the log-rank null does not establish equality.',
        '## 6. Repeat order prediction',
        f'Development-selected model: {p_name}. Temporal holdout customers: {int(pr.customers):,}; events: {int(pr.events):,}. Mature labels and disjoint customer splits are required. No final delivery outcomes are predictors.',
        table(p_hold, ['model','customers','events','monthly_weighted_ap','roc_auc','brier_score','top10_lift']), table(pu),
        'AP gain: ' + evidence(ap,'ci_lower','ci_upper') + ' Brier gain: ' + evidence(brier,'ci_lower','ci_upper'),
        'Gains are relative to the historical baseline. The paired bootstrap is conditional on fitted models and observed months; it does not measure future drift or full training uncertainty. Ranking purchase propensity is not uplift modeling.',
        '## 7. Fixed-horizon customer value and CLV readiness',
        f'Development-selected model: {v_name}. This is a fixed 60-day realized-GMV endpoint, not lifetime financial value.',
        table(v_hold, ['model','customers','positive_gmv_customers','actual_mean_brl','predicted_mean_brl','mae_brl','rmse_brl','aggregate_bias_pct']), table(vu),
        'RMSE gain: ' + evidence(rmse,'ci_lower_brl','ci_upper_brl') + ' MAE gain: ' + evidence(mae,'ci_lower_brl','ci_upper_brl'),
        'BG/NBD and Gamma-Gamma readiness screen (no fitted models):', table(readiness),
        'Sparse repeat transactions, incomplete coverage and uncertain monetary/frequency assumptions limit lifetime extrapolation. A correlation diagnostic alone cannot establish independence. No observed contribution margins, discount rates or lifetime cash flows are available for validated financial CLV.',
        '## 8. Retention economics and experiment design',
        f'Historical holdout anchor: {int(anchor.customers):,} customers, {int(anchor.positive_gmv_customers):,} positive-GMV customers; rate {100*anchor.baseline_positive_rate:.4f}%; conditional mean GMV {anchor.conditional_gmv_brl:.4f} BRL.',
        f'{len(scenarios)} illustrative scenarios; {int(scenarios.net_contribution_brl.gt(0).sum())} with positive modeled contribution. This count is NOT a probability of success. No campaign is the zero incremental contribution benchmark.',
        'Incremental contribution = N × uplift × incremental GMV per success × margin − N × contact cost − N × (baseline probability + uplift) × coupon − fixed cost, for an active campaign.',
        'Base sensitivity (illustrative assumptions):', table(base, ['uplift_pp','margin_rate','contact_cost_brl','coupon_brl','net_contribution_brl','break_even_uplift_pp']),
        'Equal-arm, two-sided proportion test; approximate sample sizes:', table(plans),
        *['- ' + note for note in edsg['notes']],
        '## 9. Decision and deployment gates',
        '- Use descriptive metrics and exploratory segments for monitoring and hypothesis generation, not automatic spend allocation.\n- Keep individual purchase and GMV predictions in research status; require prospective temporal validation, calibration, meaningful business thresholds and reproducible fresh runs before deployment.\n- Design a randomized customer-level pilot with preregistered endpoint, intention-to-treat analysis, net contribution and customer experience guardrails. Validate power for the economic endpoint separately.\n- Do not infer campaign uplift from propensity, cluster labels or historical spend. Collect actual cost, margin and exposure data before financial decisions.\n- Investigate dataset coverage and the completeness of the final observation month; validate operational as-of data availability before production use.',
        '## 10. Verification and reproducibility',
        'This card is generated from existing aggregate reports, not from a new database run. Run `python -m pytest tests/ -v` from the repository root and retain its output; this script does not certify test results, freshness of inputs, or full pipeline integration. SHA-256 fingerprints below identify the report versions used.',
        table(pd.DataFrame([{'report':name,'sha256':sha} for name,sha in sorted(sources.items())])),
    ]
    docs.mkdir(parents=True, exist_ok=True)
    out = docs / 'customer_intelligence_card.md'
    out.write_text('\n\n'.join(blocks) + '\n', encoding='utf-8')
    print('Reports read:', len(sources))
    print('Customers:', n, '| Later-day repeat customers:', repeat)
    print('Selected purchase model:', p_name, '| Value model:', v_name)
    print('Status: RESEARCH ONLY')
    print('Card:', out)
    print('CUSTOMER INTELLIGENCE CARD GENERATED SUCCESSFULLY')
    return out


if __name__ == '__main__':
    generate()
