"""Generate the English Logistics Intelligence Card from saved reports.
Run from repository root: python -m src.logistics_intelligence_card.
No DB access, training, or fabricated values. Only aggregated data in the card.
"""
from pathlib import Path
import hashlib
import json
import math
import pandas as pd

REPORTS = Path('reports')
OUTPUT = Path('docs/logistics_intelligence_card.md')
CSV_NAMES = '''logistics_kpis logistics_monthly logistics_customer_states
logistics_state_flows logistics_route_types logistics_seller_summary logistics_coverage_audit
logistics_status_coverage logistics_delivery_month_coverage logistics_reviews_by_late
logistics_reviews_by_delay_band logistics_econometric_coefficients logistics_econometric_focus
logistics_econometric_coverage logistics_risk_folds logistics_risk_summary logistics_risk_fold_audit
logistics_risk_calibration_bins logistics_risk_calibration_summary logistics_risk_paired_uncertainty
logistics_risk_permutation_detail logistics_risk_permutation_summary logistics_risk_refit_audit
logistics_decision_monthly logistics_decision_summary logistics_decision_risk_anchors
logistics_decision_break_even'''.split()
JSON_NAMES = '''logistics_design logistics_econometric_design logistics_risk_design
logistics_risk_diagnostics logistics_decision_design'''.split()


def fmt(v):
    if pd.isna(v):
        return 'NA'
    if isinstance(v, float):
        return format(v, '.8g')
    return str(v).replace('|', r'\|').replace('\n', ' ')


def table(d, cols=None):
    if cols is not None:
        d = d.loc[:, cols]
    if d.empty:
        raise ValueError('Cannot render empty report section')
    return '\n'.join(['| ' + ' | '.join(map(fmt, d.columns)) + ' |',
                      '| ' + ' | '.join(['---'] * len(d.columns)) + ' |'] +
                     ['| ' + ' | '.join(map(fmt, row)) + ' |' for row in d.itertuples(index=False, name=None)])


def generate(reports=REPORTS, output=OUTPUT):
    reports, output = Path(reports), Path(output)
    paths = [reports / (n + '.csv') for n in CSV_NAMES] + [reports / (n + '.json') for n in JSON_NAMES] + [reports / 'logistics_risk_oof.csv.gz']
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError('Missing required artifacts:\n' + '\n'.join(missing))
    r = {n: pd.read_csv(reports / (n + '.csv')) for n in CSV_NAMES}
    m = {n: json.loads((reports / (n + '.json')).read_text(encoding='utf-8')) for n in JSON_NAMES}
    if any(d.empty for d in r.values()):
        raise ValueError('Empty required CSV report')
    k = r['logistics_kpis'].iloc[0]
    a = r['logistics_coverage_audit'].iloc[0]
    if len(r['logistics_kpis']) != 1 or k.orders != a.scope_orders or k.late_orders + k.on_time_orders != k.sla_orders or not math.isclose(k.late_rate, k.late_orders/k.sla_orders):
        raise ValueError('KPI denominator mismatch')
    if not math.isclose(k.due_not_confirmed_on_time_rate, (k.due_late_orders+k.due_without_valid_delivery)/k.promised_due_orders):
        raise ValueError('Due denominator mismatch')
    for n in ['logistics_monthly','logistics_customer_states']:
        if r[n].orders.sum() != k.orders or r[n].late_orders.sum() != k.late_orders:
            raise ValueError('Group mismatch: ' + n)
    selected = m['logistics_risk_design']['selected_model']
    s = r['logistics_risk_summary']
    dev = s.loc[s.split.eq('development')].sort_values(['monthly_weighted_ap','brier','model'], ascending=[False,True,True])
    if dev.empty or selected != dev.iloc[0].model or any(m[n]['selected_model'] != selected for n in ['logistics_risk_diagnostics','logistics_decision_design']):
        raise ValueError('Model selection mismatch')
    h = s.loc[s.split.eq('holdout')]
    chosen = h.loc[h.model.eq(selected)]
    if len(chosen) != 1:
        raise ValueError('Missing or duplicate selected holdout model')
    t = chosen.iloc[0]
    cal = r['logistics_risk_calibration_summary']
    hc = cal.loc[cal.split.eq('holdout')]
    check = hc.loc[hc.model.eq(selected)]
    if len(check) != 1 or check.iloc[0].orders != t.orders or not math.isclose(check.iloc[0].brier,t.brier,abs_tol=1e-10):
        raise ValueError('Calibration mismatch')
    focus = r['logistics_econometric_focus']
    if len(focus) != 6 or not focus.model.is_unique:
        raise ValueError('Expected six econometric focal estimates')
    rating = focus.loc[focus.model.eq('review_score_adjusted')].iloc[0]
    low = focus.loc[focus.model.eq('low_review_adjusted')].iloc[0]
    dm = m['logistics_decision_design']; ex = dm['example']
    ds = r['logistics_decision_summary']
    example = ds.loc[ds.split.eq('holdout') & ds.cost_per_contact_brl.eq(ex['cost_brl']) & ds.value_per_avoided_event_brl.eq(ex['value_brl']) & ds.effective_prevention_fraction.eq(ex['effective_prevention_fraction']) & ds.monthly_budget_brl.eq(ex['monthly_budget_brl'])]
    if len(example) != 6 or not example.policy.is_unique or not math.isclose(example.loc[example.policy.eq('no_action'),'predicted_net_brl'].sum(),0):
        raise ValueError('Invalid example policy set')
    lines = ['# MarketPulse | Logistics Intelligence Card', '',
             '**Status: RESEARCH AND SCENARIO PLANNING ONLY — not production approved.**', '',
             'Independent portfolio research using historical Brazilian Olist marketplace data. No intervention was executed; no realized savings are claimed.', '',
             '## 1. Executive findings', '',
             f'- {int(k.orders):,} orders in scope; {int(k.sla_orders):,} SLA-eligible orders, including {int(k.late_orders):,} late deliveries ({k.late_rate:.2%}).',
             f'- Among orders with a promise due by the cutoff, {k.due_not_confirmed_on_time_rate:.2%} lack confirmed timely delivery. This is a different endpoint, not a confirmed late rate.',
             f'- Median delivery: {k.median_delivery_days:.2f} days; P90: {k.p90_delivery_days:.2f} days; matched recorded freight / merchandise GMV: {k.freight_to_gmv_ratio:.2%}.',
             f'- Adjusted late-delivery association with mean rating: {rating.coefficient_display:.3f} points; low rating: {low.coefficient_display:.2f} percentage points. These are associations, not causal effects.',
             f'- Development-selected model: `{selected}`. Holdout: {int(t.orders):,} orders, {int(t.events):,} events, monthly weighted AP {t.monthly_weighted_ap:.5f}, pooled ROC-AUC {t.roc_auc:.5f}, Brier {t.brier:.5f}, Lift@10% {t.lift10:.3f}.', '',
             '## 2. Data contract and operational KPIs', '',
             table(r['logistics_kpis'].T.reset_index().rename(columns={'index':'metric',0:'value'})), '',
             '### Coverage audit', '', table(r['logistics_coverage_audit'].T.reset_index().rename(columns={'index':'metric',0:'value'})), '',
             table(r['logistics_status_coverage']), '',
             'Monthly actual delivery coverage (not purchase cohorts):', '', table(r['logistics_delivery_month_coverage']), '',
             '### Route and seller analysis', '',
             'Only single-seller orders with all seller identifiers present are attributed to a seller or state pair. A state pair is not a shipment path.', '',
             table(r['logistics_route_types'], ['route_type','orders','sla_orders','late_orders','late_rate','late_ci_low','late_ci_high','mean_delivery_days']), '',
             f"Seller groups: {len(r['logistics_seller_summary']):,}; state pairs: {len(r['logistics_state_flows']):,}. Volume filters are descriptive, not statistical guarantees.", '',
             '## 3. Customer satisfaction and econometrics', '',
             'Low review means an order-level mean valid rating of 2 or below. Missing reviews are not treated as negative ratings. OLS/LPM models use seller-clustered uncertainty; clustering does not remove seller confounding.', '',
             table(r['logistics_reviews_by_late']), '', table(r['logistics_reviews_by_delay_band']), '',
             table(focus,['model','orders','seller_clusters','coefficient_display','ci_lower_display','ci_upper_display','display_unit','p_value']), '',
             '## 4. Forecast target, validation and model comparison', '',
             'The forecast target is lack of valid confirmed delivery by the end of the promised calendar day. It includes missing or invalid observations. No final order status, actual delivery, review, or seller/item attributes are used as purchase-time predictors.', '',
             'Expanding-window monthly refits use matured labels only. Model choice is based on development monthly weighted AP; May–June 2018 are holdout with refits but no reselection.', '',
             table(s,['split','model','orders','events','event_rate','monthly_weighted_ap','roc_auc','brier','log_loss','lift10']), '',
             'Pooled ROC-AUC can reflect between-month ranking; monthly AP is the selection criterion. Top-decile metrics use fractional tie handling.', '',
             table(r['logistics_risk_fold_audit']), '',
             '## 5. Calibration, uncertainty and explainability', '',
             table(hc), '', table(r['logistics_risk_paired_uncertainty']), '', table(r['logistics_risk_permutation_summary']), '',
             'Bootstrap intervals are conditional on fitted models and observed months; fixed top-decile membership is not reranked in resamples. No holdout recalibration. Permutation importance is predictive, not causal; month is constant within each fold.', '',
             '## 6. Logistics economics and resource allocation', '',
             f"Illustrative inputs: {ex['cost_brl']} BRL per contact, {ex['value_brl']} BRL per avoided event, {ex['effective_prevention_fraction']:.1%} effective prevention, {ex['monthly_budget_brl']} BRL monthly budget. All are hypothetical.", '',
             'Expected value = probability × assumed effective prevention × assumed value − contact cost. No-action is a feasible comparator. With uniform costs and benefits, sorting positive expected values solves the cardinality-constrained allocation. Conservative EV uses the lower corner of the stated hypothetical uncertainty rectangle.', '',
             table(example,['policy','contacts','spend_brl','observed_events_in_group','predicted_net_brl','retrospective_scenario_net_brl','worst_case_predicted_net_brl']), '',
             'The observed-risk scenario is not realized profit. Monthly batch ranking uses the full month and is not an online policy. Random policy rows are expected fractional assignments.', '',
             '## 7. Business recommendations and next steps', '',
             '- Monitor both confirmed-delivered SLA and due-order confirmation coverage. Investigate missing records separately from confirmed late deliveries.',
             '- Investigate regional and seller groups with sufficient volume; do not equate observed association with carrier or seller responsibility.',
             '- Before piloting risk-based triage, verify historical feature availability, prospective calibration, queue capacity and the endpoint definition.',
             '- Randomize eligible orders (or clusters if interference is likely) to intervention/control; measure actual incremental cost, preventable events, satisfaction and net benefit. Pre-specify success criteria, power and analysis before launch.',
             '- Do not use these forecasts for automatic customer or seller penalties or claim realized savings.', '',
             '## 8. Methodology and limitations from source designs', '']
    for name, design in m.items():
        lines += [f'### `{name}.json`', '', '```json', json.dumps(design,indent=2,ensure_ascii=False), '```', '']
    lines += ['## 9. Reproducibility and audit trail', '',
              'Run from repository root after generating the five logistics report groups:', '', '```bash',
              'python -m src.logistics_analytics', 'python -m src.logistics_econometrics', 'python -m src.logistics_risk_prediction', 'python -m src.logistics_risk_diagnostics', 'python -m src.logistics_decision', 'python -m pytest tests/ -v', 'python -m src.logistics_intelligence_card', '```', '',
              'The card does not run pytest or certify its result. SHA-256 identifies the exact source bytes, not correctness. Individual order predictions and seller IDs are not reproduced in this card.', '',
              '| Source artifact | SHA-256 |', '| --- | --- |']
    for p in paths:
        lines.append(f'| `{p.name}` | `{hashlib.sha256(p.read_bytes()).hexdigest()}` |')
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp = output.with_suffix(output.suffix+'.tmp')
    tmp.write_text('\n'.join(lines)+'\n',encoding='utf-8'); tmp.replace(output)
    print(f'Source artifacts: {len(paths)} | CSV: {len(r)} | JSON: {len(m)}')
    print(f'Orders: {int(k.orders)} | SLA: {int(k.sla_orders)} | Late: {int(k.late_orders)}')
    print(f'Development-selected model: {selected} | Holdout orders: {int(t.orders)}')
    print('Status: RESEARCH AND SCENARIO PLANNING ONLY')
    print(f'Card: {output}\nLOGISTICS INTELLIGENCE CARD GENERATED SUCCESSFULLY')
    return output


if __name__ == '__main__':
    generate()
