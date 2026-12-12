"""MarketPulse | Retrospective logistics KPI, state flows and seller diagnostics.
Run from project root: python -m src.logistics_analytics
No database writes. The SLA denominator is observed valid delivered orders.
Single-seller attribution does not identify the cause of a delay.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPORTS = Path('reports')
CUTOFF = pd.Timestamp('2018-09-01')
MIN_SELLER_ORDERS = 50
MIN_ROUTE_ORDERS = 100
FLAGS = ['in_observation_scope', 'observed_valid_delivery', 'valid_promise',
         'sla_eligible', 'promise_due_in_scope', 'approval_before_purchase',
         'carrier_before_approval', 'carrier_before_purchase',
         'delivery_before_carrier', 'delivery_before_purchase', 'has_order_summary']
NUMERIC = ['merchandise_gmv_brl', 'freight_charged_brl', 'payment_value_brl',
           'item_rows', 'seller_count', 'missing_seller_rows', 'review_rows',
           'valid_review_rows', 'mean_review_score', 'delay_calendar_days',
           'delivery_elapsed_days', 'approval_to_carrier_days', 'carrier_to_delivery_days',
           'freight_to_gmv_ratio']


def load_data():
    from src.database import get_connection
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
            cur.execute("SET LOCAL statement_timeout = '120s'")
            cur.execute('SELECT * FROM mart.logistics_order_profile')
            orders = pd.DataFrame(cur.fetchall(), columns=[c[0] for c in cur.description])
            # Aggregate once before joining, so multi-item orders never multiply GMV.
            cur.execute('''WITH single_seller AS (
                SELECT order_id, min(seller_id) AS seller_id FROM core.order_items
                GROUP BY order_id HAVING count(DISTINCT seller_id)=1 AND count(seller_id)=count(*)
            ) SELECT a.order_id, a.seller_id, s.seller_state
              FROM single_seller a LEFT JOIN core.sellers s ON s.seller_id=a.seller_id''')
            sellers = pd.DataFrame(cur.fetchall(), columns=[c[0] for c in cur.description])
    return orders, sellers


def prepare(orders, sellers):
    d = orders.copy()
    if d.empty or d.order_id.isna().any() or not d.order_id.is_unique:
        raise ValueError('Empty logistics view or invalid order grain')
    for c in FLAGS:
        if d[c].isna().any() or not d[c].isin([True, False]).all():
            raise ValueError(f'Invalid flag: {c}')
        d[c] = d[c].astype(bool)
    for c in NUMERIC:
        d[c] = pd.to_numeric(d[c], errors='raise').astype(float)
        if np.isinf(d[c]).any():
            raise ValueError(f'Infinite value: {c}')
    for c in ['purchase_at', 'delivered_at', 'promised_at']:
        d[c] = pd.to_datetime(d[c], errors='raise')
    scope = d.purchase_at.lt(CUTOFF)
    valid = d.order_status.eq('delivered') & d.delivered_at.ge(d.purchase_at) & d.delivered_at.lt(CUTOFF)
    promise = d.promised_at.dt.normalize().ge(d.purchase_at.dt.normalize())
    due = scope & promise & d.promised_at.dt.normalize().lt(CUTOFF)
    for c, expected in [('in_observation_scope', scope), ('observed_valid_delivery', valid),
                        ('valid_promise', promise), ('sla_eligible', scope & valid & promise),
                        ('promise_due_in_scope', due)]:
        if not d[c].eq(expected).all():
            raise ValueError(f'SQL/Python contract mismatch: {c}')
    eligible = d.sla_eligible
    delay = (d.delivered_at.dt.normalize()-d.promised_at.dt.normalize()).dt.days
    if (d.loc[eligible,'delay_calendar_days'].ne(delay[eligible]).any()
            or d.loc[eligible,'is_late'].isna().any()
            or not d.loc[eligible,'is_late'].eq(delay[eligible].gt(0)).all()
            or d.loc[~eligible,['is_late','delay_calendar_days']].notna().any().any()):
        raise ValueError('SLA calendar-day contract mismatch')
    for c in ['delivery_elapsed_days','approval_to_carrier_days','carrier_to_delivery_days']:
        if d[c].lt(0).any():
            raise ValueError(f'Negative duration: {c}')
    if sellers.order_id.isna().any() or not sellers.order_id.is_unique:
        raise ValueError('Single-seller map violates order grain')
    d = d.merge(sellers, on='order_id', how='left', validate='one_to_one')
    single = d.seller_count.eq(1) & d.missing_seller_rows.eq(0)
    if not d.seller_id.notna().eq(single).all():
        raise ValueError('Single-seller map does not reconcile to order view')
    d['purchase_month'] = d.purchase_at.dt.strftime('%Y-%m')
    d['late'] = d.is_late.eq(True).astype(int)
    d['late_days'] = d.delay_calendar_days.where(d.late.eq(1))
    d['sla_delivery_days'] = d.delivery_elapsed_days.where(d.sla_eligible)
    d['due_late'] = (d.promise_due_in_scope & d.late.eq(1)).astype(int)
    d['due_unresolved'] = (d.promise_due_in_scope & ~d.observed_valid_delivery).astype(int)
    # Matched financial denominator; exclude invalid/missing amounts, not whole orders.
    financial = d.merchandise_gmv_brl.gt(0) & d.freight_charged_brl.ge(0) & d.item_rows.gt(0) & d.observed_valid_delivery
    d['financial_eligible'] = financial.astype(int)
    d['matched_gmv'] = d.merchandise_gmv_brl.where(financial)
    d['matched_freight'] = d.freight_charged_brl.where(financial)
    return d


def wilson(k, n):
    n = np.asarray(n, dtype=float); k = np.asarray(k, dtype=float)
    n = np.where(n > 0, n, np.nan)
    p = k/n; z = 1.959963984540054
    center = (p+z*z/(2*n))/(1+z*z/n)
    half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return np.maximum(0,center-half), np.minimum(1,center+half)


def summarize(d, keys):
    a = d.groupby(keys, dropna=False, sort=True).agg(
        orders=('order_id','size'), observed_deliveries=('observed_valid_delivery','sum'),
        sla_orders=('sla_eligible','sum'), late_orders=('late','sum'),
        promised_due_orders=('promise_due_in_scope','sum'), due_late_orders=('due_late','sum'),
        due_without_valid_delivery=('due_unresolved','sum'),
        mean_delivery_days=('sla_delivery_days','mean'), median_delivery_days=('sla_delivery_days','median'),
        p90_delivery_days=('sla_delivery_days',lambda s:s.quantile(.90)),
        mean_signed_delay_days=('delay_calendar_days','mean'), mean_late_days=('late_days','mean'),
        approval_to_carrier_n=('approval_to_carrier_days','count'),
        mean_approval_to_carrier_days=('approval_to_carrier_days','mean'),
        carrier_to_delivery_n=('carrier_to_delivery_days','count'),
        mean_carrier_to_delivery_days=('carrier_to_delivery_days','mean'),
        financial_orders=('financial_eligible','sum'), matched_gmv_brl=('matched_gmv','sum'),
        matched_freight_brl=('matched_freight','sum')).reset_index()
    a['on_time_orders'] = a.sla_orders-a.late_orders
    a['late_rate'] = a.late_orders/a.sla_orders.replace(0,np.nan)
    a['sla_coverage'] = a.sla_orders/a.orders
    a['due_not_confirmed_on_time_rate'] = (a.due_late_orders+a.due_without_valid_delivery)/a.promised_due_orders.replace(0,np.nan)
    a['freight_to_gmv_ratio'] = a.matched_freight_brl/a.matched_gmv_brl.replace(0,np.nan)
    a['late_ci_low'], a['late_ci_high'] = wilson(a.late_orders,a.sla_orders)
    return a


def analyze(d):
    x = d.loc[d.in_observation_scope].copy()
    if x.empty:
        raise ValueError('No orders in observation scope')
    x['population'] = 'all_scope_orders'
    x['customer_state'] = x.customer_state.fillna('UNKNOWN')
    single = x.loc[x.seller_id.notna()].copy()
    single['seller_state'] = single.seller_state.fillna('UNKNOWN')
    single['route_type'] = np.where(single.seller_state.eq('UNKNOWN') | single.customer_state.eq('UNKNOWN'),
                                     'unknown', np.where(single.seller_state.eq(single.customer_state),'within_state','interstate'))
    kpi = summarize(x,['population'])
    monthly = summarize(x,['purchase_month'])
    states = summarize(x,['customer_state'])
    flows = summarize(single,['seller_state','customer_state','route_type'])
    route_types = summarize(single,['route_type'])
    seller = summarize(single,['seller_id','seller_state'])
    seller['minimum_volume_met'] = seller.sla_orders.ge(MIN_SELLER_ORDERS)
    flows['minimum_volume_met'] = flows.sla_orders.ge(MIN_ROUTE_ORDERS)
    for a, pop in [(monthly,x),(states,x),(flows,single),(seller,single),(route_types,single)]:
        for col, expected in [('orders',len(pop)),('sla_orders',pop.sla_eligible.sum()),('late_orders',pop.late.sum())]:
            if a[col].sum()!=expected:
                raise ValueError(f'Group reconciliation failed: {col}')
    audit = pd.DataFrame([{'all_orders':len(d), 'scope_orders':len(x), 'outside_scope_orders':len(d)-len(x),
              'single_seller_scope_orders':len(single),'multi_seller_scope_orders':int(x.seller_count.gt(1).sum()),
              'scope_without_attributable_seller':len(x)-len(single), 'scope_without_items':int(x.item_rows.eq(0).sum()),
              'scope_without_summary':int((~x.has_order_summary).sum()), 'scope_multiple_reviews':int(x.review_rows.gt(1).sum()),
              'invalid_or_missing_promise':int((~x.valid_promise).sum()),
              **{c:int(x[c].sum()) for c in FLAGS[5:-1]}}])
    status = x.groupby('order_status',dropna=False).agg(orders=('order_id','size'),due=('promise_due_in_scope','sum'),due_without_valid_delivery=('due_unresolved','sum')).reset_index()
    # Delivery-month coverage of actual observations, distinct from purchase cohorts.
    coverage = x.loc[x.observed_valid_delivery].assign(delivery_month=lambda a:a.delivered_at.dt.strftime('%Y-%m')).groupby('delivery_month').size().rename('observed_deliveries').reset_index()
    return {'logistics_kpis':kpi,'logistics_monthly':monthly,'logistics_customer_states':states,
            'logistics_state_flows':flows,'logistics_route_types':route_types,'logistics_seller_summary':seller,
            'logistics_coverage_audit':audit,'logistics_status_coverage':status,'logistics_delivery_month_coverage':coverage}


def write_reports(results, reports=REPORTS):
    reports.mkdir(parents=True,exist_ok=True)
    for name, frame in results.items():
        frame.to_csv(reports/f'{name}.csv',index=False)
    (reports/'logistics_design.json').write_text(json.dumps({
        'cutoff_exclusive':str(CUTOFF.date()),'sla':'Observed valid deliveries only; calendar dates; late if actual > promised',
        'due_metric':'Late observed or no valid observed delivery among orders promised due by cutoff; includes cancellations and missing/invalid observations, not a late-delivery rate',
        'freight':'Recorded freight charged / merchandise GMV on the same financially eligible observed deliveries; not actual carrier cost',
        'flows':'One order once, only single-seller orders with all seller IDs present; unknown state retained; state pair is not shipment path',
        'seller_threshold':MIN_SELLER_ORDERS,'route_threshold':MIN_ROUTE_ORDERS,
        'intervals':'Nominal Wilson 95% intervals; descriptive, no clustering or multiplicity adjustment',
        'monthly':'Purchase month, not delivery month; recent cohorts may be incomplete; do not interpret trend causally',
        'status':'DESCRIPTIVE ONLY'},indent=2),encoding='utf-8')
    m=results['logistics_monthly']; fig,ax=plt.subplots(figsize=(11,4))
    ax.plot(m.purchase_month,100*m.late_rate,marker='o',label='Observed delivered SLA: late')
    ax.plot(m.purchase_month,100*m.due_not_confirmed_on_time_rate,marker='.',label='Due: not confirmed on time')
    ax.set_ylabel('Percent'); ax.set_xlabel('Purchase month'); ax.tick_params(axis='x',rotation=65); ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(reports/'logistics_monthly_sla.png',dpi=150); plt.close(fig)
    f=results['logistics_state_flows']; f=f.loc[f.route_type.ne('unknown')]
    if not f.empty:
        matrix=f.pivot(index='seller_state',columns='customer_state',values='orders').fillna(0)
        fig,ax=plt.subplots(figsize=(11,8)); im=ax.imshow(np.log1p(matrix.to_numpy()),aspect='auto',cmap='viridis')
        ax.set_xticks(range(len(matrix.columns)),matrix.columns,rotation=90); ax.set_yticks(range(len(matrix.index)),matrix.index)
        ax.set_xlabel('Customer state'); ax.set_ylabel('Seller state'); ax.set_title('Single-seller order flows (log1p count)'); fig.colorbar(im,ax=ax)
        fig.tight_layout(); fig.savefig(reports/'logistics_state_flows.png',dpi=150); plt.close(fig)


def main():
    print('Loading logistics view and single-seller mapping...',flush=True)
    d=prepare(*load_data()); results=analyze(d); write_reports(results)
    k=results['logistics_kpis'].iloc[0]
    print('COVERAGE AUDIT\n',results['logistics_coverage_audit'].T.to_string(header=False))
    print(f'Orders: {int(k.orders)} | SLA orders: {int(k.sla_orders)} | late: {int(k.late_orders)} ({k.late_rate:.4%})')
    print(f'Due orders: {int(k.promised_due_orders)} | due without valid observed delivery: {int(k.due_without_valid_delivery)} | due not confirmed on time: {k.due_not_confirmed_on_time_rate:.4%}')
    print(f'Delivery median: {k.median_delivery_days:.3f} d | P90: {k.p90_delivery_days:.3f} d | matched freight / GMV: {k.freight_to_gmv_ratio:.4%}')
    print('ROUTE TYPES\n',results['logistics_route_types'][['route_type','orders','sla_orders','late_rate','mean_delivery_days']].to_string(index=False))
    s=results['logistics_seller_summary']; f=results['logistics_state_flows']
    print(f'Sellers: {len(s)} | sellers with >= {MIN_SELLER_ORDERS} SLA orders: {int(s.minimum_volume_met.sum())} | state pairs: {len(f)}')
    print('PASS: SQL/Python metric contract and group reconciliation')
    print('STATUS: DESCRIPTIVE ONLY')
    print('LOGISTICS ANALYTICS COMPLETED')

if __name__=='__main__':
    main()
