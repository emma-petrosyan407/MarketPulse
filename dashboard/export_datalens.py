"""MarketPulse | Export four aggregate BI datasets, no database access.
Run: python dashboard/export_datalens.py
Only the explicit columns below are exported. No customer or seller identifiers.
"""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COUNTS = ['orders','observed_deliveries','sla_orders','late_orders','on_time_orders',
          'promised_due_orders','due_late_orders','due_without_valid_delivery','financial_orders']
MONEY = ['matched_gmv_brl','matched_freight_brl']


def read(folder, name, key, fields):
    d = pd.read_csv(folder / (name + '.csv'), usecols=[key, *fields])[[key,*fields]]
    if d.empty or d[key].isna().any() or d[key].duplicated().any():
        raise ValueError(f'{name}: empty data, null or duplicate key')
    for c in fields:
        d[c] = pd.to_numeric(d[c], errors='raise')
        if not np.isfinite(d[c]).all() or (d[c]<0).any():
            raise ValueError(f'{name}: invalid {c}')
    return d


def integers(d, fields):
    for c in fields:
        if not np.equal(d[c],np.floor(d[c])).all():
            raise ValueError(f'Noninteger count: {c}')
        d[c] = d[c].astype('int64')


def logistics(folder,name,key):
    d=read(folder,name,key,COUNTS+MONEY)
    integers(d,COUNTS)
    ok=(d.late_orders+d.on_time_orders==d.sla_orders)&(d.sla_orders<=d.observed_deliveries)&(d.observed_deliveries<=d.orders)&(d.due_late_orders+d.due_without_valid_delivery<=d.promised_due_orders)&(d.promised_due_orders<=d.orders)&(d.financial_orders<=d.orders)
    if not ok.all(): raise ValueError(f'{name}: denominator reconciliation failed')
    d['due_not_confirmed_orders']=d.due_late_orders+d.due_without_valid_delivery
    if key=='purchase_month':
        if not d[key].astype(str).str.fullmatch(r'\d{4}-\d{2}').all(): raise ValueError('Invalid purchase month')
        d[key]=pd.to_datetime(d[key],format='%Y-%m').dt.strftime('%Y-%m-%d')
    else:
        if not d[key].astype(str).str.fullmatch(r'[A-Z]{2}|UNKNOWN').all(): raise ValueError('Invalid state code')
    return d.sort_values(key)


def export(folder=ROOT/'reports', output=ROOT/'dashboard'/'datalens_exports'):
    monthly=logistics(folder,'logistics_monthly','purchase_month')
    states=logistics(folder,'logistics_customer_states','customer_state')
    if not np.array_equal(monthly[COUNTS].sum().values,states[COUNTS].sum().values):
        raise ValueError('Monthly and state order counts do not reconcile')
    if not np.allclose(monthly[MONEY].sum(),states[MONEY].sum(),rtol=0,atol=.02):
        raise ValueError('Monthly and state monetary totals do not reconcile')
    marketing=read(folder,'marketing_channel_analysis','origin',['leads','deals','deals_90d'])
    integers(marketing,['leads','deals','deals_90d'])
    if not ((marketing.deals_90d<=marketing.deals)&(marketing.deals<=marketing.leads)).all():
        raise ValueError('Marketing counts do not reconcile')
    rfm=read(folder,'customer_rfm_summary','rfm_segment',['customers','gmv_brl'])
    integers(rfm,['customers'])
    if (rfm.customers<=0).any(): raise ValueError('Empty customer segment')
    frames={'mp_monthly':monthly,'mp_states':states,'mp_marketing':marketing,'mp_rfm':rfm}
    output.mkdir(parents=True,exist_ok=True)
    for name,d in frames.items():
        p=output/(name+'.csv'); d.to_csv(p,index=False,encoding='utf-8')
        print(f'{p.name}: {len(d)} rows | {len(d.columns)} columns')
    print(f'Orders: {monthly.orders.sum():,} | SLA: {monthly.sla_orders.sum():,} | late: {monthly.late_orders.sum():,}')
    print(f'Matched GMV: {monthly.matched_gmv_brl.sum():,.2f} BRL | Customers (RFM): {rfm.customers.sum():,}')
    print(f'Leads: {marketing.leads.sum():,} | Deals: {marketing.deals.sum():,} | 90-day deals: {marketing.deals_90d.sum():,}')
    print('PASS: aggregate counts, financial reconciliation and allowlisted export columns')
    print(f'DATALENS EXPORT COMPLETED | {output}')
    return frames

if __name__=='__main__':
    export()
