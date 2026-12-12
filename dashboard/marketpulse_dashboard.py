"""MarketPulse dashboard v0.7. Save as dashboard/marketpulse_dashboard.py.
Run from repository root: python -m streamlit run dashboard/marketpulse_dashboard.py
Read-only aggregate report interface; no individual records or database credentials.
"""
from pathlib import Path
import pandas as pd
import json
from html import escape
import sys
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
from regional_map import ASSET, METRICS, build_map
from economic_panels import regional_panel, seller_panel
import plotly.express as px
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports'
TEAL = '#168F83'
BLUE = '#5279D6'
AMBER = '#C47A36'


def read_report(name, columns, folder=REPORTS):
    path = Path(folder) / f'{name}.csv'
    d = pd.read_csv(path)
    missing = set(columns) - set(d.columns)
    if missing or d.empty:
        raise ValueError(f'{path.name}: missing columns {sorted(missing)} or empty report')
    return d


def divide(a, b):
    return float(a) / float(b) if b > 0 else float('nan')


def monthly_totals(d):
    if d.empty:
        raise ValueError('Choose at least one month')
    cols = ['orders','sla_orders','late_orders','promised_due_orders','due_late_orders',
            'due_without_valid_delivery','matched_gmv_brl','matched_freight_brl']
    s = d[cols].sum(min_count=1)
    if not (0 <= s.late_orders <= s.sla_orders <= s.orders and
            0 <= s.due_late_orders+s.due_without_valid_delivery <= s.promised_due_orders <= s.orders):
        raise ValueError('Monthly logistics denominators do not reconcile')
    return dict(orders=s.orders, sla_orders=s.sla_orders, late_orders=s.late_orders,
                late_rate=divide(s.late_orders,s.sla_orders),
                due_rate=divide(s.due_late_orders+s.due_without_valid_delivery,s.promised_due_orders),
                matched_gmv=s.matched_gmv_brl, freight_ratio=divide(s.matched_freight_brl,s.matched_gmv_brl))


def pct(v):
    return f'{v:.2%}' if pd.notna(v) else 'N/A'


def number(v):
    return f'{v:,.0f}' if pd.notna(v) else 'N/A'


def money(v):
    return f'R$ {v:,.0f}' if pd.notna(v) else 'N/A'


def style(fig, height=355):
    # Streamlit supplies the active theme for text, axes, legend and controls.
    # Shared mid-tone series colors remain distinct in either theme.
    fig.update_layout(height=height, template=None, paper_bgcolor='rgba(0,0,0,0)',
                      plot_bgcolor='rgba(0,0,0,0)',
                      margin=dict(l=18,r=18,t=28,b=36), legend=dict(orientation='h',y=-.18,x=0), hoverlabel=dict(namelength=-1), bargap=.24)
    fig.update_xaxes(zeroline=False,automargin=True)
    fig.update_yaxes(zeroline=False,automargin=True)
    return fig


def load_monthly():
    return read_report('logistics_monthly',['purchase_month','orders','sla_orders','late_orders','promised_due_orders',
        'due_late_orders','due_without_valid_delivery','matched_gmv_brl','matched_freight_brl',
        'late_rate','due_not_confirmed_on_time_rate','mean_delivery_days']).sort_values('purchase_month')


def trend(d):
    fig=go.Figure()
    for c,label,color in [('late_rate','Delivered late',TEAL),('due_not_confirmed_on_time_rate','Not confirmed on time',AMBER)]:
        fig.add_trace(go.Scatter(x=d.purchase_month,y=d[c]*100,name=label,mode='lines+markers',line=dict(color=color,width=2.5),hovertemplate='%{x}<br>%{y:.2f}%<extra>%{fullData.name}</extra>'))
    fig.update_yaxes(title='Share (%)',rangemode='tozero')
    return style(fig)


def scenario_rows(d, split, cost, value, effect, budget):
    import numpy as np
    z=d.loc[d.split.eq(split) & np.isclose(d.cost_per_contact_brl,cost) &
            np.isclose(d.value_per_avoided_event_brl,value) &
            np.isclose(d.effective_prevention_fraction,effect) &
            np.isclose(d.monthly_budget_brl,budget)].copy()
    if z.empty or z.policy.duplicated().any():
        raise ValueError('Scenario missing or duplicated')
    if not np.allclose(z.spend_brl,z.contacts*cost):
        raise ValueError('Scenario spend does not reconcile')
    if not np.allclose(z.predicted_net_brl,z.predicted_events_in_group*value*effect-z.spend_brl):
        raise ValueError('Scenario expected benefit does not reconcile')
    return z


def retention_scenario(n,p0,u,m,margin,contact,coupon=0.,fixed=0.):
    # Reuse the original economics engine, not a second implementation.
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0,str(ROOT))
    from src.customer_retention_economics import economics
    return economics(n,p0,u,m,margin,contact,coupon,fixed)


def main():
    import streamlit as st
    st.set_page_config(page_title='MarketPulse | Decision Intelligence',page_icon='📊',layout='wide',initial_sidebar_state='expanded')
    st.markdown('''<style>
      /* Native theme controls colors. No fixed dark backgrounds on light theme. */
      .block-container {max-width:1480px;padding-top:5rem;padding-bottom:3rem;}
      [data-testid="stSidebar"] {border-right:1px solid color-mix(in srgb,currentColor 12%,transparent);}
      [data-testid="stSidebar"] [role="radiogroup"] {gap:3px;}
      [data-testid="stSidebar"] [role="radiogroup"] label {padding:9px 11px;border-radius:9px;min-height:38px;margin:0;}
      [data-testid="stSidebar"] [role="radiogroup"] label:hover {background:color-mix(in srgb,currentColor 7%,transparent);}
      [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:color-mix(in srgb,#168F83 19%,transparent);box-shadow:inset 3px 0 #168F83;font-weight:700;}
      [data-testid="stMetric"] {background:color-mix(in srgb,currentColor 3.5%,transparent);border:1px solid color-mix(in srgb,currentColor 12%,transparent);border-radius:14px;padding:17px 18px;min-height:114px;box-shadow:0 3px 12px rgba(0,0,0,.04);}
      [data-testid="stMetricValue"] {font-size:clamp(1.25rem,2.1vw,2.1rem);font-variant-numeric:tabular-nums;letter-spacing:-.035em;}
      [data-testid="stMetricLabel"] p {white-space:normal;overflow:visible;text-overflow:clip;font-size:.84rem;}
      h1,h2,h3 {letter-spacing:-.035em;}
      .mp-kicker {font-size:.72rem;font-weight:750;letter-spacing:.16em;text-transform:uppercase;opacity:.82;}
      .mp-head {border:1px solid color-mix(in srgb,currentColor 12%,transparent);border-radius:16px;padding:22px 24px 20px;background:linear-gradient(120deg,rgba(22,143,131,.12),transparent 70%);margin-bottom:8px;}
      .mp-head h1 {font-size:clamp(1.7rem,3vw,2.65rem);line-height:1.17;margin:10px 0 7px;padding:0;font-weight:750;}
      .mp-sub {font-size:.93rem;opacity:.78;line-height:1.5;}
      .mp-note {background:color-mix(in srgb,#168F83 9%,transparent);border-left:3px solid #168F83;border-radius:8px;padding:14px 17px;font-size:.91rem;line-height:1.55;}
      .mp-brand {font-size:1.7rem;font-weight:800;letter-spacing:-.055em;display:flex;align-items:center;gap:.65rem;line-height:1.2;}
      .mp-brand svg {width:38px;height:38px;flex:none;color:#168F83;}
      .mp-sidebar-label {font-size:.69rem;font-weight:700;letter-spacing:.14em;opacity:.68;margin:17px 0 4px;}
      .mp-insight-label {font-size:.7rem;font-weight:750;letter-spacing:.12em;opacity:.78;margin-bottom:5px;}
      [data-testid="stDataFrame"] {border-radius:10px;overflow:hidden;}
      @media (max-width: 750px) {.block-container {padding-top:4.5rem;} .mp-head {padding:16px;} [data-testid="stMetric"] {padding:12px;min-height:95px;}}
      </style>''',unsafe_allow_html=True)
    st.sidebar.markdown('''<div class="mp-brand"><svg viewBox="0 0 48 48" fill="none" aria-hidden="true"><rect x="8" y="8" width="32" height="32" rx="7" transform="rotate(45 24 24)" stroke="currentColor" stroke-width="2.6"/><path d="M8 25h9l6-11 6 19 5-8h6" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/></svg><span>MarketPulse</span></div>''',unsafe_allow_html=True)
    st.sidebar.caption('Marketplace decision intelligence')
    st.sidebar.markdown('<div class="mp-sidebar-label">ANALYTICS WORKSPACE</div>',unsafe_allow_html=True)
    page=st.sidebar.radio('Workspace',['Overview','Marketing','Sellers','Regions','Customers','Logistics','Decision Lab','Model Performance','Data Quality'],label_visibility='collapsed')
    st.sidebar.divider()
    st.sidebar.markdown('<div class="mp-sidebar-label">RESEARCH SNAPSHOT</div>',unsafe_allow_html=True)
    st.sidebar.caption('Olist · Brazil · 2016–2018 · BRL')
    st.sidebar.caption('Independent portfolio research · v0.7')
    if st.sidebar.button('Reload reports',width='stretch'):
        st.cache_data.clear()
    st.sidebar.caption('Read-only reports · No live scoring')
    st.sidebar.caption('Theme: top-right ⋮ → Settings → Theme. Light and Dark supported.')

    @st.cache_data(show_spinner=False)
    def cached(name, cols, modified):
        return read_report(name,cols)

    def load(name, cols):
        return cached(name,tuple(cols),(REPORTS/f'{name}.csv').stat().st_mtime_ns)

    def download(frame, name, label='Download displayed data (CSV)'):
        # Only explicitly selected aggregate tables are exported.
        st.download_button(label,frame.to_csv(index=False).encode('utf-8'),
                           file_name=name+'.csv',mime='text/csv',key='export_'+name)

    def header(kicker,title,desc):
        st.markdown(f'<header class="mp-head"><div class="mp-kicker">{escape(kicker)}</div><h1>{escape(title)}</h1><div class="mp-sub">{escape(desc)}</div></header>',unsafe_allow_html=True)

    def metrics(items):
        for c,(label,value) in zip(st.columns(len(items)),items): c.metric(label,value)

    def plot(fig):
        with st.container(border=True):
            st.plotly_chart(fig,width="stretch",theme="streamlit",config={"displaylogo":False,"responsive":True,"scrollZoom":False})

    def note(s):
        st.markdown('<div class="mp-note"><div class="mp-insight-label">ANALYST NOTE</div>'+escape(s)+'</div>',unsafe_allow_html=True)

    def customer_counts():
        d=load('customer_kpis',['metric','value']).set_index('metric').value
        return int(float(d['unique_customers'])),int(float(d['later_day_repeat_customers']))

    def logistics_kpi():
        d=load('logistics_kpis',['orders','sla_orders','late_rate','median_delivery_days','p90_delivery_days','matched_gmv_brl','freight_to_gmv_ratio','due_not_confirmed_on_time_rate'])
        if len(d)!=1: raise ValueError('Expected one logistics KPI row')
        return d.iloc[0]

    def monthly():
        return load('logistics_monthly',['purchase_month','orders','sla_orders','late_orders','promised_due_orders','due_late_orders','due_without_valid_delivery','matched_gmv_brl','matched_freight_brl','late_rate','due_not_confirmed_on_time_rate','mean_delivery_days']).sort_values('purchase_month')

    try:
        if page=='Overview':
            header('01 / Executive overview','Marketplace performance','Historical marketplace snapshot • distinct metric populations')
            k=logistics_kpi(); n,r=customer_counts()
            metrics([('Orders in scope',number(k.orders)),('Eligible customers',number(n)),('On-time SLA',pct(1-k.late_rate)),('Later-day repeat',pct(divide(r,n)))])
            st.caption('Full history · Orders: logistics scope through Aug 2018. Customers: eligible delivered positive-GMV orders, unequal follow-up. Later-day repeat: a purchase on a different calendar day. On-time: valid delivered SLA only.')
            st.subheader('Commerce trends')
            m=monthly()
            months=m.purchase_month.tolist()
            start,end=st.select_slider('Purchase-month range',options=months,value=(months[0],months[-1]))
            m=m.loc[m.purchase_month.between(start,end)]
            t=monthly_totals(m)
            st.caption('Selected months only • headline cards above remain full-history')
            metrics([('Orders',number(t['orders'])),('Matched GMV',money(t['matched_gmv'])),('Late SLA',pct(t['late_rate']))])
            left,right=st.columns(2)
            with left:
                st.markdown('**Order volume**')
                plot(style(px.bar(m,x='purchase_month',y='orders',labels={'purchase_month':'Purchase month','orders':'Orders'},color_discrete_sequence=[TEAL])))
            with right:
                st.markdown('**Merchandise GMV**')
                plot(style(px.line(m,x='purchase_month',y='matched_gmv_brl',markers=True,labels={'purchase_month':'Purchase month','matched_gmv_brl':'Matched merchandise GMV (BRL)'},color_discrete_sequence=[BLUE])))
            st.caption('GMV is for matched financially eligible observed deliveries, not marketplace revenue or total placed-order GMV.')
            download(m,'overview_selected_months')
            st.subheader('Delivery reliability')
            min_sla=st.number_input('Minimum monthly SLA orders for trend',min_value=0,max_value=10000,value=100,step=50)
            mtrend=m.copy()
            mtrend.loc[mtrend.sla_orders.lt(min_sla),'late_rate']=float('nan')
            mtrend.loc[mtrend.promised_due_orders.lt(min_sla),'due_not_confirmed_on_time_rate']=float('nan')
            plot(trend(mtrend));st.caption('Low-volume points suppressed independently for each denominator; gaps are not zeros.')
            note('Monitor delivered SLA and the wider due-order confirmation metric separately. Recent purchase cohorts may be incomplete.')
        elif page=='Marketing':
            header('02 / Growth intelligence','Marketing acquisition','Historical Olist marketing funnel • channel comparison')
            d=load('marketing_channel_analysis',['origin','leads','deals','deals_90d','conv_90d_pct'])
            choices=st.multiselect('Acquisition channels',d.origin.tolist(),default=d.origin.tolist())
            d=d[d.origin.isin(choices)].copy()
            if d.empty: st.info('Select at least one channel.');return
            metrics([('Leads',number(d.leads.sum())),('Deals (all observed)',number(d.deals.sum())),('Deals within 90 days',number(d.deals_90d.sum())),('Reported 90-day ratio',pct(divide(d.deals_90d.sum(),d.leads.sum())))])
            a,b=st.columns(2)
            with a:
                st.subheader('Acquisition volume');plot(style(px.bar(d.sort_values('leads'),x='leads',y='origin',orientation='h',labels={'origin':'Channel'},color_discrete_sequence=[BLUE])))
            with b:
                st.subheader('90-day conversion');plot(style(px.bar(d.sort_values('conv_90d_pct'),x='conv_90d_pct',y='origin',orientation='h',labels={'conv_90d_pct':'Conversion (%)','origin':'Channel'},color_discrete_sequence=[TEAL])))
            st.dataframe(d,width="stretch",hide_index=True)
            download(d,'marketing_selected_channels')
            note('Channel conversion is descriptive; acquisition cost and randomized incremental effects are unavailable. Check maturity definitions before causal or ROI claims.')
        elif page=='Customers':
            header('05 / Customer intelligence','Customer value & retention','Retrospective eligible deliveries • customer-level analytics')
            n,r=customer_counts(); d=load('customer_rfm_summary',['rfm_segment','customers','customer_share_pct','gmv_share_pct','mean_gmv_brl'])
            g=load('customer_gmv_concentration',['metric','value']).set_index('metric').value
            metrics([('Customers',number(n)),('Repeat customers',number(r)),('Observed repeat rate',pct(divide(r,n))),('GMV Gini',f'{float(g["gini_coefficient"]):.3f}')])
            st.subheader('RFM · customer share vs GMV share')
            z=d.sort_values('gmv_share_pct');fig=go.Figure()
            for c,l,co in [('customer_share_pct','Customer share',BLUE),('gmv_share_pct','GMV share',TEAL)]: fig.add_bar(x=z[c],y=z.rfm_segment,name=l,orientation='h',marker_color=co)
            fig.update_layout(barmode='group');fig.update_xaxes(title='Share (%)');plot(style(fig,420))
            st.dataframe(d,width="stretch",hide_index=True)
            download(d,'customer_rfm_segments')
            st.subheader('Monthly cohort retention')
            h=load('customer_retention_matrix',['cohort_month','0']).set_index('cohort_month')
            hs=sorted([c for c in h.columns if c.isdigit() and int(c)>0],key=int)
            if hs:
                fig=go.Figure(go.Heatmap(z=h[hs].to_numpy(dtype=float),x=['M'+c for c in hs],y=h.index.astype(str),colorscale='Teal',colorbar=dict(title='%'),hovertemplate='Cohort %{y}<br>%{x}: %{z:.2f}%<extra></extra>',hoverongaps=False))
                fig.update_yaxes(autorange='reversed');plot(style(fig,490))
                download(h.reset_index(),'customer_cohort_retention')
                st.caption('M0 omitted (100% by definition). Blank cells are unobserved future months, not zero retention.')
            st.subheader('Repeat prediction · temporal holdout')
            p=load('customer_prediction_summary',['split','model','monthly_weighted_ap','roc_auc','brier_score','top10_lift'])
            p=p[p.split.eq('holdout')];st.dataframe(p[['model','monthly_weighted_ap','roc_auc','brier_score','top10_lift']],width="stretch",hide_index=True)
            note('Observed repeat rate is not lifetime churn. Propensity prediction is not uplift modeling; CLV extrapolation is not validated.')
        elif page=='Logistics':
            header('06 / Operational intelligence','Delivery & logistics','Purchase cohorts • recorded delivery outcomes • BRL')
            m=monthly(); months=m.purchase_month.tolist()
            selected=st.multiselect('Purchase months',months,default=months)
            d=m[m.purchase_month.isin(selected)]
            if d.empty: st.info('Select at least one month.');return
            t=monthly_totals(d)
            metrics([('Orders',number(t['orders'])),('Delivered late',pct(t['late_rate'])),('Due: not confirmed on time',pct(t['due_rate'])),('Matched freight / GMV',pct(t['freight_ratio']))])
            st.subheader('Reliability over time');plot(trend(d))
            st.caption('All four KPIs above use the selected purchase months. Ratios are recomputed from counts and sums, not averages of monthly ratios.')
            download(d,'logistics_selected_months')
            st.divider();st.subheader('Full history · route comparison')
            st.caption('Independent of the month filter. Single-seller orders only; these groups are not actual shipment paths.')
            f=load('logistics_route_types',['route_type','orders','sla_orders','late_rate','mean_delivery_days'])
            a,b=st.columns(2)
            with a:
                fig=px.bar(f,x='route_type',y=f.late_rate*100,labels={'route_type':'Route','y':'Late (%)'},color_discrete_sequence=[AMBER]);plot(style(fig))
            with b:
                plot(style(px.bar(f,x='route_type',y='mean_delivery_days',labels={'route_type':'Route','mean_delivery_days':'Mean delivery (days)'},color_discrete_sequence=[TEAL])))
            st.subheader('Full history · seller screening')
            s=load('logistics_seller_summary',['seller_id','seller_state','sla_orders','late_orders','late_rate','late_ci_low','late_ci_high'])
            min_n=st.slider('Minimum SLA orders per seller',10,200,50,10)
            z=s[s.sla_orders.ge(min_n)].sort_values(['late_rate','sla_orders'],ascending=False).head(25).copy()
            z['seller_id']=z.seller_id.astype(str).str[:8]+'…';st.dataframe(z[['seller_id','seller_state','sla_orders','late_orders','late_rate','late_ci_low','late_ci_high']],width="stretch",hide_index=True)
            note('Screening only. Seller attribution does not establish responsibility; nominal intervals do not adjust for clustering or multiple comparisons.')
        elif page=='Sellers':
            header('03 / Seller intelligence','Seller activation & value','Historical marketing cohorts • channel-level economics')
            d=load('seller_activation_analysis',['origin','eligible_sellers','activated_sellers','activation_pct','orders_90d','gmv_90d'])
            choice=st.multiselect('Acquisition channels',d.origin.tolist(),default=d.origin.tolist())
            z=d[d.origin.isin(choice)].copy()
            if z.empty: st.info('Select at least one channel.');return
            metrics([('Eligible sellers',number(z.eligible_sellers.sum())),('Activated sellers',number(z.activated_sellers.sum())),('Activation rate',pct(divide(z.activated_sellers.sum(),z.eligible_sellers.sum()))),('90-day GMV',money(z.gmv_90d.sum()))])
            a,b=st.columns(2)
            with a: plot(style(px.bar(z.sort_values('activation_pct'),x='activation_pct',y='origin',orientation='h',labels={'activation_pct':'Activation (%)','origin':'Channel'},color_discrete_sequence=[TEAL])))
            with b: plot(style(px.bar(z.sort_values('gmv_90d'),x='gmv_90d',y='origin',orientation='h',labels={'gmv_90d':'GMV (BRL)','origin':'Channel'},color_discrete_sequence=[BLUE])))
            st.dataframe(z,hide_index=True,width='stretch')
            download(z,'seller_selected_channels')
            st.subheader('Commercial ranking · temporal evaluation')
            g=load('gmv_commercial_ranking',['horizon','model','sellers','gmv_lift','gmv_capture_pct'])
            horizon=st.selectbox('Horizon (days)',sorted(g.horizon.unique().tolist()))
            g=g[g.horizon.eq(horizon)].sort_values('gmv_lift',ascending=False)
            plot(style(px.bar(g,x='gmv_lift',y='model',orientation='h',color_discrete_sequence=[BLUE],labels={'gmv_lift':'GMV lift vs random'})))
            st.dataframe(g,hide_index=True,width='stretch')
            note('Historical commercial ranking is research only. Channel comparisons are not causal returns on marketing spend.')
        elif page=='Regions':
            header('04 / Regional intelligence','Geography of demand & delivery','Full-history state aggregates • Brazil')
            d=load('logistics_customer_states',['customer_state','orders','sla_orders','late_orders','late_rate','matched_gmv_brl'])
            selected=st.multiselect('Buyer states',d.customer_state.tolist(),default=d.customer_state.tolist())
            z=d[d.customer_state.isin(selected)]
            if z.empty: st.info('Select at least one state.');return
            metrics([('Orders',number(z.orders.sum())),('Matched GMV',money(z.matched_gmv_brl.sum())),('Late SLA',pct(divide(z.late_orders.sum(),z.sla_orders.sum())))])
            a,b=st.columns(2)
            with a: plot(style(px.bar(z.nlargest(15,'orders').sort_values('orders'),x='orders',y='customer_state',orientation='h',color_discrete_sequence=[TEAL])))
            with b:
                min_n=st.slider('Minimum state SLA orders',10,500,100,10)
                q=z[z.sla_orders.ge(min_n)].nlargest(15,'late_rate').sort_values('late_rate')
                plot(style(px.bar(q,x=q.late_rate*100,y='customer_state',orientation='h',labels={'x':'Late (%)'},color_discrete_sequence=[AMBER])))
            st.subheader('Brazil · state-level map')
            mode=st.radio('Map metric',list(METRICS),horizontal=True)
            if ASSET.is_file():
                geo=json.loads(ASSET.read_text(encoding='utf-8'))
                plot(style(build_map(z,geo,mode,min_n),560))
                st.caption('Boundaries: IBGE simplified geographic mesh (current API snapshot, not a historical boundary reconstruction). Gray = unselected, no data or below SLA threshold. Full-history aggregates.')
            else:
                st.info('Local IBGE boundaries not downloaded. Run python dashboard/regional_map.py once; existing charts are available.')
            st.subheader('Seller → buyer state flows')
            f=load('logistics_state_flows',['seller_state','customer_state','orders','route_type'])
            f=f[f.customer_state.isin(selected)&f.route_type.ne('unknown')]
            if not f.empty:
                import numpy as np
                matrix=f.pivot_table(index='seller_state',columns='customer_state',values='orders',aggfunc='sum',fill_value=0)
                fig=go.Figure(go.Heatmap(z=np.log1p(matrix.to_numpy()),customdata=matrix.to_numpy(),x=matrix.columns,y=matrix.index,colorscale='Teal',colorbar=dict(title='log(1+n)'),hovertemplate='Seller %{y} → buyer %{x}<br>Orders: %{customdata:,.0f}<extra></extra>'))
                plot(style(fig,540))
            st.caption('Single-seller orders only in flow matrix. State pairs do not represent observed transport paths. The 2017 economic study below uses a separate population.')
            st.dataframe(z,hide_index=True,width='stretch')
            download(z,'regional_selected_states')
            regional_panel(st,load,plot,style,download,note)
        elif page=='Decision Lab':
            header('07 / Decision intelligence','Logistics resource allocation','Saved scenario grid • assumptions, not realized profit')
            d=load('logistics_decision_summary',['split','policy','cost_per_contact_brl','value_per_avoided_event_brl','effective_prevention_fraction','monthly_budget_brl','contacts','spend_brl','predicted_events_in_group','predicted_net_brl','retrospective_scenario_net_brl','worst_case_predicted_net_brl'])
            split=st.radio('Evaluation period',['development','holdout'],horizontal=True,index=1)
            a,b=st.columns(2)
            with a:
                cost=st.select_slider('Cost per contact (BRL)',options=sorted(d.cost_per_contact_brl.unique().tolist()),value=1.)
                value=st.select_slider('Value per prevented event (BRL)',options=sorted(d.value_per_avoided_event_brl.unique().tolist()),value=50.)
            with b:
                eff=st.select_slider('Assumed prevention fraction',options=sorted(d.effective_prevention_fraction.unique().tolist()),value=.15,format_func=lambda v:f'{v:.0%}')
                budget=st.select_slider('Monthly budget (BRL)',options=sorted(d.monthly_budget_brl.unique().tolist()),value=500.)
            z=scenario_rows(d,split,cost,value,eff,budget)
            fig=go.Figure()
            for c,label,color in [('predicted_net_brl','Forecast scenario',TEAL),('retrospective_scenario_net_brl','Observed-risk scenario',BLUE),('worst_case_predicted_net_brl','Pessimistic forecast',AMBER)]:
                fig.add_bar(x=z.policy,y=z[c],name=label,marker_color=color)
            fig.update_layout(barmode='group');fig.update_yaxes(title='Net benefit (BRL)');plot(style(fig,430))
            st.dataframe(z[['policy','contacts','spend_brl','predicted_net_brl','retrospective_scenario_net_brl','worst_case_predicted_net_brl']],hide_index=True,width='stretch')
            download(z,'logistics_selected_scenario')
            note('No action is a valid comparator. Prevention, value and costs are hypothetical. Monthly batch policies are not live order-level allocation. Do not select a production policy on holdout.')
            st.divider(); st.subheader('Customer retention · interactive economics')
            anchor=load('customer_retention_economic_anchor',['baseline_positive_rate','conditional_gmv_brl'])
            if len(anchor)!=1: raise ValueError('Expected one retention economics anchor')
            p0=float(anchor.iloc[0].baseline_positive_rate); amount=float(anchor.iloc[0].conditional_gmv_brl)
            if not 0<p0<1 or not amount>0: raise ValueError('Invalid retention anchor')
            st.caption(f'Historical holdout reference: positive realized GMV rate {p0:.2%}; conditional mean merchandise GMV R$ {amount:,.2f}. Not a treatment effect estimate.')
            a,b,c=st.columns(3)
            with a:
                n=st.number_input('Customers contacted',min_value=0,max_value=100000,value=1000,step=100)
                uplift=st.slider('Assumed uplift (percentage points)',0.,min(5.,100*(1-p0)),min(1.,100*(1-p0)),.05)
            with b:
                margin=st.slider('Contribution margin (%)',0,50,15)
                contact=st.number_input('Contact cost (BRL)',min_value=0.,max_value=20.,value=.5,step=.1)
            with c:
                coupon=st.number_input('Coupon per positive-GMV customer (BRL)',min_value=0.,max_value=100.,value=0.,step=.5)
                fixed=st.number_input('Fixed campaign cost (BRL)',min_value=0.,max_value=100000.,value=100.,step=50.)
            result=retention_scenario(n,p0,uplift/100,amount,margin/100,contact,coupon,fixed)
            metrics([('Incremental GMV',money(result['incremental_gmv_brl'])),('Campaign costs',money(result['program_cost_brl'])),('Net contribution',money(result['net_contribution_brl']))])
            be=result['break_even_uplift_pp']
            st.caption('Break-even uplift: '+('N/A' if pd.isna(be) else f'{be:.2f} percentage points'))
            sensitivity=pd.DataFrame([{'uplift_pp':u,**retention_scenario(n,p0,u/100,amount,margin/100,contact,coupon,fixed)} for u in sorted(set([0.,uplift]+[i/4 for i in range(21) if i/400<=1-p0]))])
            fig=px.line(sensitivity,x='uplift_pp',y='net_contribution_brl',markers=True,color_discrete_sequence=[TEAL],labels={'uplift_pp':'Assumed uplift (pp)','net_contribution_brl':'Net contribution (BRL)'})
            fig.add_hline(y=0,line_dash='dash',line_color=AMBER);plot(style(fig))
            download(pd.DataFrame([{'contacts':n,'baseline_positive_rate':p0,'conditional_gmv_brl':amount,'uplift_pp':uplift,'margin':margin/100,'contact_cost_brl':contact,'coupon_brl':coupon,'fixed_cost_brl':fixed,**result}]),'retention_interactive_scenario')
            note('Scenario only. A coupon is charged to all treated customers with positive GMV, including those who would have purchased anyway. Zero contacts means no program costs. No causal effect is estimated.')
            st.subheader('Customer retention · experiment planning')
            e=load('customer_retention_experiment_design',[])
            st.dataframe(e,hide_index=True,width='stretch')
            st.caption('Sample sizes concern a difference in purchase proportions, not profit; assumptions are not measured treatment effects.')
            seller_panel(st,load,plot,style,download,note,money,number,metrics)
        elif page=='Model Performance':
            header('08 / Model governance','Temporal model evaluation','Compare only models with the same target and evaluation population')
            task=st.radio('Research task',['Delivery risk','Repeat purchase','Customer GMV','Seller activation'],horizontal=True)
            if task=='Delivery risk':
                d=load('logistics_risk_summary',['split','model','monthly_weighted_ap','roc_auc','brier','lift10'])
                z=d[d.split.eq('holdout')]; metric='roc_auc'
                meta=json.loads((REPORTS/'logistics_risk_design.json').read_text())
                st.caption('Development-selected model: '+str(meta['selected_model']))
            elif task=='Repeat purchase':
                d=load('customer_prediction_summary',['split','model','monthly_weighted_ap','roc_auc','brier_score','top10_lift'])
                z=d[d.split.eq('holdout')]; metric='roc_auc'
            elif task=='Customer GMV':
                d=load('customer_value_comparison',['split','model','rmse_brl','mae_brl','aggregate_bias_pct'])
                z=d[d.split.eq('holdout')];metric='rmse_brl'
            else:
                d=load('walk_forward_model_comparison',['horizon','model','mean_roc_auc','brier_score','folds'])
                horizon=st.selectbox('Horizon (days)',sorted(d.horizon.unique().tolist()))
                z=d[d.horizon.eq(horizon)];metric='mean_roc_auc'
            plot(style(px.bar(z,x='model',y=metric,color_discrete_sequence=[BLUE])))
            st.dataframe(z,hide_index=True,width='stretch')
            if task=='Delivery risk':
                st.subheader('Holdout calibration')
                c=load('logistics_risk_calibration_bins',['split','model','mean_probability','observed_rate','orders'])
                c=c[c.split.eq('holdout')&c.model.eq(meta['selected_model'])].sort_values('mean_probability')
                if not c.empty:
                    u=max(c.mean_probability.max(),c.observed_rate.max())
                    fig=px.scatter(c,x='mean_probability',y='observed_rate',size='orders',color_discrete_sequence=[TEAL]);fig.add_scatter(x=[0,u],y=[0,u],mode='lines',name='Ideal',line=dict(dash='dash',color=AMBER));plot(style(fig))
            download(z,'model_evaluation_'+task.lower().replace(' ','_'))
            note('Research only. Holdout metrics do not authorize production deployment; no ranking across different prediction tasks.')
        elif page=='Data Quality':
            header('09 / Data governance','Data quality & coverage','Saved audit evidence • no live test execution')
            a=load('logistics_coverage_audit',['all_orders','scope_orders','outside_scope_orders','single_seller_scope_orders','multi_seller_scope_orders'])
            st.dataframe(a.T.rename(columns={0:'Value'}),width='stretch')
            st.subheader('Order status coverage')
            d=load('logistics_status_coverage',['order_status','orders','due','due_without_valid_delivery'])
            plot(style(px.bar(d.sort_values('orders'),x='orders',y='order_status',orientation='h',color_discrete_sequence=[TEAL])))
            st.dataframe(d,hide_index=True,width='stretch')
            st.subheader('Source audit snapshots')
            for filename in ['14_final_quality_checks.csv','15_financial_reconciliation.csv','marketing_audit.json']:
                path=REPORTS/filename
                if path.is_file():
                    with st.expander(filename):
                        if path.suffix=='.csv': st.dataframe(pd.read_csv(path),hide_index=True,width='stretch')
                        else: st.json(json.loads(path.read_text()))
                else: st.caption(filename+' — not present in reports; not scored as pass.')
            note('This page shows stored evidence, not a current health check. Run the project test suite separately.')
    except (FileNotFoundError,ValueError,KeyError,TypeError) as e:
        st.error(f'Report unavailable or incompatible: {e}')
        st.caption('Run the corresponding MarketPulse analysis module and check the reports folder. No demo numbers are substituted.')
    st.divider();st.caption('MarketPulse / v0.7 • Historical research prototype • Not production approved')


if __name__=='__main__':
    main()
