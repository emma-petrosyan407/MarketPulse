"""Aggregate-only economic panels for MarketPulse. No database writes.
The live allocation is a uniform-cost, integer, single-scenario optimizer;
robust / Monte Carlo results are read from saved research reports.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

REGIONAL = ['state','state_name','year','population','gdp_per_capita_brl','demand_gmv','supply_gmv','gmv_per_capita','sellers_per_100k','orders']
OPPORTUNITY = ['state','state_name','opportunity_index','rank','best_rank','worst_rank','top_5_frequency','scenario']
PARAMETERS = ['scenario','group','horizon_days','eligible_sellers','support_cost_brl','incremental_gmv_brl','net_contribution_rate']
RISK = ['variant','strategy','supported_sellers','spending_brl','expected_net_brl','probability_of_loss_pct','cvar_95_loss_brl','simulations']
ROBUST = ['variant','strategy','supported_sellers','spending_brl','worst_scenario_net_brl','max_regret_brl','expected_net_brl','cvar_95_loss_brl']
PARETO = ['variant','point_id','supported_sellers','spending_brl','incremental_gmv_brl','net_contribution_brl','pareto_efficient']
TEAL='#168F83'; BLUE='#5279D6'; AMBER='#C47A36'


def allocate_uniform(frame, budget, capacity, cost, margin, multiplier=1.):
    """Maximize sum of scenario contribution minus cost; optional integer support.
    All sellers within a group share value and cost. No group minimums.
    Greedy descending unit net is exact for these uniform resource constraints.
    Zero-gain ties choose no support. No realized intervention effect is assumed.
    """
    if not all(np.isfinite([budget,capacity,cost,margin,multiplier])) or budget<0 or capacity<0 or cost<=0 or not 0<=margin<=1 or multiplier<0 or int(capacity)!=capacity:
        raise ValueError('Invalid allocation assumptions')
    d=frame[['group','eligible_sellers','incremental_gmv_brl']].copy()
    if d.empty or d.group.isna().any() or d.group.duplicated().any(): raise ValueError('Expected unique nonempty support groups')
    for c in ['eligible_sellers','incremental_gmv_brl']: d[c]=pd.to_numeric(d[c],errors='raise')
    if not np.isfinite(d[['eligible_sellers','incremental_gmv_brl']].to_numpy()).all() or (d.eligible_sellers<0).any() or (d.eligible_sellers%1!=0).any(): raise ValueError('Invalid group parameters')
    d['scenario_gmv_per_seller_brl']=d.incremental_gmv_brl*multiplier
    d['net_per_seller_brl']=d.scenario_gmv_per_seller_brl*margin-cost
    d=d.sort_values(['net_per_seller_brl','group'],ascending=[False,True]).reset_index(drop=True)
    # Decimal division avoids losing a contact to binary float rounding.
    from decimal import Decimal
    limit=min(int(capacity),int(Decimal(str(budget))//Decimal(str(cost))))
    counts=[]
    for row in d.itertuples():
        n=min(limit,int(row.eligible_sellers)) if row.net_per_seller_brl>0 else 0
        counts.append(n);limit-=n
    d['supported_sellers']=counts
    d['spending_brl']=d.supported_sellers*cost
    d['scenario_incremental_gmv_brl']=d.supported_sellers*d.scenario_gmv_per_seller_brl
    d['net_contribution_brl']=d.scenario_incremental_gmv_brl*margin-d.spending_brl
    if d.spending_brl.sum()>budget+1e-7 or d.supported_sellers.sum()>capacity or d.net_contribution_brl.sum()<-1e-7: raise ValueError('Allocation constraints failed')
    return d


def regional_panel(st,load,plot,style,download,note):
    st.divider();st.subheader('Regional economy · 2017')
    st.caption('Separate full-year Olist / IBGE study. Independent of full-history logistics filters above. Nominal BRL; ecological associations, not causal effects.')
    d=load('regional_performance_2017',REGIONAL)
    if d.state.duplicated().any() or not pd.to_numeric(d.year).eq(2017).all(): raise ValueError('Expected unique 2017 state rows')
    selected=st.multiselect('Economic study states',sorted(d.state.unique().tolist()),default=sorted(d.state.unique().tolist()),key='econ_states')
    z=d[d.state.isin(selected)]
    if z.empty: st.info('Select economic study states.');return
    metric=st.radio('Economic comparison',['GMV per capita','GDP per capita','Sellers per 100k'],horizontal=True,key='econ_metric')
    y={'GMV per capita':'gmv_per_capita','GDP per capita':'gdp_per_capita_brl','Sellers per 100k':'sellers_per_100k'}[metric]
    a,b=st.columns(2)
    with a:
        plot(style(px.bar(z.sort_values(y),x=y,y='state',orientation='h',hover_name='state_name',color_discrete_sequence=[TEAL],labels={y:metric,'state':'State'}),570))
    with b:
        plot(style(px.scatter(z,x='gdp_per_capita_brl',y='gmv_per_capita',hover_name='state_name',text='state',color_discrete_sequence=[BLUE],labels={'gdp_per_capita_brl':'GDP per capita (BRL)','gmv_per_capita':'Marketplace GMV per capita (BRL)'}),570))
    st.dataframe(z[REGIONAL],hide_index=True,width='stretch');download(z,'regional_economic_selected')
    st.subheader('Opportunity screening · research index')
    r=load('regional_opportunity_ranking',OPPORTUNITY)
    scenario=st.selectbox('Opportunity ranking scenario',sorted(r.scenario.dropna().unique().tolist()),key='opp_scenario')
    r=r[r.scenario.eq(scenario)&r.state.isin(selected)].sort_values('rank')
    if r.empty: st.info('No ranking rows for selected states.');return
    plot(style(px.bar(r.sort_values('opportunity_index'),x='opportunity_index',y='state',orientation='h',hover_name='state_name',color_discrete_sequence=[TEAL],labels={'opportunity_index':'Research index','state':'State'}),570))
    st.dataframe(r[OPPORTUNITY],hide_index=True,width='stretch');download(r,'regional_opportunity_selected')
    note('Opportunity index is a weighted research screen, not forecast ROI or a causal investment recommendation. Rank is preserved from the saved report, not recalculated after filtering.')


def seller_panel(st,load,plot,style,download,note,money,number,metrics):
    st.divider();st.subheader('Seller support · live scenario allocation')
    st.caption('Uniform cost per seller; integer optional allocation. Assumed incremental GMV comes from the saved research scenarios, not measured treatment effects.')
    p=load('decision_scenario_parameters',PARAMETERS)
    scenario=st.selectbox('Seller support scenario',sorted(p.scenario.dropna().unique().tolist()),key='seller_scenario')
    p=p[p.scenario.eq(scenario)].copy()
    hs=sorted(p.horizon_days.unique().tolist())
    h=st.selectbox('Support horizon (days)',hs,key='seller_horizon')
    p=p[p.horizon_days.eq(h)].copy()
    costs=pd.to_numeric(p.support_cost_brl);rates=pd.to_numeric(p.net_contribution_rate)
    c0=float(costs.iloc[0]);m0=float(rates.iloc[0])
    if not np.isfinite(c0) or c0<0 or not 0<=m0<=1: raise ValueError('Invalid saved support assumptions')
    if costs.nunique()>1 or rates.nunique()>1: st.caption('Saved group-specific assumptions differ; this simulator explicitly replaces them with uniform inputs.')
    a,b,c=st.columns(3)
    with a:
        budget=st.number_input('Seller support budget (BRL)',0.,1000000.,1500.,100.,key='seller_budget')
        cap=st.number_input('Seller capacity',0,100000,50,1,key='seller_capacity')
    with b:
        cost=st.number_input('Uniform support cost (BRL)',min_value=.01,max_value=max(10000.,c0),value=max(.01,c0),step=.5,key='seller_cost')
        margin=st.slider('Net contribution rate (%)',0.,100.,100*m0,1.,key='seller_margin')
    with c:
        effect=st.slider('Incremental GMV multiplier',0.,2.,1.,.05,key='seller_effect')
    d=allocate_uniform(p,budget,cap,cost,margin/100,effect)
    metrics([('Supported sellers',number(d.supported_sellers.sum())),('Budget used',money(d.spending_brl.sum())),('Scenario net',money(d.net_contribution_brl.sum()))])
    fig=px.bar(d,x='group',y='supported_sellers',color_discrete_sequence=[TEAL]);plot(style(fig))
    st.dataframe(d,hide_index=True,width='stretch');download(d.assign(scenario=scenario,horizon_days=h,budget_brl=budget,capacity=cap,cost_brl=cost,margin_rate=margin/100,effect_multiplier=effect),'seller_live_allocation')
    note('This exact greedy optimizer applies only to uniform per-seller cost and capacity, one scenario, and optional integer support. It is not a re-run of the full robust / CVaR engine. No support has zero benefit and zero cost.')
    st.subheader('Saved risk and robust optimization')
    r=load('allocation_risk_summary',RISK);rob=load('robust_allocation_summary',ROBUST);pareto=load('allocation_pareto_frontier',PARETO)
    variants=sorted(set(r.variant.dropna())|set(rob.variant.dropna())|set(pareto.variant.dropna()))
    if not variants: raise ValueError('No saved allocation variant')
    v=st.selectbox('Saved research variant',variants,key='saved_variant')
    r=r[r.variant.eq(v)];rob=rob[rob.variant.eq(v)];p=pareto[pareto.variant.eq(v)]
    if r.empty or rob.empty or p.empty: st.caption('Some saved analyses do not have this variant. Empty panels mean unavailable, not zero.')
    st.caption('Saved results retain original assumptions. The live sliders above do not change these tables or charts.')
    a,b=st.columns(2)
    with a:
        fig=px.scatter(r,x='cvar_95_loss_brl',y='expected_net_brl',hover_name='strategy',color_discrete_sequence=[TEAL],labels={'cvar_95_loss_brl':'CVaR 95% loss (BRL)','expected_net_brl':'Mean scenario net (BRL)'})
        fig.add_hline(y=0,line_dash='dash');plot(style(fig,410))
    with b:
        fig=px.scatter(p,x='incremental_gmv_brl',y='net_contribution_brl',hover_data=['point_id','supported_sellers'],color_discrete_sequence=[BLUE],labels={'incremental_gmv_brl':'Scenario incremental GMV (BRL)','net_contribution_brl':'Scenario net (BRL)'})
        fig.add_hline(y=0,line_dash='dash');plot(style(fig,410))
    st.dataframe(r[RISK],hide_index=True,width='stretch');download(r,'seller_saved_risk')
    st.caption('Robust strategies · worst-case net and maximum regret')
    st.dataframe(rob[ROBUST],hide_index=True,width='stretch');download(rob,'seller_saved_robust')
    download(p,'seller_saved_pareto')
    note('Monte Carlo and robust optimization results are conditional on assumed parameters and distributions. No intervention ROI has been validated.')
