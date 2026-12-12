"""Synthetic and local report contract checks. No writes."""
from itertools import product
import json
import numpy as np
import pandas as pd
from economic_panels import allocate_uniform, REGIONAL, OPPORTUNITY, PARAMETERS, RISK, ROBUST, PARETO
from marketpulse_dashboard import read_report, REPORTS


def main():
    rng=np.random.default_rng(42)
    for _ in range(100):
        d=pd.DataFrame({'group':['a','b','c'],'eligible_sellers':rng.integers(0,5,3),'incremental_gmv_brl':rng.integers(-10,60,3)})
        budget=int(rng.integers(0,20));cap=int(rng.integers(0,10));cost=int(rng.integers(1,5));margin=.2
        actual=allocate_uniform(d,budget,cap,cost,margin)
        best=max(sum(np.array(x)*(d.incremental_gmv_brl*margin-cost)) for x in product(*(range(n+1) for n in d.eligible_sellers)) if sum(x)<=cap and sum(x)*cost<=budget)
        assert np.isclose(actual.net_contribution_brl.sum(),best)
    assert allocate_uniform(pd.DataFrame({'group':['a'],'eligible_sellers':[4],'incremental_gmv_brl':[50]}),.3,4,.1,.5).supported_sellers.sum()==3
    print('PASS: 100 exhaustive small allocations and decimal budget boundary')
    for name,cols in [('regional_performance_2017',REGIONAL),('regional_opportunity_ranking',OPPORTUNITY),('decision_scenario_parameters',PARAMETERS),('allocation_risk_summary',RISK),('robust_allocation_summary',ROBUST),('allocation_pareto_frontier',PARETO)]:
        d=read_report(name,cols);print(f'PASS: {name} ({len(d)} rows)')
        if name=='decision_scenario_parameters':
            for _,z in d.groupby(['scenario','horizon_days']):
                allocate_uniform(z,1500,50,1,.15)
                assert allocate_uniform(z,0,50,1,.15).supported_sellers.sum()==0
    print('ECONOMICS CONTRACT CHECKS COMPLETED')

if __name__=='__main__':main()
