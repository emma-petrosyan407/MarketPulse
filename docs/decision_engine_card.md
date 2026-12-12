# MarketPulse | Decision Engine Card

**Version:** 1.0

**Status:** Research and scenario planning only.

**Production approval:** Not granted.

**Currency:** BRL.

## 1. Executive Summary

Under the current configuration, no additional seller support maximizes financial contribution in all three deterministic scenarios.

| scenario | supported_sellers | spending_brl | net_contribution_brl |
| --- | --- | --- | --- |
| conservative | 0.0000 | 0.0000 | 0.0000 |
| base | 0.0000 | 0.0000 | 0.0000 |
| optimistic | 0.0000 | 0.0000 | 0.0000 |

## 2. Business Objective

Allocate limited marketplace resources between seller support, seller acquisition and regional market research. These are separate decisions with distinct economic assumptions.

## 3. Historical Data

Sources: Olist E-Commerce, Olist Marketing Funnel and IBGE regional economic statistics.

Seller support is based on historical group statistics over a 60-day post-deal horizon.

| group | historical_sellers | historical_active | activation_rate | smoothed_activation | smoothed_conditional_gmv | scenario_base_gmv | largest_seller_share_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| direct_traffic | 53 | 17 | 0.3208 | 0.3075 | 408.3709 | 125.5853 | 17.0756 |
| organic_search | 226 | 55 | 0.2434 | 0.2457 | 813.9765 | 200.0182 | 25.7068 |
| paid_search | 161 | 53 | 0.3292 | 0.3229 | 722.0190 | 233.1583 | 21.4338 |
| pooled_small_channels | 26 | 4 | 0.1538 | 0.2054 | 712.1132 | 146.2853 | 90.3118 |
| referral | 20 | 5 | 0.2500 | 0.2612 | 778.6917 | 203.4238 | 51.5329 |
| social | 63 | 17 | 0.2698 | 0.2705 | 477.5720 | 129.1718 | 31.2507 |
| unknown | 174 | 46 | 0.2644 | 0.2652 | 881.3415 | 233.7350 | 49.5230 |

## 4. Scenario Assumptions

Support costs, intervention effects, budgets and contribution rates are illustrative inputs, not observed financial or experimental data.

```json
{
  "currency": "BRL",
  "horizon_days": 60,
  "budget_brl": 1500.0,
  "manager_capacity": 50,
  "net_contribution_rate": 0.15,
  "scenarios": {
    "conservative": {
      "activation_delta": 0.0,
      "conditional_gmv_growth": 0.0
    },
    "base": {
      "activation_delta": 0.03,
      "conditional_gmv_growth": 0.05
    },
    "optimistic": {
      "activation_delta": 0.06,
      "conditional_gmv_growth": 0.1
    }
  },
  "groups": {
    "direct_traffic": {
      "support_cost_brl": 15.0,
      "eligible_sellers": 53
    },
    "organic_search": {
      "support_cost_brl": 15.0,
      "eligible_sellers": 226
    },
    "paid_search": {
      "support_cost_brl": 15.0,
      "eligible_sellers": 161
    },
    "pooled_small_channels": {
      "support_cost_brl": 15.0,
      "eligible_sellers": 26
    },
    "referral": {
      "support_cost_brl": 15.0,
      "eligible_sellers": 20
    },
    "social": {
      "support_cost_brl": 15.0,
      "eligible_sellers": 63
    },
    "unknown": {
      "support_cost_brl": 15.0,
      "eligible_sellers": 174
    }
  }
}
```

The cost-5 experiment changes support cost to 5 BRL per seller without altering the original configuration file.

## 5. Mathematical Framework

Expected GMV is decomposed into activation probability and conditional positive GMV.

Incremental contribution equals incremental GMV multiplied by the assumed contribution rate minus intervention costs.

Decision variables are bounded by budget, manager capacity and group availability. The zero-spending allocation is feasible.

## 6. Deterministic Strategy Benchmark

| variant | strategy | supported_sellers | spending_brl | incremental_gmv_brl | net_contribution_brl |
| --- | --- | --- | --- | --- | --- |
| original_config | no_support | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| original_config | equal_allocation | 50.0000 | 750.0000 | 1521.2209 | -521.8169 |
| original_config | proportional_allocation | 50.0000 | 750.0000 | 1703.7972 | -494.4304 |
| original_config | activation_priority | 50.0000 | 750.0000 | 1339.0628 | -549.1406 |
| original_config | gmv_priority | 50.0000 | 750.0000 | 1972.4504 | -454.1324 |
| original_config | financial_priority | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| original_config | lp_gmv | 50.0000 | 750.0000 | 1972.4504 | -454.1324 |
| original_config | milp_gmv | 50.0000 | 750.0000 | 1972.4504 | -454.1324 |
| original_config | lp_contribution | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| original_config | milp_contribution | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| illustrative_cost_5 | no_support | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| illustrative_cost_5 | equal_allocation | 50.0000 | 250.0000 | 1521.2209 | -21.8169 |
| illustrative_cost_5 | proportional_allocation | 50.0000 | 250.0000 | 1703.7972 | 5.5696 |
| illustrative_cost_5 | activation_priority | 50.0000 | 250.0000 | 1339.0628 | -49.1406 |
| illustrative_cost_5 | gmv_priority | 50.0000 | 250.0000 | 1972.4504 | 45.8676 |
| illustrative_cost_5 | financial_priority | 50.0000 | 250.0000 | 1972.4504 | 45.8676 |
| illustrative_cost_5 | lp_gmv | 50.0000 | 250.0000 | 1972.4504 | 45.8676 |
| illustrative_cost_5 | milp_gmv | 50.0000 | 250.0000 | 1972.4504 | 45.8676 |
| illustrative_cost_5 | lp_contribution | 50.0000 | 250.0000 | 1972.4504 | 45.8676 |
| illustrative_cost_5 | milp_contribution | 50.0000 | 250.0000 | 1972.4504 | 45.8676 |

LP solutions provide theoretical upper bounds. Integer solutions represent feasible seller counts.

## 7. Monte Carlo Risk Analysis

| variant | strategy | supported_sellers | expected_net_brl | probability_of_loss_pct | net_p5_brl | cvar_95_loss_brl |
| --- | --- | --- | --- | --- | --- | --- |
| original_config | activation_priority | 50.0000 | -548.4503 | 100.0000 | -692.9752 | 711.3023 |
| original_config | equal_allocation | 50.0000 | -521.1861 | 100.0000 | -685.7822 | 706.4500 |
| original_config | financial_priority | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| original_config | gmv_priority | 50.0000 | -455.0465 | 97.2700 | -683.8086 | 706.2632 |
| original_config | lp_contribution | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| original_config | lp_gmv | 50.0000 | -455.0465 | 97.2700 | -683.8086 | 706.2632 |
| original_config | milp_contribution | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| original_config | milp_gmv | 50.0000 | -455.0465 | 97.2700 | -683.8086 | 706.2632 |
| original_config | no_support | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| original_config | proportional_allocation | 50.0000 | -493.6856 | 99.9200 | -678.5569 | 702.1690 |
| illustrative_cost_5 | activation_priority | 50.0000 | -48.4503 | 70.7600 | -192.9752 | 211.3023 |
| illustrative_cost_5 | equal_allocation | 50.0000 | -21.1861 | 60.3000 | -185.7822 | 206.4500 |
| illustrative_cost_5 | financial_priority | 50.0000 | 44.9535 | 49.4300 | -183.8086 | 206.2632 |
| illustrative_cost_5 | gmv_priority | 50.0000 | 44.9535 | 49.4300 | -183.8086 | 206.2632 |
| illustrative_cost_5 | lp_contribution | 50.0000 | 44.9535 | 49.4300 | -183.8086 | 206.2632 |
| illustrative_cost_5 | lp_gmv | 50.0000 | 44.9535 | 49.4300 | -183.8086 | 206.2632 |
| illustrative_cost_5 | milp_contribution | 50.0000 | 44.9535 | 49.4300 | -183.8086 | 206.2632 |
| illustrative_cost_5 | milp_gmv | 50.0000 | 44.9535 | 49.4300 | -183.8086 | 206.2632 |
| illustrative_cost_5 | no_support | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| illustrative_cost_5 | proportional_allocation | 50.0000 | 6.3144 | 51.5600 | -178.5569 | 202.1690 |

Simulations per strategy: 10000.

Historical uncertainty is represented by within-group seller bootstrap. Intervention effects follow illustrative triangular distributions with shared scenario severity.

Reported loss probabilities are conditional scenario frequencies, not calibrated predictions of actual business losses.

## 8. Robust Optimization

Methods: Expected Value, Maximin, Minimax Regret and Mean-CVaR.

| variant | strategy | supported_sellers | expected_net_brl | probability_of_loss_pct | net_p5_brl | cvar_95_loss_brl | worst_scenario_net_brl | max_regret_brl |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| original_config | no_support | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| original_config | base_gmv | 50 | -455.0465 | 97.2700 | -683.8086 | 706.2632 | -750.0000 | 750.0000 |
| original_config | base_contribution | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| original_config | expected_value | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| original_config | maximin | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| original_config | minimax_regret | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| original_config | mean_cvar_025 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| original_config | mean_cvar_100 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| illustrative_cost_5 | no_support | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 361.5653 |
| illustrative_cost_5 | base_gmv | 50 | 44.9535 | 49.4300 | -183.8086 | 206.2632 | -250.0000 | 250.0000 |
| illustrative_cost_5 | base_contribution | 50 | 44.9535 | 49.4300 | -183.8086 | 206.2632 | -250.0000 | 250.0000 |
| illustrative_cost_5 | expected_value | 50 | 44.9535 | 49.4300 | -183.8086 | 206.2632 | -250.0000 | 250.0000 |
| illustrative_cost_5 | maximin | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 361.5653 |
| illustrative_cost_5 | minimax_regret | 30 | 26.9721 | 49.4300 | -110.2851 | 123.7579 | -150.0000 | 150.0000 |
| illustrative_cost_5 | mean_cvar_025 | 50 | 44.9535 | 49.4300 | -183.8086 | 206.2632 | -250.0000 | 250.0000 |
| illustrative_cost_5 | mean_cvar_100 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 361.5653 |

Optimization draws: 500.

Evaluation draws: 10000.

Separate random draws reduce simulation-specific overfitting but do not provide independent empirical validation.

![Risk-return comparison](../reports/figures/decision_risk_return.png)

## 9. Multi-Objective Optimization

The epsilon-constraint method approximates the integer Pareto frontier between GMV growth and financial contribution.

| variant | efficient_points | max_extra_gmv | min_net | max_net |
| --- | --- | --- | --- | --- |
| illustrative_cost_5 | 1 | 1972.4504 | 45.8676 | 45.8676 |
| original_config | 41 | 1972.4504 | -454.1324 | 0.0000 |

![Pareto frontier](../reports/figures/allocation_pareto_frontier.png)

## 10. Break-Even and Sensitivity Analysis

| scenario | best_break_even_cost |
| --- | --- |
| base | 5.9174 |
| conservative | 0.0000 |
| optimistic | 12.2313 |

Optimal net contribution in BRL by support cost and intervention-effect multiplier:

| support_cost_brl | 0.0 | 0.5 | 1.0 | 1.5 | 2.0 |
| --- | --- | --- | --- | --- | --- |
| 0.0000 | 0.0000 | 145.4550 | 295.8676 | 451.2377 | 611.5653 |
| 2.5000 | 0.0000 | 20.4550 | 170.8676 | 326.2377 | 486.5653 |
| 5.0000 | 0.0000 | 0.0000 | 45.8676 | 201.2377 | 361.5653 |
| 7.5000 | 0.0000 | 0.0000 | 0.0000 | 76.2377 | 236.5653 |
| 10.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 111.5653 |
| 15.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 20.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

![Break-even support cost](../reports/figures/decision_break_even.png)

![Sensitivity heatmap](../reports/figures/allocation_sensitivity_heatmap.png)

## 11. Seller Acquisition Economics

| channel | historical_leads | closed_deals_60d | missing_commercial_outcomes | gmv_per_lead_brl | break_even_cpl_brl | optimization_eligible |
| --- | --- | --- | --- | --- | --- | --- |
| direct_traffic | 318 | 43 | 0 | 8.3948 | 1.2592 | True |
| display | 71 | 4 | 0 | 0.0000 | 0.0000 | False |
| email | 284 | 10 | 0 | 0.6880 | 0.1032 | True |
| organic_search | 1491 | 175 | 0 | N/A | N/A | False |
| other | 104 | 4 | 0 | 23.6989 | 3.5548 | False |
| other_publicities | 32 | 3 | 0 | 0.0000 | 0.0000 | False |
| paid_search | 989 | 118 | 0 | 33.7677 | 5.0652 | True |
| referral | 172 | 15 | 0 | 7.9212 | 1.1882 | True |
| social | 869 | 43 | 0 | 3.8463 | 0.5769 | True |
| unknown | 751 | 134 | 0 | 53.2991 | 7.9949 | True |

| cpl_brl | scenario | gmv_yield_multiplier | acquired_leads | spending_brl | unused_budget_brl | expected_deals_at_historical_rate | associated_gmv_brl | net_contribution_brl | no_acquisition_benchmark_brl |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2.0000 | conservative | 0.7500 | 150 | 300.0000 | 200.0000 | 26.7643 | 5996.1511 | 599.4227 | 0.0000 |
| 2.0000 | base | 1.0000 | 150 | 300.0000 | 200.0000 | 26.7643 | 7994.8682 | 899.2302 | 0.0000 |
| 2.0000 | optimistic | 1.2500 | 150 | 300.0000 | 200.0000 | 26.7643 | 9993.5852 | 1199.0378 | 0.0000 |
| 5.0000 | conservative | 0.7500 | 100 | 500.0000 | 0.0000 | 17.8429 | 3997.4341 | 99.6151 | 0.0000 |
| 5.0000 | base | 1.0000 | 100 | 500.0000 | 0.0000 | 17.8429 | 5329.9121 | 299.4868 | 0.0000 |
| 5.0000 | optimistic | 1.2500 | 100 | 500.0000 | 0.0000 | 17.8429 | 6662.3901 | 499.3585 | 0.0000 |
| 10.0000 | conservative | 0.7500 | 0 | 0.0000 | 500.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 10.0000 | base | 1.0000 | 0 | 0.0000 | 500.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 10.0000 | optimistic | 1.2500 | 0 | 0.0000 | 500.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

Acquisition scenarios combine a 60-day deal-closing window and a 60-day commercial window after closing. Incomplete outcomes are not treated as zero GMV for eligible channels.

Historical commercial yield is not a causal estimate of incremental marketplace GMV.

## 12. Regional Research Priorities

| state | opportunity_score | research_priority | source_report | source_metric |
| --- | --- | --- | --- | --- |
| RJ | 64.6154 | 1 | regional_opportunity_ranking.csv | opportunity_index |
| MS | 63.8462 | 2 | regional_opportunity_ranking.csv | opportunity_index |
| PA | 60.7692 | 3 | regional_opportunity_ranking.csv | opportunity_index |
| RS | 60.7692 | 4 | regional_opportunity_ranking.csv | opportunity_index |
| SP | 59.2308 | 5 | regional_opportunity_ranking.csv | opportunity_index |
| MT | 58.4615 | 6 | regional_opportunity_ranking.csv | opportunity_index |
| DF | 58.4615 | 7 | regional_opportunity_ranking.csv | opportunity_index |
| GO | 56.9231 | 8 | regional_opportunity_ranking.csv | opportunity_index |
| SC | 54.6154 | 9 | regional_opportunity_ranking.csv | opportunity_index |
| PE | 53.8462 | 10 | regional_opportunity_ranking.csv | opportunity_index |

| research_budget_brl | research_capacity | state | research_priority | research_cost_brl | decision |
| --- | --- | --- | --- | --- | --- |
| 300.0000 | 3 | RJ | 1 | 100.0000 | market_research_only |
| 300.0000 | 3 | MS | 2 | 100.0000 | market_research_only |
| 300.0000 | 3 | PA | 3 | 100.0000 | market_research_only |
| 300.0000 | 5 | RJ | 1 | 100.0000 | market_research_only |
| 300.0000 | 5 | MS | 2 | 100.0000 | market_research_only |
| 300.0000 | 5 | PA | 3 | 100.0000 | market_research_only |
| 500.0000 | 3 | RJ | 1 | 100.0000 | market_research_only |
| 500.0000 | 3 | MS | 2 | 100.0000 | market_research_only |
| 500.0000 | 3 | PA | 3 | 100.0000 | market_research_only |
| 500.0000 | 5 | RJ | 1 | 100.0000 | market_research_only |
| 500.0000 | 5 | MS | 2 | 100.0000 | market_research_only |
| 500.0000 | 5 | PA | 3 | 100.0000 | market_research_only |
| 500.0000 | 5 | RS | 4 | 100.0000 | market_research_only |
| 500.0000 | 5 | SP | 5 | 100.0000 | market_research_only |

The regional index prioritizes market research. It does not estimate regional investment returns. Its source metric, weights and stability must be reviewed before operational use.

## 13. Automated Verification

The test suite checks mathematical examples, resource constraints, edge cases, reproducibility and consistency of generated reports.

```text
......................................                                   [100%]
38 passed in 0.79s
```

Passing tests does not establish causal validity or commercial effectiveness.

## 14. Limitations

- No observed intervention costs or causal effects.
- Limited historical commercial coverage.
- Individual seller forecasts are not approved.
- Constant marginal returns and no interactions.
- Simplified group availability constraints.
- Strong assumed dependence between effects.
- No individual future-sales outcome simulation.
- Fixed costs and contribution rates in Monte Carlo.
- Potential temporal and channel selection bias.
- Regional ranking is a heuristic research tool.
- GMV must not be interpreted as platform profit.

## 15. Business Recommendations

Keep no support as a mandatory benchmark.

Evaluate financial contribution separately from GMV growth.

Measure actual support costs and acquisition costs before committing operating budgets.

Use controlled pilot experiments to estimate incremental activation and GMV effects.

Review downside risk and regret alongside expected contribution.

Use regional scores to prioritize investigation, not to justify capital commitments.

Avoid operational seller-level allocation until predictive and causal evidence is available.

## 16. Reproducibility

After preparing the upstream commercial dataset and regional opportunity reports, run:

```bash
python -m src.decision_parameters
python -m src.resource_allocation
python -m src.allocation_risk
python -m src.robust_allocation
python -m src.allocation_sensitivity
python -m src.growth_strategy
python -m pytest tests/test_decision_engine.py -q
python -m src.decision_engine_card
```

Python: 3.14.7

NumPy: 2.5.5

Pandas: 3.1.2

SciPy: 1.18.1

Matplotlib: 3.11.2

Pytest: 9.2.0
