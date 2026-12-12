# MarketPulse | Business case

## Decision context

A marketplace has limited commercial and operational resources. Management needs to decide whether to prioritize acquisition, seller activation, retention or delivery support. The project explores historical patterns and tests conditional resource-allocation strategies rather than claiming real-world intervention results.

## 1. Acquisition and seller growth

The marketing dataset contains 8,000 qualified leads and 842 observed deals. Within a fixed 90-day horizon, 691 leads converted (8.6375%). Paid search generated 150 conversions from 1,586 leads (9.46%); organic search generated 217 from 2,296 (9.45%). Unknown-origin leads are a separate category, not a directly actionable advertising channel.

**Decision:** measure cost per acquired and activated seller and test incremental acquisition economics before reallocating marketing spend. Unknown origin should be investigated as a data-quality issue.

**Limitations:** no reliable channel spend, randomized assignment or counterfactual effect. Seller activation and GMV forecasts remain exploratory; temporal validation and feature availability constrain readiness.

## 2. Customer retention

The eligible historical customer population is 93,358, with 2,015 observed repeat customers purchasing on a later day (2.16%). The fixed-horizon repeat prediction holdout included 12,745 customers and 114 events. Logistic regression achieved pooled ROC-AUC about 0.531, with top-decile lift about 1.84.

The retrospective RFM segments describe observed behavior. They are not estimated treatment-response groups. Cohort comparisons and survival estimates must account for follow-up duration and right censoring.

**Decision:** start with a controlled retention pilot and measure incremental margin, not just repeat purchase rate. Prefer a simple baseline where model improvements are insufficient.

A campaign's illustrative expected incremental margin is `N * (delta_p * order_value * contribution_rate - contact_cost)`. The uplift `delta_p` is an assumption until measured in an experiment.

## 3. Logistics and customer experience

Of 99,421 orders in the observation scope, 96,411 have evaluable delivered-order SLA; 6,475 are late and 89,936 are on time. Thus the delivered-order late rate is 6.72%. The broader outcome of lacking confirmed timely delivery among orders with elapsed promises is distinct (approximately 9.69%).

The median observed delivery duration is 10.21 days. Interstate shipments have higher observed mean delivery time (15.18 versus 7.96 days) and late rates (8.07% versus 4.52%). Rio de Janeiro's observed rate is 12.02%, compared with 4.45% for São Paulo. These comparisons describe historical composition and are not estimates of geographic causal effects.

Adjusted regression associates late deliveries with about 2.00 fewer rating points (95% CI approximately -2.05 to -1.95) and about 52.96 percentage points higher probability of a low rating. Review availability may differ between late and timely deliveries.

**Decision:** investigate operational bottlenecks in high-risk flows and design an experiment to evaluate proactive delivery support. Do not equate correlations with the effect of speeding up delivery.

## 4. Risk models and economic decision support

For the unconfirmed-on-time delivery target, the May–June 2018 holdout contained 13,013 orders and 708 events (5.44%). Logistic regression reached pooled ROC-AUC 0.7177, month-weighted average precision about 0.103 and lift at 10% about 2.57. The risk model uses a small set of purchase-time proxy features; historical promise version availability is not fully proven.

A scenario for proactive logistics support uses:
- BRL 1 cost per inspected order;
- BRL 50 economic benefit per prevented problem;
- 15% assumed prevention effectiveness;
- BRL 500 monthly budget.

The retrospective scenario comparison across two test months is:

| Policy | Inspected orders | Problems in selected group | Modeled incremental result (BRL) |
| --- | ---: | ---: | ---: |
| No action | 0 | 0 | 0 |
| Positive expected value | 612 | 117 | +265.50 |
| Full risk-ranked allocation | 1,000 | 140 | +50.00 |
| Full random allocation (expectation) | 1,000 | 52.78 | -604.18 |

With cost `c`, expected preventability `q`, benefit `L`, and forecast risk `p`, the per-order expected incremental value is `p*q*L-c`. The retrospective evaluation applies assumed effects to historical observed outcomes; it does not observe prevented problems. Under adverse assumptions, the positive-EV strategy can be loss-making.

**Decision:** use the no-action comparator and sensitivity analysis; do not treat the full budget as a spending target. Validate intervention effectiveness, capacity and real costs in a controlled pilot.

The seller allocation research separately considers scenario parameters, constrained optimization, Monte Carlo uncertainty, CVaR, minimax regret and Pareto trade-offs. These are decision frameworks, not realized financial returns.

## 5. Executive priorities

1. Reconcile commercial and operational denominators before reporting.
2. Investigate delivery bottlenecks and evaluate a limited randomized support pilot.
3. Improve acquisition attribution and collect actual channel costs.
4. Test retention offers using incremental contribution margin and a control group.
5. Keep uncertain activation, GMV and repeat prediction models in research status until validation supports use.

## Measurement notes

Matched merchandise GMV is BRL 13,208,504.49 across 96,411 financial orders in the exported logistics scope, giving a matched average merchandise order value of BRL 137.00. RFM uses its own eligible customer and order scope, so its aggregated GMV should not be directly substituted for this measure.

These findings are drawn from local historical project results. The study is independent and is not an implemented intervention or commissioned commercial engagement.
