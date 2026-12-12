# MarketPulse | Logistics Intelligence Card

**Status: RESEARCH AND SCENARIO PLANNING ONLY — not production approved.**

Independent portfolio research using historical Brazilian Olist marketplace data. No intervention was executed; no realized savings are claimed.

## 1. Executive findings

- 99,421 orders in scope; 96,411 SLA-eligible orders, including 6,475 late deliveries (6.72%).
- Among orders with a promise due by the cutoff, 9.69% lack confirmed timely delivery. This is a different endpoint, not a confirmed late rate.
- Median delivery: 10.21 days; P90: 23.08 days; matched recorded freight / merchandise GMV: 16.63%.
- Adjusted late-delivery association with mean rating: -2.002 points; low rating: 52.96 percentage points. These are associations, not causal effects.
- Development-selected model: `logistic`. Holdout: 13,013 orders, 708 events, monthly weighted AP 0.10302, pooled ROC-AUC 0.71774, Brier 0.04998, Lift@10% 2.571.

## 2. Data contract and operational KPIs

| metric | value |
| --- | --- |
| population | all_scope_orders |
| orders | 99421 |
| observed_deliveries | 96411 |
| sla_orders | 96411 |
| late_orders | 6475 |
| promised_due_orders | 97377 |
| due_late_orders | 6475 |
| due_without_valid_delivery | 2964 |
| mean_delivery_days | 12.539016 |
| median_delivery_days | 10.213669 |
| p90_delivery_days | 23.075613 |
| mean_signed_delay_days | -11.89886 |
| mean_late_days | 10.483089 |
| approval_to_carrier_n | 95025 |
| mean_approval_to_carrier_days | 2.8493814 |
| carrier_to_delivery_n | 96222 |
| mean_carrier_to_delivery_days | 9.3178746 |
| financial_orders | 96411 |
| matched_gmv_brl | 13208504 |
| matched_freight_brl | 2196667.2 |
| on_time_orders | 89936 |
| late_rate | 0.067160386 |
| sla_coverage | 0.96972471 |
| due_not_confirmed_on_time_rate | 0.096932541 |
| freight_to_gmv_ratio | 0.16630703 |
| late_ci_low | 0.065597614 |
| late_ci_high | 0.06875765 |

### Coverage audit

| metric | value |
| --- | --- |
| all_orders | 99441 |
| scope_orders | 99421 |
| outside_scope_orders | 20 |
| single_seller_scope_orders | 97387 |
| multi_seller_scope_orders | 1278 |
| scope_without_attributable_seller | 2034 |
| scope_without_items | 756 |
| scope_without_summary | 0 |
| scope_multiple_reviews | 547 |
| invalid_or_missing_promise | 0 |
| approval_before_purchase | 0 |
| carrier_before_approval | 1359 |
| carrier_before_purchase | 166 |
| delivery_before_carrier | 23 |
| delivery_before_purchase | 0 |

| order_status | orders | due | due_without_valid_delivery |
| --- | --- | --- | --- |
| approved | 2 | 2 | 2 |
| canceled | 606 | 563 | 563 |
| created | 5 | 5 | 5 |
| delivered | 96478 | 94480 | 67 |
| invoiced | 314 | 314 | 314 |
| processing | 301 | 301 | 301 |
| shipped | 1106 | 1103 | 1103 |
| unavailable | 609 | 609 | 609 |

Monthly actual delivery coverage (not purchase cohorts):

| delivery_month | observed_deliveries |
| --- | --- |
| 2016-10 | 205 |
| 2016-11 | 58 |
| 2016-12 | 4 |
| 2017-01 | 283 |
| 2017-02 | 1351 |
| 2017-03 | 2382 |
| 2017-04 | 1849 |
| 2017-05 | 3751 |
| 2017-06 | 3223 |
| 2017-07 | 3455 |
| 2017-08 | 4302 |
| 2017-09 | 3965 |
| 2017-10 | 4494 |
| 2017-11 | 4670 |
| 2017-12 | 7205 |
| 2018-01 | 6597 |
| 2018-02 | 5850 |
| 2018-03 | 6824 |
| 2018-04 | 7850 |
| 2018-05 | 7111 |
| 2018-06 | 6829 |
| 2018-07 | 5839 |
| 2018-08 | 8314 |

### Route and seller analysis

Only single-seller orders with all seller identifiers present are attributed to a seller or state pair. A state pair is not a shipment path.

| route_type | orders | sla_orders | late_orders | late_rate | late_ci_low | late_ci_high | mean_delivery_days |
| --- | --- | --- | --- | --- | --- | --- | --- |
| interstate | 62378 | 60914 | 4914 | 0.08067111 | 0.078534821 | 0.082860285 | 15.182467 |
| within_state | 35009 | 34222 | 1548 | 0.04523406 | 0.04308284 | 0.047487364 | 7.9604979 |

Seller groups: 3,078; state pairs: 413. Volume filters are descriptive, not statistical guarantees.

## 3. Customer satisfaction and econometrics

Low review means an order-level mean valid rating of 2 or below. Missing reviews are not treated as negative ratings. OLS/LPM models use seller-clustered uncertainty; clustering does not remove seller confounding.

| late | sla_orders | reviewed_orders | mean_review_score | low_review_orders | mean_delay_days | review_coverage | low_review_rate | low_review_ci_lower | low_review_ci_upper | coverage_ci_lower | coverage_ci_upper |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 89936 | 89443 | 4.2905892 | 8257 | -13.510263 | 0.99451832 | 0.092315777 | 0.090436189 | 0.094230382 | 0.9940142 | 0.99498021 |
| 1 | 6475 | 6323 | 2.2732089 | 3940 | 10.483089 | 0.9765251 | 0.62312194 | 0.61110592 | 0.63498844 | 0.972545 | 0.97994011 |

| delay_band | sla_orders | reviewed_orders | mean_review_score | low_review_orders | mean_delay_days | review_coverage | low_review_rate | low_review_ci_lower | low_review_ci_upper | coverage_ci_lower | coverage_ci_upper |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| early_7plus | 76140 | 75744 | 4.3131359 | 6789 | -15.298017 | 0.99479905 | 0.089630862 | 0.087617335 | 0.091686012 | 0.99426258 | 0.99528561 |
| early_1_6 | 12504 | 12419 | 4.1793623 | 1311 | -4.0201536 | 0.99320218 | 0.10556406 | 0.10028121 | 0.11109084 | 0.99160276 | 0.99449864 |
| on_promise_day | 1292 | 1280 | 4.0355469 | 157 | 0 | 0.99071207 | 0.12265625 | 0.10580572 | 0.14176493 | 0.98383576 | 0.99467901 |
| late_1_3 | 1870 | 1852 | 3.2910367 | 596 | 1.8262032 | 0.99037433 | 0.32181425 | 0.3009252 | 0.34344097 | 0.98483542 | 0.99390266 |
| late_4_7 | 1792 | 1738 | 2.108458 | 1173 | 5.516183 | 0.96986607 | 0.67491369 | 0.65252737 | 0.69652851 | 0.96089061 | 0.97683136 |
| late_8_14 | 1461 | 1430 | 1.6643357 | 1148 | 10.582478 | 0.97878166 | 0.8027972 | 0.78137522 | 0.82259671 | 0.97004012 | 0.98501204 |
| late_15plus | 1352 | 1303 | 1.714505 | 1023 | 28.932692 | 0.9637574 | 0.78511128 | 0.76198801 | 0.80655839 | 0.95240902 | 0.97247788 |

| model | orders | seller_clusters | coefficient_display | ci_lower_display | ci_upper_display | display_unit | p_value |
| --- | --- | --- | --- | --- | --- | --- | --- |
| late_route_base | 95136 | 2947 | 0.63577673 | -0.16135609 | 1.4329096 | percentage points | 0.11795564 |
| late_route_promise_adjusted | 95136 | 2947 | 4.2214226 | 3.3563943 | 5.0864509 | percentage points | 2.2059092e-21 |
| review_availability | 95136 | 2947 | -1.7725526 | -2.1433208 | -1.4017845 | percentage points | 1.347719e-20 |
| review_score_adjusted | 94505 | 2943 | -2.0017548 | -2.0507399 | -1.9527696 | score points | 0 |
| low_review_adjusted | 94505 | 2943 | 52.955826 | 51.565109 | 54.346544 | percentage points | 0 |
| review_score_single_review | 93993 | 2941 | -2.0015084 | -2.0504706 | -1.9525462 | score points | 0 |

## 4. Forecast target, validation and model comparison

The forecast target is lack of valid confirmed delivery by the end of the promised calendar day. It includes missing or invalid observations. No final order status, actual delivery, review, or seller/item attributes are used as purchase-time predictors.

Expanding-window monthly refits use matured labels only. Model choice is based on development monthly weighted AP; May–June 2018 are holdout with refits but no reselection.

| split | model | orders | events | event_rate | monthly_weighted_ap | roc_auc | brier | log_loss | lift10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| development | gradient_boosting | 58532 | 6588 | 0.11255382 | 0.15736591 | 0.59555614 | 0.099282563 | 0.35033598 | 1.6280105 |
| development | historical_baseline | 58532 | 6588 | 0.11255382 | 0.11255382 | 0.50288755 | 0.10073203 | 0.35688752 | 1 |
| development | logistic | 58532 | 6588 | 0.11255382 | 0.17926281 | 0.61982916 | 0.09827105 | 0.34464636 | 1.941105 |
| development | segment_baseline | 58532 | 6588 | 0.11255382 | 0.17072847 | 0.59817947 | 0.099025521 | 0.34904275 | 1.8759356 |
| holdout | gradient_boosting | 13013 | 708 | 0.054407131 | 0.084228817 | 0.66067793 | 0.051040462 | 0.20720014 | 1.8644068 |
| holdout | historical_baseline | 13013 | 708 | 0.054407131 | 0.054407131 | 0.6446334 | 0.054191836 | 0.22848597 | 1 |
| holdout | logistic | 13013 | 708 | 0.054407131 | 0.10302082 | 0.71773744 | 0.049982158 | 0.19942454 | 2.5706215 |
| holdout | segment_baseline | 13013 | 708 | 0.054407131 | 0.091363675 | 0.65388811 | 0.052785466 | 0.21799746 | 2.2641867 |

Pooled ROC-AUC can reflect between-month ranking; monthly AP is the selection criterion. Top-decile metrics use fractional tie handling.

| month | split | train_orders | train_events | train_latest_label_ready | test_first_purchase | test_orders | test_events | test_observed_late | test_no_valid_delivery |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2017-07 | development | 11988 | 1041 | 2017-07-01T00:00:00 | 2017-07-01T00:04:15 | 4025 | 262 | 108 | 154 |
| 2017-08 | development | 15310 | 1263 | 2017-08-01T00:00:00 | 2017-08-01T00:02:01 | 4325 | 260 | 122 | 138 |
| 2017-09 | development | 19669 | 1521 | 2017-09-01T00:00:00 | 2017-09-01T00:03:50 | 4278 | 317 | 182 | 135 |
| 2017-10 | development | 24088 | 1809 | 2017-09-30T00:00:00 | 2017-10-01T00:03:33 | 4625 | 339 | 186 | 153 |
| 2017-11 | development | 28227 | 2120 | 2017-11-01T00:00:00 | 2017-11-01T00:12:34 | 7540 | 1160 | 904 | 256 |
| 2017-12 | development | 32925 | 2499 | 2017-12-01T00:00:00 | 2017-12-01T00:01:14 | 5659 | 569 | 410 | 159 |
| 2018-01 | development | 40238 | 3636 | 2017-12-30T00:00:00 | 2018-01-01T02:48:41 | 7223 | 601 | 401 | 200 |
| 2018-02 | development | 45840 | 4154 | 2018-02-01T00:00:00 | 2018-02-01T00:24:55 | 6717 | 1098 | 926 | 172 |
| 2018-03 | development | 52136 | 4699 | 2018-02-27T00:00:00 | 2018-03-01T00:00:00 | 7203 | 1535 | 1327 | 208 |
| 2018-04 | development | 60875 | 6335 | 2018-03-30T00:00:00 | 2018-04-01T00:11:32 | 6937 | 447 | 306 | 141 |
| 2018-05 | holdout | 67619 | 7468 | 2018-05-01T00:00:00 | 2018-05-01T00:02:11 | 6862 | 567 | 442 | 125 |
| 2018-06 | holdout | 75619 | 7980 | 2018-05-31T00:00:00 | 2018-06-01T00:39:55 | 6151 | 141 | 68 | 73 |

## 5. Calibration, uncertainty and explainability

| split | model | orders | events | mean_probability | observed_rate | calibration_bias_pp | ece | brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| holdout | gradient_boosting | 13013 | 708 | 0.071275072 | 0.054407131 | 1.686794 | 0.018553799 | 0.051040462 |
| holdout | historical_baseline | 13013 | 708 | 0.10811991 | 0.054407131 | 5.3712777 | 0.053712777 | 0.054191836 |
| holdout | logistic | 13013 | 708 | 0.072899167 | 0.054407131 | 1.8492035 | 0.01975898 | 0.049982158 |
| holdout | segment_baseline | 13013 | 708 | 0.10077073 | 0.054407131 | 4.6363603 | 0.046363603 | 0.052785466 |

| metric | gain | ci_low | ci_high | draws |
| --- | --- | --- | --- | --- |
| monthly_weighted_ap_gain | 0.048613688 | 0.038775435 | 0.066224727 | 1000 |
| pooled_auc_gain | 0.073104039 | 0.05557044 | 0.09111388 | 1000 |
| brier_gain | 0.0042096787 | 0.003820404 | 0.0045815478 | 1000 |
| fixed_top10_event_rate_gain | 0.085453009 | 0.068063459 | 0.10437753 | 1000 |

| group | mean_ap_drop | sd_ap_drop | mean_brier_increase | repeats |
| --- | --- | --- | --- | --- |
| buyer_state | 0.038124153 | 0.0029638835 | 0.0032538864 | 10 |
| promise_days | 0.033914445 | 0.0013774407 | 0.0029231641 | 10 |
| purchase_hour | 0.00085217942 | 0.00031045504 | 1.8088539e-05 | 10 |
| purchase_weekday | 0.00018964037 | 0.00042169053 | 4.6143112e-06 | 10 |
| purchase_month | 0 | 0 | 0 | 10 |

Bootstrap intervals are conditional on fitted models and observed months; fixed top-decile membership is not reranked in resamples. No holdout recalibration. Permutation importance is predictive, not causal; month is constant within each fold.

## 6. Logistics economics and resource allocation

Illustrative inputs: 1 BRL per contact, 50 BRL per avoided event, 15.0% effective prevention, 500 BRL monthly budget. All are hypothetical.

Expected value = probability × assumed effective prevention × assumed value − contact cost. No-action is a feasible comparator. With uniform costs and benefits, sorting positive expected values solves the cardinality-constrained allocation. Conservative EV uses the lower corner of the stated hypothetical uncertainty rectangle.

| policy | contacts | spend_brl | observed_events_in_group | predicted_net_brl | retrospective_scenario_net_brl | worst_case_predicted_net_brl |
| --- | --- | --- | --- | --- | --- | --- |
| conservative_ev | 0 | 0 | 0 | 0 | 0 | 0 |
| no_action | 0 | 0 | 0 | 0 | 0 | 0 |
| positive_ev | 612 | 612 | 117 | 274.29099 | 265.5 | -390.42725 |
| random_full | 1000 | 1000 | 52.776037 | -460.93155 | -604.17973 | -865.23289 |
| random_matched | 612 | 612 | 43.881873 | -227.58529 | -282.88595 | -515.89632 |
| risk_full | 1000 | 1000 | 140 | 212.19863 | 50 | -696.95034 |

The observed-risk scenario is not realized profit. Monthly batch ranking uses the full month and is not an online policy. Random policy rows are expected fractional assignments.

## 7. Business recommendations and next steps

- Monitor both confirmed-delivered SLA and due-order confirmation coverage. Investigate missing records separately from confirmed late deliveries.
- Investigate regional and seller groups with sufficient volume; do not equate observed association with carrier or seller responsibility.
- Before piloting risk-based triage, verify historical feature availability, prospective calibration, queue capacity and the endpoint definition.
- Randomize eligible orders (or clusters if interference is likely) to intervention/control; measure actual incremental cost, preventable events, satisfaction and net benefit. Pre-specify success criteria, power and analysis before launch.
- Do not use these forecasts for automatic customer or seller penalties or claim realized savings.

## 8. Methodology and limitations from source designs

### `logistics_design.json`

```json
{
  "cutoff_exclusive": "2018-09-01",
  "sla": "Observed valid deliveries only; calendar dates; late if actual > promised",
  "due_metric": "Late observed or no valid observed delivery among orders promised due by cutoff; includes cancellations and missing/invalid observations, not a late-delivery rate",
  "freight": "Recorded freight charged / merchandise GMV on the same financially eligible observed deliveries; not actual carrier cost",
  "flows": "One order once, only single-seller orders with all seller IDs present; unknown state retained; state pair is not shipment path",
  "seller_threshold": 50,
  "route_threshold": 100,
  "intervals": "Nominal Wilson 95% intervals; descriptive, no clustering or multiplicity adjustment",
  "monthly": "Purchase month, not delivery month; recent cohorts may be incomplete; do not interpret trend causally",
  "status": "DESCRIPTIVE ONLY"
}
```

### `logistics_econometric_design.json`

```json
{
  "status": "ASSOCIATIONAL RESEARCH ONLY",
  "observation_cutoff_exclusive": "2018-09-01",
  "unit": "order",
  "review_definition": "Mean of valid 1-5 reviews per order; low if mean <=2; single-valid-review sensitivity.",
  "review_timing": "Final review snapshot; no timing restriction in current view. Reviews may post after observation cutoff; not predictive features.",
  "sla": "Observed valid delivered orders with valid promise; excludes unresolved orders.",
  "adjustment": "Single seller, known origin/destination, positive merchandise GMV, positive item count; order-weighted, customer-state and purchase-month fixed effects; seller-clustered standard errors.",
  "specifications": {
    "base": "interstate + log_gmv + log_items + C(customer_state) + C(purchase_month)",
    "promise_adjusted": "interstate + log_gmv + log_items + C(customer_state) + C(purchase_month) + log_promised_days"
  },
  "limitations": [
    "No causal identification or random assignment",
    "Seller clustering adjusts uncertainty, not seller confounding",
    "Review selection and nonresponse may bias estimates",
    "Promised duration may reflect route and operational policy; conditioning changes estimand",
    "LPM can predict outside [0,1]; used for association only",
    "Descriptive Wilson intervals ignore seller clustering",
    "Nominal 95% intervals and p-values are exploratory, not multiplicity-adjusted",
    "Final basket values and route not certified as available at order creation"
  ]
}
```

### `logistics_risk_design.json`

```json
{
  "status": "RESEARCH ONLY",
  "selected_model": "logistic",
  "selection": "development order-weighted monthly average precision; Brier and name tie breakers",
  "features": [
    "promise_days",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
    "month_sin",
    "month_cos",
    "buyer_state"
  ],
  "cutoff": "2018-09-01",
  "max_promise_days": 60,
  "score_time": "purchase timestamp",
  "target": "no valid delivery timestamp on or before end of promised calendar day",
  "training": "label_ready <= scoring month start; expanding window; monthly refits including matured earlier holdout outcomes, no reselection",
  "limitations": [
    "Retrospective snapshot: promise revisions and event recording times unavailable. Point-in-time availability not proven.",
    "Missing and invalid delivery timestamps are counted as no confirmed timely delivery, not confirmed late.",
    "Late vs unresolved breakdown uses later cutoff information only for retrospective audit, never a feature.",
    "No item or seller attributes used because assignment time is not verified.",
    "Purchase dates and promises use recorded local calendar, no time-zone conversion."
  ],
  "audit": {
    "source_orders": 99441,
    "purchase_scope_orders": 99092,
    "excluded_invalid_or_outside_0_60_day_promise": 195,
    "excluded_immature": 2039,
    "eligible_orders": 96858,
    "outcome_counts": {
      "on_time": 87500,
      "observed_late": 6467,
      "no_valid_delivery_by_cutoff": 2891
    }
  }
}
```

### `logistics_risk_diagnostics.json`

```json
{
  "status": "RESEARCH ONLY",
  "selected_model": "logistic",
  "baseline": "historical_baseline",
  "bootstrap": "paired orders resampled within month; conditional on fitted models; fixed fractional top-decile weights, no policy reranking; no clustering correction or temporal extrapolation",
  "calibration": "fixed probability bins; descriptive Wilson intervals; no recalibration fitted on holdout",
  "permutation": "held-out monthly models refit and reconciled to saved probabilities; shuffle groups jointly within month; correlated features and unrealistic combinations limit interpretation; repeat SD is not a confidence interval; purchase month is constant within each fold",
  "limitations": [
    "Prediction target includes missing/invalid delivery records.",
    "Promise timestamp availability is not verified.",
    "No causal interpretation or production approval."
  ]
}
```

### `logistics_decision_design.json`

```json
{
  "status": "SCENARIO AND PILOT PLANNING ONLY",
  "selected_model": "logistic",
  "scenarios_per_split": 108,
  "costs_brl": [
    0.5,
    1.0,
    2.0,
    5.0
  ],
  "losses_brl": [
    10.0,
    25.0,
    50.0
  ],
  "effects": [
    0.05,
    0.15,
    0.3
  ],
  "monthly_budgets_brl": [
    250.0,
    500.0,
    1000.0
  ],
  "capacity_fraction": 0.1,
  "objective": "risk * effective_prevention_fraction * value_per_avoided_event - intervention_cost; optional allocation",
  "conservative": "maximin over hypothetical rectangle: value and efficacy each 50%-100% nominal, fixed cost",
  "example": {
    "cost_brl": 1,
    "value_brl": 50,
    "effective_prevention_fraction": 0.15,
    "monthly_budget_brl": 500
  },
  "limitations": [
    "Monthly retrospective batch ranking uses full month score distribution and volume; not an online purchase-time policy. Daily or queue-based pilot required.",
    "The endpoint is lack of confirmed timely delivery, including missing/invalid records, not necessarily real delay. Effective prevention fraction must include nonpreventable cases.",
    "No intervention effects, costs or loss amounts observed. No causal estimates; review coefficients and freight are not financial loss.",
    "Observed-risk scenario applies assumed prevention to retrospective events; not realized profit. Random policies use expected fractional assignments.",
    "Probability calibration and point-in-time feature availability not established for production; conservative input range does not address all model uncertainty.",
    "Uniform per-contact cost, benefit and efficacy, no fixed cost or interference; integer capacity floor; ties broken by order ID.",
    "No model or scenario selection on holdout; example is illustrative, not a recommended deployment."
  ]
}
```

## 9. Reproducibility and audit trail

Run from repository root after generating the five logistics report groups:

```bash
python -m src.logistics_analytics
python -m src.logistics_econometrics
python -m src.logistics_risk_prediction
python -m src.logistics_risk_diagnostics
python -m src.logistics_decision
python -m pytest tests/ -v
python -m src.logistics_intelligence_card
```

The card does not run pytest or certify its result. SHA-256 identifies the exact source bytes, not correctness. Individual order predictions and seller IDs are not reproduced in this card.

| Source artifact | SHA-256 |
| --- | --- |
| `logistics_kpis.csv` | `e56e55227e94c4ed5ab9c06548e4e2c9e53f6842b24d6e9dfb7021b008008b92` |
| `logistics_monthly.csv` | `cecced08e3a2fb877af1e0aacba53141b1ee684d8df216c3e0989c823f8ae3f5` |
| `logistics_customer_states.csv` | `66f88e5946a3d56ab7b09588a73640454d83a2e2f042059e48fffb4b8e42ed10` |
| `logistics_state_flows.csv` | `53456196f9d985966406516f6c243f7b14f574b45ef6e96a9bdcf08480f4260b` |
| `logistics_route_types.csv` | `c1377521c81939cc64cb2b075fba74fa56d4f025aaf124f828afc3338fb92bbb` |
| `logistics_seller_summary.csv` | `32107cbfe649424345394f2fd79be33ceee0fa993beb5af167cf047406755a22` |
| `logistics_coverage_audit.csv` | `77b52705fe3a123276608e51f90f1c6c11e6229afb62bb8d22514a000a564c54` |
| `logistics_status_coverage.csv` | `551bcd6fb02f84569e4be4e869ec7c7379db70232532654d64ddcefde7dfed0a` |
| `logistics_delivery_month_coverage.csv` | `0f0b1c30f21889c9e3a9d3b5c2fd0fec70e52b51b71fb46956cf4cb452320c9a` |
| `logistics_reviews_by_late.csv` | `79cc6cb3f038df74ea9b042224c3db12fa03f7f121528c2dcb87150db18e53ba` |
| `logistics_reviews_by_delay_band.csv` | `bd037549c5538fbf433e63de809196a08a99b5699f0418ab9cdb1ecae53bd9e5` |
| `logistics_econometric_coefficients.csv` | `8e5a9afcb7278e80e38b36720d111b5853a378a27a31fb8d97f5c10746a1929f` |
| `logistics_econometric_focus.csv` | `7a3806c96ef2c5d7b194551189279d281aecbf544e1fb4b50a9dbd4dd095f0a4` |
| `logistics_econometric_coverage.csv` | `08c35835c80ef388f3899acb30f38833c9a8165379582d3faba802e0dc8b2817` |
| `logistics_risk_folds.csv` | `0e7041f37090a7fc62b28a3b4db5840ad942cea1a9e9ed65d74bbfd953e0ef5c` |
| `logistics_risk_summary.csv` | `df9598ec19999572fe51022abf6f99f50302883bbdd2ab04618d84cd6e202209` |
| `logistics_risk_fold_audit.csv` | `0f6fb6c21418ed2c12b9f8471817e1764a950211065c411b3a23266058739083` |
| `logistics_risk_calibration_bins.csv` | `72f84ea4212851ecf804acdc408525b6ac4334b2c41d07af74f2683df3f6b165` |
| `logistics_risk_calibration_summary.csv` | `d227201c1851c4b5c39f6bd99073a1b0a3f3d033a58cc18090cc34fcac884aed` |
| `logistics_risk_paired_uncertainty.csv` | `2261a5180029538a33d57e643466b9e9871c2ea76d2d9803e201194f509da86e` |
| `logistics_risk_permutation_detail.csv` | `821db3a4a99281651407445eb881cf0bfdf89147b38d6726c6bea5378fafbc8c` |
| `logistics_risk_permutation_summary.csv` | `74e87458d50e673e80926bb35a7af1970e4067728c0799bc6e63900ac9ad2c3f` |
| `logistics_risk_refit_audit.csv` | `aca25a2341de64bb5a40daa7caf691ab21bc2ac629a0a56bfcc67b2f85f88f39` |
| `logistics_decision_monthly.csv` | `d098699b7a673162e3f7a76b34c42b40d4e649af3e10ec9f0f5a30bac76e4160` |
| `logistics_decision_summary.csv` | `d9525dfa3e38ff701b0637e0aff9d51b32b4b326ba41c96ce2b1e5ce51fdb6f2` |
| `logistics_decision_risk_anchors.csv` | `0994bbb6c0ac8dcd9ebbed6c82ea5ff545a56550efd0f7223b63a84de2da97f4` |
| `logistics_decision_break_even.csv` | `815efcf2004acd104a8de9c0802b0d65c7749ef69eb00f737112d1b2947dca41` |
| `logistics_design.json` | `488f7446d3293291fe56dfcca145fc6e9112b45a4029de3559298433e0661487` |
| `logistics_econometric_design.json` | `a05b1d160851cda211338c891b9280f030d3a132ea74a62f6f30a0ae476c38ba` |
| `logistics_risk_design.json` | `39420dd0ff0a49b5378bce9ef202a6dd5dc83067ef028ec32a50dddf0ff97269` |
| `logistics_risk_diagnostics.json` | `02e910e53615db89d75bec8a38863bf198ed9991712f2c0ba0c8fcf2dce93446` |
| `logistics_decision_design.json` | `1c67e5910977ff25118b9b95e70de13ed33cb436bb4753a5fc9780747d2407d3` |
| `logistics_risk_oof.csv.gz` | `cd630f4704a70b3ec348a31b0f330caf1d919fd7aa01b836ffa0e6d500977605` |
