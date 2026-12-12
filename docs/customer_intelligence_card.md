# MarketPulse | Customer Intelligence Card

**Status: RESEARCH ONLY — descriptive analysis and experiment planning; no automated targeting.**

## 1. Scope and data contract

Historical Olist extract; retrospective observation ends 2018-08-31. Customer identity uses customer_unique_id. GMV is recorded merchandise value, not revenue, margin or profit. First observed purchase is not necessarily the first lifetime purchase. Coverage and left truncation may bias all estimates.

| Analysis | Event and observation window |
| --- | --- |
| Retrospective retention | Eligible delivered positive-GMV orders, repeat purchase on a later calendar day (or all repeat orders when explicitly labelled) |
| Clustering | First 90 calendar days (days 0–89), subsequent 60 days (90–149) |
| Repeat prediction | Orders placed on days 0–7 for features; new placed order on days 8–67 for target, regardless of final status |
| Customer value | Same scoring window; merchandise GMV of orders placed on days 8–67 and delivered by end of day 67 |

## 2. Customer metrics and retention

93,358 customers; 2,015 later-day repeat customers (2.1584% observed over unequal exposure). This is not a lifetime churn rate.

| metric | value |
| --- | --- |
| unique_customers | 93358 |
| total_orders | 96478 |
| total_gmv_brl | 13221498 |
| repeat_customers | 2801 |
| later_day_repeat_customers | 2015 |
| repeat_purchase_rate_pct | 3.0002785 |
| later_day_repeat_rate_pct | 2.1583581 |
| average_order_value_brl | 137.04159 |
| orders_per_customer | 1.0334197 |
| gmv_per_customer_brl | 141.62148 |
| repeat_order_gmv_brl | 383419.07 |
| repeat_order_gmv_share_pct | 2.8999669 |
| later_day_gmv_share_pct | 2.1527509 |
| repeat_customer_total_gmv_share_pct | 5.5092755 |

| purchase_behaviour | customers | orders | gmv_brl | customer_share_pct | gmv_share_pct |
| --- | --- | --- | --- | --- | --- |
| multiple_purchase_days | 2015 | 4323 | 546636.55 | 2.1583581 | 4.1344524 |
| same_day_multiple_orders | 786 | 1598 | 181772.2 | 0.84192035 | 1.374823 |
| single_order | 90557 | 90557 | 12493089 | 96.999722 | 94.490725 |

Fixed-horizon results; the common 180-day sample permits within-sample comparisons. Monthly retention is activity in each month, not cumulative return probability.

| sample | horizon_days | customers | returned | repeat_rate_pct | ci_lower_pct | ci_upper_pct |
| --- | --- | --- | --- | --- | --- | --- |
| all_eligible | 30 | 87508 | 581 | 0.6639393 | 0.61225521 | 0.71995474 |
| all_eligible | 60 | 81608 | 834 | 1.0219586 | 0.95522417 | 1.0933039 |
| all_eligible | 90 | 75703 | 983 | 1.2984954 | 1.2202865 | 1.3816467 |
| all_eligible | 180 | 56452 | 1114 | 1.9733579 | 1.8618515 | 2.0914001 |
| common_180_day_cohort | 30 | 56452 | 365 | 0.64656699 | 0.58372619 | 0.71612417 |
| common_180_day_cohort | 60 | 56452 | 574 | 1.016793 | 0.93730461 | 1.1029474 |
| common_180_day_cohort | 90 | 56452 | 736 | 1.3037625 | 1.2134459 | 1.400706 |
| common_180_day_cohort | 180 | 56452 | 1114 | 1.9733579 | 1.8618515 | 2.0914001 |

Exploratory Jan–May 2017 vs 2018 comparison with a complete 90-day window:

| comparison | horizon_days | difference_pp | ci_lower_pp | ci_upper_pp | fisher_p_value | bootstrap_iterations |
| --- | --- | --- | --- | --- | --- | --- |
| 2018_minus_2017_Jan_May | 90 | -0.058649649 | -0.30797441 | 0.18425857 | 0.65223694 | 10000 |

Confidence intervals assume the sampled customers are independent; they do not capture systematic missingness or market changes. Year comparisons are not causal.

## 3. RFM and concentration

Observed GMV Gini: 0.5203. RFM thresholds are analyst-defined, not optimized treatment rules; unequal observation ages affect cumulative GMV and frequency.

| rfm_segment | customers | customer_share_pct | gmv_share_pct | mean_gmv_brl |
| --- | --- | --- | --- | --- |
| Champions | 225 | 0.24100773 | 0.64595471 | 379.57729 |
| Inactive Single Purchase | 41443 | 44.391482 | 21.906365 | 69.887548 |
| New / Recent | 9076 | 9.7217164 | 4.8167627 | 70.168377 |
| Other Single Purchase | 24844 | 26.611538 | 26.793408 | 142.58935 |
| Potential Re-engagement | 13190 | 14.128409 | 34.888866 | 349.72182 |
| Recent High Value | 2790 | 2.9884959 | 7.4601458 | 353.52797 |
| Repeat Customers | 1790 | 1.9173504 | 3.4884977 | 257.67132 |

| abc_class | customers | gmv_brl | customer_share_pct | gmv_share_pct |
| --- | --- | --- | --- | --- |
| A | 42009 | 10577227 | 44.997751 | 80.000214 |
| B | 28394 | 1983215.4 | 30.414105 | 14.999929 |
| C | 22955 | 661055.96 | 24.588145 | 4.9998567 |

| metric | value |
| --- | --- |
| gini_coefficient | 0.52030056 |
| top_1_pct_gmv_share_pct | 11.465666 |
| top_5_pct_gmv_share_pct | 29.129771 |
| top_10_pct_gmv_share_pct | 41.099916 |
| top_20_pct_gmv_share_pct | 56.6217 |

## 4. Exploratory clustering

| scaler | k | silhouette | mean_ari | min_ari | min_cluster_share_pct |
| --- | --- | --- | --- | --- | --- |
| standard | 2 | 0.90784836 | 1 | 1 | 1.3547707 |

| cluster | customers | mean_gmv_brl | future_eligible | future_purchase_pct |
| --- | --- | --- | --- | --- |
| 1 | 18713 | 137.75131 | 15489 | 0.4842146 |
| 2 | 257 | 283.28058 | 213 | 0.46948357 |

The evaluation split was used for configuration selection. Stability and separation do not establish future purchase lift or incremental campaign value; small clusters have substantial uncertainty.

## 5. Time to first later-day repeat purchase

| sample | horizon_days | customers | total_repeat_events | median_days_to_repeat | at_risk | repeat_pct | ci_lower_pct | ci_upper_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_customers | 30 | 93358 | 2015 | NA | 86933 | 0.65465346 | 0.60445364 | 0.70900748 |
| all_customers | 60 | 93358 | 2015 | NA | 80783 | 1.0165779 | 0.95269421 | 1.0847219 |
| all_customers | 90 | 93358 | 2015 | NA | 74724 | 1.2728558 | 1.20032 | 1.349745 |
| all_customers | 180 | 93358 | 2015 | NA | 55345 | 1.9087955 | 1.8153111 | 2.0070448 |
| 2017_jan_may_90d | 30 | 10555 | 138 | NA | 10483 | 0.69161535 | 0.550234 | 0.86916526 |
| 2017_jan_may_90d | 60 | 10555 | 138 | NA | 10451 | 0.98531502 | 0.81373497 | 1.1928555 |
| 2017_jan_may_90d | 90 | 10555 | 138 | NA | 10417 | 1.3074372 | 1.1076422 | 1.5429889 |
| 2018_jan_may_90d | 30 | 32992 | 412 | NA | 32777 | 0.65470417 | 0.57319972 | 0.74775426 |
| 2018_jan_may_90d | 60 | 32992 | 412 | NA | 32665 | 1.0032735 | 0.90127256 | 1.1167532 |
| 2018_jan_may_90d | 90 | 32992 | 412 | NA | 32582 | 1.2487876 | 1.1344968 | 1.3745119 |

| test | customers_2017 | customers_2018 | events_2017 | events_2018 | chi_square | p_value | informative_variance |
| --- | --- | --- | --- | --- | --- | --- | --- |
| unstratified_exploratory | 10555 | 32992 | 138 | 412 | 0.21824199 | 0.64038271 | 100.9779 |
| stratified_by_calendar_month | 10555 | 32992 | 138 | 412 | 0.030291999 | 0.86182934 | 98.820514 |

Kaplan–Meier estimates assume noninformative censoring. Administrative censoring and differing cohort composition may affect interpretation. Failure to reject the log-rank null does not establish equality.

## 6. Repeat order prediction

Development-selected model: logistic. Temporal holdout customers: 12,745; events: 114. Mature labels and disjoint customer splits are required. No final delivery outcomes are predictors.

| model | customers | events | monthly_weighted_ap | roc_auc | brier_score | top10_lift |
| --- | --- | --- | --- | --- | --- | --- |
| gradient_boosting | 12745 | 114 | 0.011779021 | 0.52222081 | 0.0088639342 | 1.3006938 |
| historical_baseline | 12745 | 114 | 0.0089446842 | 0.54001538 | 0.0088643162 | 0.99993171 |
| logistic | 12745 | 114 | 0.014826172 | 0.53125629 | 0.0088675297 | 1.8399398 |
| random_forest | 12745 | 114 | 0.012019817 | 0.51261204 | 0.0088625047 | 1.250721 |
| segmented_baseline | 12745 | 114 | 0.0099467866 | 0.54595454 | 0.0088617067 | 1.0611295 |

| selected_model | metric | gain | ci_lower | ci_upper | valid_draws |
| --- | --- | --- | --- | --- | --- |
| logistic | monthly_weighted_ap_gain | 0.0058814876 | 0.0022852226 | 0.021080527 | 1000 |
| logistic | brier_gain | -3.2134563e-06 | -1.0792835e-05 | 7.4817189e-06 | 1000 |

AP gain: Positive gain within the conditional bootstrap interval. Brier gain: The conditional interval includes zero.

Gains are relative to the historical baseline. The paired bootstrap is conditional on fitted models and observed months; it does not measure future drift or full training uncertainty. Ranking purchase propensity is not uplift modeling.

## 7. Fixed-horizon customer value and CLV readiness

Development-selected model: two_part_logistic. This is a fixed 60-day realized-GMV endpoint, not lifetime financial value.

| model | customers | positive_gmv_customers | actual_mean_brl | predicted_mean_brl | mae_brl | rmse_brl | aggregate_bias_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| direct_random_forest | 12745 | 104 | 1.3115583 | 1.1663052 | 2.4587636 | 23.754692 | -11.074848 |
| historical_mean | 12745 | 104 | 1.3115583 | 1.0186449 | 2.3135488 | 23.756024 | -22.333236 |
| segmented_mean | 12745 | 104 | 1.3115583 | 1.0143128 | 2.3093532 | 23.756481 | -22.663533 |
| two_part_logistic | 12745 | 104 | 1.3115583 | 1.1071138 | 2.4005296 | 23.757788 | -15.587904 |

| model | metric | gain_brl | ci_lower_brl | ci_upper_brl | draws |
| --- | --- | --- | --- | --- | --- |
| two_part_logistic | rmse_gain | -0.0017635303 | -0.0050322817 | 0.00095935666 | 1000 |
| two_part_logistic | mae_gain | -0.086980787 | -0.091823197 | -0.082105743 | 1000 |

RMSE gain: The conditional interval includes zero. MAE gain: Negative gain within the conditional bootstrap interval.

BG/NBD and Gamma-Gamma readiness screen (no fitted models):

| calibration_end | customers | zero_repeat_days | one_or_more_repeat_days | two_or_more_repeat_days | repeaters_with_fulfilled_repeat_day_gmv | two_or_more_fulfilled_repeat_days | spearman_frequency_vs_mean_repeat_day_gmv | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2018-03-31 | 43708 | 42667 | 1041 | 82 | 981 | 71 | 0.058480519 | DIAGNOSTIC ONLY - no BG/NBD or Gamma-Gamma fit or lifetime extrapolation |

Sparse repeat transactions, incomplete coverage and uncertain monetary/frequency assumptions limit lifetime extrapolation. A correlation diagnostic alone cannot establish independence. No observed contribution margins, discount rates or lifetime cash flows are available for validated financial CLV.

## 8. Retention economics and experiment design

Historical holdout anchor: 12,745 customers, 104 positive-GMV customers; rate 0.8160%; conditional mean GMV 160.7289 BRL.

270 illustrative scenarios; 32 with positive modeled contribution. This count is NOT a probability of success. No campaign is the zero incremental contribution benchmark.

Incremental contribution = N × uplift × incremental GMV per success × margin − N × contact cost − N × (baseline probability + uplift) × coupon − fixed cost, for an active campaign.

Base sensitivity (illustrative assumptions):

| uplift_pp | margin_rate | contact_cost_brl | coupon_brl | net_contribution_brl | break_even_uplift_pp |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.15 | 0.1 | 0 | -200 | 0.82955398 |
| 0 | 0.15 | 0.5 | 0 | -600 | 2.4886619 |
| 0 | 0.15 | 1 | 0 | -1100 | 4.5625469 |
| 0.25 | 0.15 | 0.1 | 0 | -139.72665 | 0.82955398 |
| 0.25 | 0.15 | 0.5 | 0 | -539.72665 | 2.4886619 |
| 0.25 | 0.15 | 1 | 0 | -1039.7266 | 4.5625469 |
| 0.5 | 0.15 | 0.1 | 0 | -79.453293 | 0.82955398 |
| 0.5 | 0.15 | 0.5 | 0 | -479.45329 | 2.4886619 |
| 0.5 | 0.15 | 1 | 0 | -979.45329 | 4.5625469 |
| 1 | 0.15 | 0.1 | 0 | 41.093413 | 0.82955398 |
| 1 | 0.15 | 0.5 | 0 | -358.90659 | 2.4886619 |
| 1 | 0.15 | 1 | 0 | -858.90659 | 4.5625469 |
| 2 | 0.15 | 0.1 | 0 | 282.18683 | 0.82955398 |
| 2 | 0.15 | 0.5 | 0 | -117.81317 | 2.4886619 |
| 2 | 0.15 | 1 | 0 | -617.81317 | 4.5625469 |

Equal-arm, two-sided proportion test; approximate sample sizes:

| baseline_positive_rate | target_uplift_pp | alpha_two_sided | power | customers_per_arm | total_customers | expected_control_events | expected_treatment_events | approximation_warning | within_historical_holdout_size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0081600628 | 0.25 | 0.05 | 0.8 | 23412 | 46824 | 191.04339 | 249.57339 | False | False |
| 0.0081600628 | 0.25 | 0.05 | 0.9 | 31341 | 62682 | 255.74453 | 334.09703 | False | False |
| 0.0081600628 | 0.5 | 0.05 | 0.8 | 6622 | 13244 | 54.035936 | 87.145936 | False | False |
| 0.0081600628 | 0.5 | 0.05 | 0.9 | 8864 | 17728 | 72.330796 | 116.6508 | False | False |
| 0.0081600628 | 1 | 0.05 | 0.8 | 2038 | 4076 | 16.630208 | 37.010208 | False | True |
| 0.0081600628 | 1 | 0.05 | 0.9 | 2728 | 5456 | 22.260651 | 49.540651 | False | True |
| 0.0081600628 | 2 | 0.05 | 0.8 | 699 | 1398 | 5.7038839 | 19.683884 | True | True |
| 0.0081600628 | 2 | 0.05 | 0.9 | 935 | 1870 | 7.6296587 | 26.329659 | True | True |

- All intervention parameters are illustrative, not estimated causal effects or observed costs.

- Coupon charged once for every treated customer with positive delivered GMV, including baseline purchasers; no coupon in control.

- No support is a feasible zero incremental contribution benchmark.

- Baseline GMV is observed in the holdout of the 60-day realized-GMV target; it is not lifetime CLV.

- Assumes no spillovers, no displacement of baseline GMV, constant marginal contribution, and no effect beyond the modeled window.

- Sample sizes are approximate for equal-arm individual randomized tests of the positive-GMV endpoint; not powered for net contribution. Validate with exact/simulation methods if events are sparse.

- Historical holdout size comparison is illustrative, not a statement of future recruitment capacity.

## 9. Decision and deployment gates

- Use descriptive metrics and exploratory segments for monitoring and hypothesis generation, not automatic spend allocation.
- Keep individual purchase and GMV predictions in research status; require prospective temporal validation, calibration, meaningful business thresholds and reproducible fresh runs before deployment.
- Design a randomized customer-level pilot with preregistered endpoint, intention-to-treat analysis, net contribution and customer experience guardrails. Validate power for the economic endpoint separately.
- Do not infer campaign uplift from propensity, cluster labels or historical spend. Collect actual cost, margin and exposure data before financial decisions.
- Investigate dataset coverage and the completeness of the final observation month; validate operational as-of data availability before production use.

## 10. Verification and reproducibility

This card is generated from existing aggregate reports, not from a new database run. Run `python -m pytest tests/ -v` from the repository root and retain its output; this script does not certify test results, freshness of inputs, or full pipeline integration. SHA-256 fingerprints below identify the report versions used.

| report | sha256 |
| --- | --- |
| customer_abc_summary.csv | 17f447a8d2eb214981f7cfc0b3c3bdc05a2b29fe264ebfc993a7836565400108 |
| customer_behaviour_summary.csv | 65f6c6fbc2acb3611a55a2f897230bf6344720c85f8cb9ef1fdf8e4a3e19edcb |
| customer_cluster_comparison.csv | d9b72052889b9c7fdd25c4e0918545bd035b9cb6dff41bb2f22dee578a75e49d |
| customer_cluster_summary.csv | 17d687512cb5e42ae0717b85cefab9fe4ec5087f193838119871461895bdc1d6 |
| customer_clv_readiness.csv | 95516aad4fbc99e6611eec3db98eae4e635a8f9758211c3aa25bb945ca2e8bb4 |
| customer_cohort_hypothesis.csv | 5de0ae1b06ca66c616e5c8d1be3ba28f3daa21de323abd7a7f815389cd73d78e |
| customer_gmv_concentration.csv | 67506e86a05b2168057a6899d5c7e9af4015b76706df1a22524a85132fba5de9 |
| customer_kpis.csv | 966a89c65f2a3e83c3603a943aafaaa7ddea8518e0198723691426d9175fb44d |
| customer_prediction_design.json | ecf5603c60b94f9995a2203e56e3094b961972d1b7f8409ac0fe4661d707fdc5 |
| customer_prediction_summary.csv | 3902d1106f486123cd38df277d097da399fe3968531539f3e1f0c7d20e270a5a |
| customer_prediction_uncertainty.csv | 13f13bcc1b1d09d87e5907129a694a88438354ba75a79eed60199b1a5752a939 |
| customer_retention_base_sensitivity.csv | 80a678364611ea8d79c5480ab0139fa837e32cbe10cd22029079aff5eccf2591 |
| customer_retention_economic_anchor.csv | 449c854f0d314fb97849cfafc3e94633215e14eec5d07b9621026ae1e42affb2 |
| customer_retention_economics_design.json | ac5ef46568a5035a47d86abfcdd709489b99d24d28a192f739f13665786ad555 |
| customer_retention_experiment_design.csv | 4e4f978e364164975ef58a02c0d2a254e97a8704ec1ed958b0327f45243dce96 |
| customer_retention_scenarios.csv | a5a12a0aeb701232a8edac1fed437e84889edf1628b13b20860bcc3235219f2c |
| customer_retention_statistics.csv | 32310cf9b9f42aa4a122478de010935cd0418d192e77b287d2afc2ed02adf3ce |
| customer_rfm_summary.csv | fef307621aa8260ad6dfd2f0e9bfb677028552d9aaff4ef395b0e4009c9443a9 |
| customer_survival_logrank.csv | e0a9b99770e9cb1a5a5e2d0a7cde804cd1b32aa05914d3fdad4836e95fa9f242 |
| customer_survival_summary.csv | adb44c5827721cc491b6a1b2e5b75df35afbc7f5a139f96d3f3db45bb136f3db |
| customer_value_comparison.csv | 4be2f17bcae07b19cbf64f2d0956464522867da4d7ce492a2dd1b62f37b875a5 |
| customer_value_design.json | ffcd9ab8c501e2d173677343a6ebb35be244705fe05b45f0db3fc016680f787c |
| customer_value_uncertainty.csv | 66806829c0a6fab7733c77a5a1de5a8f144e40fd0df12177b37ad0ec4ca6cb16 |
