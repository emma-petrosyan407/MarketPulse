# MarketPulse | GMV Model Card

**Version:** 1.0

**Status:** Retrospective research only. Not approved for production.

## 1. Business Objective

Estimate observed seller commercial potential after deal closing and assess the suitability of individual and aggregate GMV predictions.

## 2. Data and Target

Sources: Olist E-Commerce and Marketing Funnel.

Prediction time: deal closing date.

Horizons: 30, 60 and 90 days.

Observation cutoff: 2018-09-01.

GMV represents positive item prices for orders purchased after deal closing and delivered within the observation horizon. Freight is excluded.

Zero observed GMV does not establish that the seller generated no actual sales elsewhere.

## 3. Commercial Data Distribution

| cohort | horizon | sellers | active_sellers | zero_pct | mean_gmv | positive_skewness | gini_all | gini_active | hhi | effective_sellers | top_10pct_active_share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full | 30 | 759 | 84 | 88.9328 | 36.2935 | 3.9153 | 0.9514 | 0.5609 | 0.0361 | 27.7279 | 45.8915 |
| full | 60 | 723 | 197 | 72.7524 | 197.2860 | 6.9567 | 0.9237 | 0.7200 | 0.0450 | 22.2067 | 63.5725 |
| full | 90 | 666 | 264 | 60.3604 | 399.6880 | 11.1615 | 0.8950 | 0.7350 | 0.0530 | 18.8515 | 62.9057 |
| matched | 30 | 666 | 71 | 89.3393 | 35.0399 | 4.0904 | 0.9528 | 0.5570 | 0.0444 | 22.5152 | 47.1656 |
| matched | 60 | 666 | 179 | 73.1231 | 182.9518 | 7.6776 | 0.9226 | 0.7120 | 0.0516 | 19.3964 | 61.9458 |
| matched | 90 | 666 | 264 | 60.3604 | 399.6880 | 11.1615 | 0.8950 | 0.7350 | 0.0530 | 18.8515 | 62.9057 |

## 4. Marketing Channel Economics

| horizon | scenario | paid_mean_gmv | organic_mean_gmv | difference_brl | ci_lower | ci_upper | matched_months | paid_sellers | organic_sellers | winsor_cap_brl | bootstrap_iterations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 60 | original | 231.2177 | 201.7615 | 29.4561 | -160.0262 | 211.4982 | 6 | 159 | 226 | N/A | 5000 |
| 60 | winsorized_p99 | 231.2177 | 199.1984 | 32.0193 | -163.3141 | 217.9928 | 6 | 159 | 226 | 11359.2038 | 5000 |

Channel differences are descriptive, not causal. Acquisition costs and marketplace profit are unavailable.

## 5. Model Architecture

The two-part model decomposes expected GMV into activation probability and expected positive GMV.

`E(GMV | X) = P(GMV > 0 | X) * E(GMV | GMV > 0, X)`

Benchmarks include zero, historical mean, historical median and smoothed group means.

Investigated methods include logistic regression, Gamma regression, regularized log-linear regression with Duan smearing, random forest and gradient boosting.

## 6. Feature Availability

Core features: marketing origin and log-transformed deal duration.

Extended features: business segment, business type and lead type.

Point-in-time availability of extended features remains unverified. No production approval is granted.

## 7. Temporal Validation

Expanding-window monthly validation with matured training labels and chronological test cohorts. Preprocessing is fitted on training data only.

Model specifications use fixed hyperparameters. Repeatedly examined test cohorts are not a fresh independent holdout.

## 8. Predictive Performance

Best point estimates by RMSE:

| horizon | model | folds | observations | rmse | rmse_skill_score | aggregate_bias_pct |
| --- | --- | --- | --- | --- | --- | --- |
| 30 | two_part_smearing_extended | 4 | 423 | 214.3939 | 0.0174 | -46.1448 |
| 60 | two_part_smearing_extended | 3 | 386 | 780.2671 | 0.0078 | -36.8690 |
| 90 | channel_mean | 1 | 122 | 856.6328 | 0.0024 | -48.5418 |

Full model comparison:

| horizon | model | mae | rmse | rmse_skill_score | wape_pct | aggregate_bias_pct | monthly_aggregate_wape_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 30 | channel_mean | 66.0206 | 217.8672 | 0.0015 | 151.0797 | -33.9279 | 33.9279 |
| 30 | direct_gradient_boosting | 65.6363 | 221.4939 | -0.0152 | 150.2002 | -35.5918 | 35.5918 |
| 30 | direct_random_forest | 65.3901 | 220.7095 | -0.0116 | 149.6370 | -33.7954 | 37.6287 |
| 30 | historical_mean | 64.8310 | 218.1852 | 0.0000 | 148.3576 | -35.5433 | 35.5433 |
| 30 | historical_median | 43.6992 | 221.9327 | -0.0172 | 100.0000 | -100.0000 | 100.0000 |
| 30 | segment_mean_experimental | 62.5735 | 218.6144 | -0.0020 | 143.1915 | -42.3612 | 42.3612 |
| 30 | two_part_channel | 64.7273 | 218.0310 | 0.0007 | 148.1202 | -36.0854 | 36.0854 |
| 30 | two_part_constant | 64.8310 | 218.1852 | 0.0000 | 148.3576 | -35.5433 | 35.5433 |
| 30 | two_part_gamma_constant_p | 64.2443 | 218.7580 | -0.0026 | 147.0149 | -38.6755 | 38.6755 |
| 30 | two_part_gamma_core | 61.3485 | 218.6441 | -0.0021 | 140.3883 | -46.7470 | 46.7470 |
| 30 | two_part_gamma_extended | 58.5989 | 214.6205 | 0.0163 | 134.0960 | -48.1737 | 48.1737 |
| 30 | two_part_gradient_boosting | 65.7466 | 219.1266 | -0.0043 | 150.4527 | -34.7825 | 34.7825 |
| 30 | two_part_random_forest | 65.4018 | 218.9713 | -0.0036 | 149.6638 | -35.7873 | 35.7873 |
| 30 | two_part_smearing_core | 61.5764 | 218.4081 | -0.0010 | 140.9097 | -45.7943 | 45.7943 |
| 30 | two_part_smearing_extended | 59.0741 | 214.3939 | 0.0174 | 135.1836 | -46.1448 | 46.3748 |
| 30 | zero_baseline | 43.6992 | 221.9327 | -0.0172 | 100.0000 | -100.0000 | 100.0000 |
| 60 | channel_mean | 263.6220 | 794.8241 | -0.0107 | 145.2949 | -17.3895 | 48.8277 |
| 60 | direct_gradient_boosting | 253.5451 | 817.8354 | -0.0399 | 139.7411 | -32.9920 | 42.2645 |
| 60 | direct_random_forest | 266.9676 | 825.8588 | -0.0502 | 147.1389 | -25.8886 | 39.0877 |
| 60 | historical_mean | 255.9331 | 786.4198 | 0.0000 | 141.0572 | -21.2178 | 44.4373 |
| 60 | historical_median | 181.4392 | 806.3244 | -0.0253 | 100.0000 | -100.0000 | 100.0000 |
| 60 | segment_mean_experimental | 246.4320 | 790.5340 | -0.0052 | 135.8207 | -30.7534 | 36.9440 |
| 60 | two_part_channel | 259.2370 | 789.5303 | -0.0040 | 142.8782 | -19.0819 | 46.8748 |
| 60 | two_part_constant | 255.9331 | 786.4198 | 0.0000 | 141.0572 | -21.2178 | 44.4373 |
| 60 | two_part_gamma_constant_p | 252.5196 | 791.0401 | -0.0059 | 139.1759 | -28.6416 | 43.5876 |
| 60 | two_part_gamma_core | 245.3561 | 790.0828 | -0.0047 | 135.2277 | -31.6194 | 42.6526 |
| 60 | two_part_gamma_extended | 228.5027 | 782.8315 | 0.0046 | 125.9390 | -38.9125 | 38.9125 |
| 60 | two_part_gradient_boosting | 250.3659 | 803.7937 | -0.0221 | 137.9889 | -32.8862 | 36.4495 |
| 60 | two_part_random_forest | 267.8743 | 798.5196 | -0.0154 | 147.6386 | -17.9139 | 45.2381 |
| 60 | two_part_smearing_core | 244.6455 | 789.3016 | -0.0037 | 134.8361 | -30.9745 | 42.0211 |
| 60 | two_part_smearing_extended | 229.7396 | 780.2671 | 0.0078 | 126.6207 | -36.8690 | 36.8690 |
| 60 | zero_baseline | 181.4392 | 806.3244 | -0.0253 | 100.0000 | -100.0000 | 100.0000 |
| 90 | channel_mean | 366.4499 | 856.6328 | 0.0024 | 110.8673 | -48.5418 | 48.5418 |
| 90 | direct_gradient_boosting | 367.9367 | 870.9826 | -0.0143 | 111.3171 | -55.3199 | 55.3199 |
| 90 | direct_random_forest | 367.1856 | 867.9329 | -0.0108 | 111.0899 | -55.4454 | 55.4454 |
| 90 | historical_mean | 365.5296 | 858.6843 | 0.0000 | 110.5889 | -49.2787 | 49.2787 |
| 90 | historical_median | 330.5302 | 905.5709 | -0.0546 | 100.0000 | -100.0000 | 100.0000 |
| 90 | segment_mean_experimental | 366.6931 | 863.4027 | -0.0055 | 110.9409 | -50.6111 | 50.6111 |
| 90 | two_part_channel | 365.3925 | 858.4942 | 0.0002 | 110.5474 | -49.3072 | 49.3072 |
| 90 | two_part_constant | 365.5296 | 858.6843 | 0.0000 | 110.5889 | -49.2787 | 49.2787 |
| 90 | two_part_gamma_constant_p | 361.3293 | 859.4919 | -0.0009 | 109.3181 | -51.9215 | 51.9215 |
| 90 | two_part_gamma_core | 373.9430 | 859.8375 | -0.0013 | 113.1343 | -45.7737 | 45.7737 |
| 90 | two_part_gamma_extended | 365.9423 | 857.2365 | 0.0017 | 110.7137 | -47.7758 | 47.7758 |
| 90 | two_part_gradient_boosting | 364.8458 | 870.0645 | -0.0133 | 110.3820 | -57.3317 | 57.3317 |
| 90 | two_part_random_forest | 362.9810 | 860.9277 | -0.0026 | 109.8178 | -53.5772 | 53.5772 |
| 90 | two_part_smearing_core | 371.3266 | 859.0553 | -0.0004 | 112.3427 | -46.9600 | 46.9600 |
| 90 | two_part_smearing_extended | 363.7053 | 858.6001 | 0.0001 | 110.0370 | -49.2072 | 49.2072 |
| 90 | zero_baseline | 330.5302 | 905.5709 | -0.0546 | 100.0000 | -100.0000 | 100.0000 |

## 9. Paired Bootstrap

| metric | conclusion | comparisons |
| --- | --- | --- |
| mae_gain_brl | deterioration | 2 |
| mae_gain_brl | improvement | 17 |
| mae_gain_brl | inconclusive | 23 |
| rmse_gain_brl | deterioration | 21 |
| rmse_gain_brl | inconclusive | 21 |

Nominal RMSE improvement intervals excluding zero: 0.

Intervals are conditional on observed test cohorts and fitted predictions. No multiple-comparison adjustment was applied. Some model specifications produce identical predictions, so comparisons are not independent.

## 10. Commercial Ranking

| horizon | model | sellers | selected | gmv_capture_pct | gmv_lift |
| --- | --- | --- | --- | --- | --- |
| 30 | channel_mean | 423 | 87.0000 | 32.1512 | 1.5645 |
| 30 | direct_gradient_boosting | 423 | 87.0000 | 19.1715 | 0.9329 |
| 30 | direct_random_forest | 423 | 87.0000 | 26.3413 | 1.2818 |
| 30 | historical_mean | 423 | 87.0000 | 20.5502 | 1.0000 |
| 30 | historical_median | 423 | 87.0000 | 20.5502 | 1.0000 |
| 30 | segment_mean_experimental | 423 | 87.0000 | 16.4761 | 0.8017 |
| 30 | two_part_channel | 423 | 87.0000 | 32.9302 | 1.6024 |
| 30 | two_part_constant | 423 | 87.0000 | 20.5502 | 1.0000 |
| 30 | two_part_gamma_constant_p | 423 | 87.0000 | 4.3206 | 0.2102 |
| 30 | two_part_gamma_core | 423 | 87.0000 | 26.2842 | 1.2790 |
| 30 | two_part_gamma_extended | 423 | 87.0000 | 59.9080 | 2.9152 |
| 30 | two_part_gradient_boosting | 423 | 87.0000 | 9.6838 | 0.4712 |
| 30 | two_part_random_forest | 423 | 87.0000 | 7.5608 | 0.3679 |
| 30 | two_part_smearing_core | 423 | 87.0000 | 32.5560 | 1.5842 |
| 30 | two_part_smearing_extended | 423 | 87.0000 | 56.3169 | 2.7405 |
| 30 | zero_baseline | 423 | 87.0000 | 20.5502 | 1.0000 |
| 60 | channel_mean | 386 | 79.0000 | 14.6212 | 0.7106 |
| 60 | direct_gradient_boosting | 386 | 79.0000 | 15.5688 | 0.7566 |
| 60 | direct_random_forest | 386 | 79.0000 | 19.3492 | 0.9403 |
| 60 | historical_mean | 386 | 79.0000 | 20.5768 | 1.0000 |
| 60 | historical_median | 386 | 79.0000 | 20.5768 | 1.0000 |
| 60 | segment_mean_experimental | 386 | 79.0000 | 9.6878 | 0.4708 |
| 60 | two_part_channel | 386 | 79.0000 | 16.6278 | 0.8081 |
| 60 | two_part_constant | 386 | 79.0000 | 20.5768 | 1.0000 |
| 60 | two_part_gamma_constant_p | 386 | 79.0000 | 27.0551 | 1.3148 |
| 60 | two_part_gamma_core | 386 | 79.0000 | 24.9478 | 1.2124 |
| 60 | two_part_gamma_extended | 386 | 79.0000 | 44.3601 | 2.1558 |
| 60 | two_part_gradient_boosting | 386 | 79.0000 | 15.5725 | 0.7568 |
| 60 | two_part_random_forest | 386 | 79.0000 | 16.5118 | 0.8024 |
| 60 | two_part_smearing_core | 386 | 79.0000 | 25.0905 | 1.2194 |
| 60 | two_part_smearing_extended | 386 | 79.0000 | 46.2124 | 2.2458 |
| 60 | zero_baseline | 386 | 79.0000 | 20.5768 | 1.0000 |
| 90 | channel_mean | 122 | 25.0000 | 24.8168 | 1.2111 |
| 90 | direct_gradient_boosting | 122 | 25.0000 | 11.8400 | 0.5778 |
| 90 | direct_random_forest | 122 | 25.0000 | 9.2436 | 0.4511 |
| 90 | historical_mean | 122 | 25.0000 | 20.4918 | 1.0000 |
| 90 | historical_median | 122 | 25.0000 | 20.4918 | 1.0000 |
| 90 | segment_mean_experimental | 122 | 25.0000 | 13.0612 | 0.6374 |
| 90 | two_part_channel | 122 | 25.0000 | 24.8168 | 1.2111 |
| 90 | two_part_constant | 122 | 25.0000 | 20.4918 | 1.0000 |
| 90 | two_part_gamma_constant_p | 122 | 25.0000 | 25.3628 | 1.2377 |
| 90 | two_part_gamma_core | 122 | 25.0000 | 18.6896 | 0.9121 |
| 90 | two_part_gamma_extended | 122 | 25.0000 | 18.0078 | 0.8788 |
| 90 | two_part_gradient_boosting | 122 | 25.0000 | 14.9423 | 0.7292 |
| 90 | two_part_random_forest | 122 | 25.0000 | 23.9749 | 1.1700 |
| 90 | two_part_smearing_core | 122 | 25.0000 | 18.3984 | 0.8978 |
| 90 | two_part_smearing_extended | 122 | 25.0000 | 18.0078 | 0.8788 |
| 90 | zero_baseline | 122 | 25.0000 | 20.4918 | 1.0000 |

### Exploratory ranking uncertainty

| horizon | model | test_sellers | test_months | gmv_capture_pct | gmv_lift | ci_lower | ci_upper | lift_without_largest | lift_without_top_1pct | valid_bootstrap_draws |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 30 | two_part_gamma_extended | 423 | 4 | 59.9080 | 2.9152 | 1.4853 | 3.6823 | 2.4922 | 2.4922 | 3000 |
| 30 | two_part_smearing_extended | 423 | 4 | 56.3169 | 2.7405 | 1.3077 | 3.6703 | 2.2678 | 2.2678 | 3000 |
| 60 | two_part_gamma_extended | 386 | 3 | 44.3601 | 2.1558 | 1.0377 | 3.1275 | 1.6633 | 1.3179 | 3000 |
| 60 | two_part_smearing_extended | 386 | 3 | 46.2124 | 2.2458 | 1.0505 | 3.2043 | 1.7226 | 1.3832 | 3000 |
| 60 | two_part_smearing_core | 386 | 3 | 25.0905 | 1.2194 | 0.5235 | 2.0958 | 1.4676 | 1.1052 | 3000 |
| 60 | two_part_gamma_constant_p | 386 | 3 | 27.0551 | 1.3148 | 0.5129 | 2.2235 | 1.5825 | 1.2474 | 3000 |
| 90 | two_part_gamma_constant_p | 122 | 1 | 25.3628 | 1.2377 | 0.4971 | 2.1550 | 1.4364 | 1.4364 | 3000 |

Ranking selects approximately 20% of sellers within each month, with fractional weights for tied boundary scores.

Bootstrap intervals use 3000 within-cohort resamples. Candidates were chosen after examining earlier results. These intervals are exploratory and unadjusted.

Sensitivity analysis removes the largest observed seller or top 1% of active sellers, then recalculates the selection capacity and random benchmark. Models are not retrained.

## 11. Commercial Readiness

| horizon | research_status | specifications |
| --- | --- | --- |
| 30 | benchmark | 4 |
| 30 | research_only | 12 |
| 60 | benchmark | 4 |
| 60 | research_only | 12 |
| 90 | benchmark | 4 |
| 90 | research_only | 12 |

Research candidates: 0.

Production-approved specifications: 0.

## 12. Limitations

- Small training and test cohorts.
- Zero-inflated and highly concentrated GMV.
- Sensitivity to individual large sellers.
- Unverified point-in-time extended features.
- Limited independent temporal evaluation.
- Exploratory model comparisons.
- Incomplete observed commercial coverage.
- No causal intervention evidence.
- No verified acquisition costs or profit data.

## 13. Business Recommendations

Use historical benchmarks as scenario anchors, not as reliable operational forecasts.

Individual GMV prediction and commercial ranking remain research applications.

Resource allocation must use explicit cost, capacity and effectiveness assumptions. GMV must not be interpreted as marketplace revenue or profit.

Ranking performance does not establish incremental GMV caused by an intervention.

## 14. Further Validation

Before operational use, verify point-in-time feature availability, collect fresh temporal data, define acceptance criteria, evaluate ranking and aggregate forecasts independently, and test actual intervention effectiveness.

## 15. Reproducibility

Run the commercial research modules in order after completing data preparation and activation-model validation:

```bash
python -m src.seller_commercial_dataset
python -m src.gmv_distribution
python -m src.channel_commercial_value
python -m src.gmv_baselines
python -m src.gmv_econometrics
python -m src.gmv_two_part_model
python -m src.gmv_prediction_diagnostics
python -m src.gmv_model_readiness
python -m src.gmv_model_card
```

Detailed outputs are stored in `reports/`.
