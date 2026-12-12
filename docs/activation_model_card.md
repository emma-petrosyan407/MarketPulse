# MarketPulse | Seller Activation Model Card

**Version:** 1.0

**Status:** Research only. Not approved for production.

## 1. Model Overview

The objective is to investigate seller activation after marketing conversion and assess whether predictive ranking can support marketplace operations.

## 2. Data and Target Definition

Sources: Olist E-Commerce and Olist Marketing Funnel datasets.

Prediction time: deal closing date.

Target: at least one positive-value item purchased after deal closing and delivered within the specified horizon.

Horizons: 30, 60 and 90 days.

Observation cutoff: 2018-09-01.

The target represents observed activation in the available dataset, not necessarily all actual seller activity.

## 3. Models and Features

- Constant historical-rate baseline.
- Core logistic regression.
- Temporal logistic regression.
- Extended logistic regression.
- Random forest.
- Gradient boosting.

Core features: marketing origin and log-transformed deal duration.

Temporal feature: deal cohort month.

Extended features: business segment, business type and lead type.

Lead behaviour profile was excluded following observed feature drift.

Availability of extended features at prediction time remains unverified.

## 4. Validation Methodology

Expanding-window temporal validation with monthly evaluation cohorts.

Training labels must mature before the evaluation period starts.

Preprocessing is fitted on training data only. Hyperparameters are fixed.

These experiments are retrospective and exploratory. Previously inspected data do not constitute a fresh holdout.

## 5. Predictive Performance

| horizon | model | folds | test_sellers | mean_roc_auc | mean_average_precision | brier_score | brier_skill_score | log_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 30 | core_logistic | 4 | 423 | 0.4365 | 0.1574 | 0.1120 | -0.0123 | 0.4044 |
| 30 | extended_logistic | 4 | 423 | 0.6361 | 0.2478 | 0.1108 | -0.0014 | 0.3893 |
| 30 | gradient_boosting | 4 | 423 | 0.5588 | 0.1841 | 0.1090 | 0.0149 | 0.3777 |
| 30 | naive_baseline | 4 | 423 | 0.5000 | 0.1313 | 0.1106 | 0.0000 | 0.3829 |
| 30 | random_forest | 4 | 423 | 0.5384 | 0.2110 | 0.1099 | 0.0063 | 0.3813 |
| 30 | temporal_logistic | 4 | 423 | 0.4373 | 0.1569 | 0.1144 | -0.0341 | 0.4197 |
| 60 | core_logistic | 3 | 386 | 0.5478 | 0.3534 | 0.2089 | -0.0042 | 0.6131 |
| 60 | extended_logistic | 3 | 386 | 0.6437 | 0.4395 | 0.2054 | 0.0127 | 0.6113 |
| 60 | gradient_boosting | 3 | 386 | 0.5137 | 0.3237 | 0.2100 | -0.0092 | 0.6137 |
| 60 | naive_baseline | 3 | 386 | 0.5000 | 0.3026 | 0.2081 | 0.0000 | 0.6077 |
| 60 | random_forest | 3 | 386 | 0.5424 | 0.3422 | 0.2075 | 0.0026 | 0.6066 |
| 60 | temporal_logistic | 3 | 386 | 0.5455 | 0.3526 | 0.2208 | -0.0614 | 0.6675 |
| 90 | core_logistic | 1 | 122 | 0.5040 | 0.4800 | 0.2939 | -0.1062 | 0.8019 |
| 90 | extended_logistic | 1 | 122 | 0.5315 | 0.4865 | 0.2895 | -0.0894 | 0.7873 |
| 90 | gradient_boosting | 1 | 122 | 0.5156 | 0.5004 | 0.2751 | -0.0354 | 0.7526 |
| 90 | naive_baseline | 1 | 122 | 0.5000 | 0.4836 | 0.2657 | 0.0000 | 0.7261 |
| 90 | random_forest | 1 | 122 | 0.5190 | 0.4974 | 0.2700 | -0.0161 | 0.7367 |
| 90 | temporal_logistic | 1 | 122 | 0.5056 | 0.4808 | 0.2840 | -0.0688 | 0.7736 |

## 6. Probability Calibration

| horizon | model | actual_rate | mean_prediction | calibration_bias_pp | ece |
| --- | --- | --- | --- | --- | --- |
| 30 | core_logistic | 0.1253 | 0.0820 | -4.3289 | 0.0433 |
| 30 | extended_logistic | 0.1253 | 0.0825 | -4.2841 | 0.0560 |
| 30 | gradient_boosting | 0.1253 | 0.0928 | -3.2480 | 0.0325 |
| 30 | naive_baseline | 0.1253 | 0.0931 | -3.2200 | 0.0322 |
| 30 | random_forest | 0.1253 | 0.0919 | -3.3364 | 0.0334 |
| 30 | temporal_logistic | 0.1253 | 0.0657 | -5.9582 | 0.0596 |
| 60 | core_logistic | 0.2902 | 0.2516 | -3.8550 | 0.0466 |
| 60 | extended_logistic | 0.2902 | 0.2588 | -3.1357 | 0.0765 |
| 60 | gradient_boosting | 0.2902 | 0.2484 | -4.1782 | 0.0418 |
| 60 | naive_baseline | 0.2902 | 0.2596 | -3.0557 | 0.0306 |
| 60 | random_forest | 0.2902 | 0.2550 | -3.5131 | 0.0351 |
| 60 | temporal_logistic | 0.2902 | 0.1582 | -13.1985 | 0.1320 |
| 90 | core_logistic | 0.4836 | 0.3618 | -12.1855 | 0.1765 |
| 90 | extended_logistic | 0.4836 | 0.3771 | -10.6553 | 0.1949 |
| 90 | gradient_boosting | 0.4836 | 0.3421 | -14.1467 | 0.1415 |
| 90 | naive_baseline | 0.4836 | 0.3571 | -12.6464 | 0.1265 |
| 90 | random_forest | 0.4836 | 0.3532 | -13.0442 | 0.1304 |
| 90 | temporal_logistic | 0.4836 | 0.5427 | 5.9068 | 0.1516 |

Calibration was evaluated without recalibrating probabilities on test data. ECE uses five equal-width bins.

## 7. Bootstrap Uncertainty

| conclusion | comparisons |
| --- | --- |
| deterioration | 5 |
| improvement | 2 |
| inconclusive | 38 |

Extended logistic regression:

| horizon | metric | estimate | ci_lower | ci_upper | conclusion |
| --- | --- | --- | --- | --- | --- |
| 30 | brier_gain | -0.0002 | -0.0067 | 0.0066 | inconclusive |
| 30 | auc_gain | 0.1361 | 0.0354 | 0.2388 | improvement |
| 30 | logloss_gain | -0.0065 | -0.0396 | 0.0250 | inconclusive |
| 60 | brier_gain | 0.0026 | -0.0095 | 0.0148 | inconclusive |
| 60 | auc_gain | 0.1437 | 0.0723 | 0.2104 | improvement |
| 60 | logloss_gain | -0.0036 | -0.0405 | 0.0311 | inconclusive |
| 90 | brier_gain | -0.0237 | -0.0566 | 0.0090 | inconclusive |
| 90 | auc_gain | 0.0315 | -0.0721 | 0.1327 | inconclusive |
| 90 | logloss_gain | -0.0612 | -0.1353 | 0.0140 | inconclusive |

Intervals are nominal 95% paired bootstrap intervals, conditional on observed test cohorts and fitted predictions. No multiple-comparison adjustment was applied.

## 8. Operational Ranking and Lift

| horizon | metric | lift | ci_lower | ci_upper | test_months | test_sellers | valid_draws |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 30 | activation_lift | 1.9239 | 1.3320 | 2.4866 | 4 | 423 | 3000 |
| 30 | nonactivation_lift | 1.0777 | 1.0216 | 1.1354 | 4 | 423 | 3000 |
| 60 | activation_lift | 1.3511 | 1.0491 | 1.7489 | 3 | 386 | 3000 |
| 60 | nonactivation_lift | 1.1239 | 1.0144 | 1.2506 | 3 | 386 | 3000 |
| 90 | activation_lift | 0.9098 | 0.5422 | 1.2842 | 1 | 122 | 3000 |
| 90 | nonactivation_lift | 1.3943 | 0.9097 | 1.7006 | 1 | 122 | 3000 |

Selection capacity is fixed at 20% within each monthly cohort. Top ranking targets activation; bottom ranking targets nonactivation.

Tied boundary scores receive fractional selection weights. Lift measures ranking effectiveness, not intervention impact.

Lift intervals use 3000 within-cohort bootstrap draws. They do not capture future drift or model-training uncertainty.

## 9. Error Analysis

### Marketing channels: 60-day horizon

| origin | observations | actual_rate | mean_prediction | brier_gain | small_sample |
| --- | --- | --- | --- | --- | --- |
| direct_traffic | 24 | 0.4167 | 0.2800 | 0.0017 | False |
| display | 3 | 0.0000 | 0.2597 | -0.0068 | True |
| email | 8 | 0.1250 | 0.2173 | -0.0424 | True |
| organic_search | 117 | 0.2650 | 0.2221 | 0.0067 | False |
| other | 2 | 0.5000 | 0.2395 | -0.1545 | True |
| other_publicities | 1 | 0.0000 | 0.0862 | 0.0662 | True |
| paid_search | 89 | 0.3258 | 0.3175 | -0.0061 | False |
| referral | 14 | 0.2857 | 0.2043 | -0.0035 | True |
| social | 37 | 0.2973 | 0.2171 | 0.0231 | False |
| unknown | 91 | 0.2747 | 0.2743 | 0.0059 | False |

Groups below 20 observations are flagged as small samples.

### Monthly cohort analysis

| horizon | test_month | observations | actual_rate | mean_prediction | brier_gain |
| --- | --- | --- | --- | --- | --- |
| 30 | 2018-04 | 207 | 0.1256 | 0.0801 | 0.0057 |
| 30 | 2018-05 | 122 | 0.1148 | 0.1096 | -0.0057 |
| 30 | 2018-06 | 57 | 0.1228 | 0.0641 | -0.0014 |
| 30 | 2018-07 | 37 | 0.1622 | 0.0347 | -0.0128 |
| 60 | 2018-04 | 207 | 0.2560 | 0.2861 | -0.0008 |
| 60 | 2018-05 | 122 | 0.3361 | 0.2274 | 0.0068 |
| 60 | 2018-06 | 57 | 0.3158 | 0.2268 | 0.0062 |
| 90 | 2018-05 | 122 | 0.4836 | 0.3771 | -0.0237 |

## 10. Limitations and Risks

- Small training samples.
- Limited number of temporal test periods.
- Potential feature availability leakage.
- Historical feature and outcome drift.
- Incomplete commercial seller coverage.
- No fresh independent evaluation dataset.
- Multiple exploratory comparisons.
- No causal evidence of seller-support impact.
- No verified production cost or profit data.

## 11. Research Conclusions

Extended logistic regression shows exploratory ranking potential at 30- and 60-day horizons.

Reliable superiority in probability forecasting has not been established.

The models must not be used for automatic seller-level resource allocation or financial forecasts at this stage.

## 12. Proposed Deployment Criteria

Before any operational deployment:

- Verify feature availability at scoring time.
- Obtain new, representative temporal data.
- Predefine evaluation metrics and thresholds.
- Demonstrate stable ranking gains.
- For probability-based decisions, demonstrate improved Brier score and adequate calibration.
- Evaluate subgroup performance and drift.
- Validate operational value through a controlled intervention experiment.
- Establish monitoring and rollback procedures.

## 13. Reproducibility

Relevant modules:

- `src/activation_horizons.py`
- `src/walk_forward_validation.py`
- `src/model_calibration.py`
- `src/prediction_uncertainty.py`
- `src/prediction_error_analysis.py`
- `src/prediction_model_card.py`

Detailed experiment outputs are stored in the `reports/` directory.
