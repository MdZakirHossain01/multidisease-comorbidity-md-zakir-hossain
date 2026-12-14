| target | model | variant | used_in_final | brier | ece | mean_predicted | observed_prevalence |
|---|---|---|---|---|---|---|---|
| diabetes | tuned_xgboost | uncalibrated | False | 0.0608 | 0.0968 | 0.185 | 0.0882 |
| diabetes | tuned_xgboost | sigmoid | True | 0.0241 | 0.0015 | 0.0871 | 0.0882 |
| diabetes | tuned_xgboost | isotonic | False | 0.0241 | 0.002 | 0.0872 | 0.0882 |
| hypertension | tuned_xgboost | uncalibrated | False | 0.1927 | 0.2887 | 0.3662 | 0.0775 |
| hypertension | tuned_xgboost | sigmoid | True | 0.0647 | 0.0025 | 0.0784 | 0.0775 |
| hypertension | tuned_xgboost | isotonic | False | 0.0648 | 0.0029 | 0.0784 | 0.0775 |
| heart_disease | tuned_logistic_regression | uncalibrated | False | 0.1615 | 0.2609 | 0.3019 | 0.041 |
| heart_disease | tuned_logistic_regression | sigmoid | True | 0.0356 | 0.0039 | 0.0416 | 0.041 |
| heart_disease | tuned_logistic_regression | isotonic | False | 0.0354 | 0.0009 | 0.0414 | 0.041 |
