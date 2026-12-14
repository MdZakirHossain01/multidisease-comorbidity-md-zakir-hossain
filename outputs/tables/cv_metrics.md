| experiment | target | scoring | params | cv_score_mean | cv_score_std |
|---|---|---|---|---|---|
| baseline_logistic_regression | diabetes | average_precision | {} | 0.8144 | 0.0108 |
| tuned_logistic_regression | diabetes | average_precision | {"C": 10.0} | 0.8144 | 0.0109 |
| baseline_logistic_regression | hypertension | average_precision | {} | 0.2169 | 0.0076 |
| tuned_logistic_regression | hypertension | average_precision | {"C": 10.0} | 0.2169 | 0.0076 |
| baseline_logistic_regression | heart_disease | average_precision | {} | 0.196 | 0.0133 |
| tuned_logistic_regression | heart_disease | average_precision | {"C": 1.0} | 0.196 | 0.0133 |
| baseline_random_forest | diabetes | average_precision | {} | 0.8627 | 0.0081 |
| tuned_random_forest | diabetes | average_precision | {"max_depth": 14, "min_samples_leaf": 5, "n_estimators": 200} | 0.8797 | 0.0071 |
| baseline_random_forest | hypertension | average_precision | {} | 0.1835 | 0.0084 |
| tuned_random_forest | hypertension | average_precision | {"max_depth": 8, "min_samples_leaf": 25, "n_estimators": 200} | 0.2228 | 0.0077 |
| baseline_random_forest | heart_disease | average_precision | {} | 0.1465 | 0.0095 |
| tuned_random_forest | heart_disease | average_precision | {"max_depth": 8, "min_samples_leaf": 25, "n_estimators": 200} | 0.1872 | 0.014 |
| baseline_xgboost | diabetes | average_precision | {} | 0.8703 | 0.0074 |
| tuned_xgboost | diabetes | average_precision | {"learning_rate": 0.1, "max_depth": 3, "n_estimators": 200} | 0.8858 | 0.0082 |
| baseline_xgboost | hypertension | average_precision | {} | 0.1935 | 0.0045 |
| tuned_xgboost | hypertension | average_precision | {"learning_rate": 0.03, "max_depth": 3, "n_estimators": 200} | 0.2234 | 0.0067 |
| baseline_xgboost | heart_disease | average_precision | {} | 0.1546 | 0.014 |
| tuned_xgboost | heart_disease | average_precision | {"learning_rate": 0.03, "max_depth": 3, "n_estimators": 200} | 0.1959 | 0.0081 |
