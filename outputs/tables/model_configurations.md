| experiment | role | target | estimator | wrapper | selected_parameters | calibration | threshold | seed | selected |
|---|---|---|---|---|---|---|---|---|---|
| baseline_logistic_regression | candidate | diabetes | LogisticRegression |  | {} | sigmoid | 0.4486 | 42 | False |
| baseline_logistic_regression | candidate | hypertension | LogisticRegression |  | {} | sigmoid | 0.1336 | 42 | False |
| baseline_logistic_regression | candidate | heart_disease | LogisticRegression |  | {} | sigmoid | 0.1367 | 42 | False |
| tuned_logistic_regression | candidate | diabetes | LogisticRegression |  | {"C": 10.0} | sigmoid | 0.4484 | 42 | False |
| tuned_logistic_regression | candidate | hypertension | LogisticRegression |  | {"C": 10.0} | sigmoid | 0.1338 | 42 | False |
| tuned_logistic_regression | candidate | heart_disease | LogisticRegression |  | {"C": 1.0} | sigmoid | 0.1367 | 42 | True |
| baseline_random_forest | candidate | diabetes | RandomForestClassifier |  | {} | sigmoid | 0.6441 | 42 | False |
| baseline_random_forest | candidate | hypertension | RandomForestClassifier |  | {} | sigmoid | 0.1361 | 42 | False |
| baseline_random_forest | candidate | heart_disease | RandomForestClassifier |  | {} | sigmoid | 0.1 | 42 | False |
| tuned_random_forest | candidate | diabetes | RandomForestClassifier |  | {"max_depth": 14, "min_samples_leaf": 5, "n_estimators": 200} | sigmoid | 0.526 | 42 | False |
| tuned_random_forest | candidate | hypertension | RandomForestClassifier |  | {"max_depth": 8, "min_samples_leaf": 25, "n_estimators": 200} | sigmoid | 0.1695 | 42 | False |
| tuned_random_forest | candidate | heart_disease | RandomForestClassifier |  | {"max_depth": 8, "min_samples_leaf": 25, "n_estimators": 200} | sigmoid | 0.1291 | 42 | False |
| baseline_xgboost | candidate | diabetes | XGBClassifier |  | {} | sigmoid | 0.6381 | 42 | False |
| baseline_xgboost | candidate | hypertension | XGBClassifier |  | {} | sigmoid | 0.1436 | 42 | False |
| baseline_xgboost | candidate | heart_disease | XGBClassifier |  | {} | sigmoid | 0.1322 | 42 | False |
| tuned_xgboost | candidate | diabetes | XGBClassifier |  | {"learning_rate": 0.1, "max_depth": 3, "n_estimators": 200} | sigmoid | 0.4304 | 42 | True |
| tuned_xgboost | candidate | hypertension | XGBClassifier |  | {"learning_rate": 0.03, "max_depth": 3, "n_estimators": 200} | sigmoid | 0.1746 | 42 | True |
| tuned_xgboost | candidate | heart_disease | XGBClassifier |  | {"learning_rate": 0.03, "max_depth": 3, "n_estimators": 200} | sigmoid | 0.1247 | 42 | False |
| multioutput_logistic_regression | comparison | diabetes | LogisticRegression | MultiOutputClassifier | {} | sigmoid | 0.4486 | 42 | False |
| multioutput_logistic_regression | comparison | hypertension | LogisticRegression | MultiOutputClassifier | {} | sigmoid | 0.1336 | 42 | False |
| multioutput_logistic_regression | comparison | heart_disease | LogisticRegression | MultiOutputClassifier | {} | sigmoid | 0.1367 | 42 | False |
| multioutput_random_forest | comparison | diabetes | RandomForestClassifier | MultiOutputClassifier | {} | sigmoid | 0.6441 | 42 | False |
| multioutput_random_forest | comparison | hypertension | RandomForestClassifier | MultiOutputClassifier | {} | sigmoid | 0.1361 | 42 | False |
| multioutput_random_forest | comparison | heart_disease | RandomForestClassifier | MultiOutputClassifier | {} | sigmoid | 0.1 | 42 | False |
| chain_logistic_regression | comparison | diabetes | LogisticRegression | ClassifierChain | {} | sigmoid | 0.4486 | 42 | False |
| chain_logistic_regression | comparison | hypertension | LogisticRegression | ClassifierChain | {} | sigmoid | 0.1537 | 42 | False |
| chain_logistic_regression | comparison | heart_disease | LogisticRegression | ClassifierChain | {} | sigmoid | 0.1276 | 42 | False |
| chain_xgboost | comparison | diabetes | XGBClassifier | ClassifierChain | {} | sigmoid | 0.6042 | 42 | False |
| chain_xgboost | comparison | hypertension | XGBClassifier | ClassifierChain | {} | sigmoid | 0.1499 | 42 | False |
| chain_xgboost | comparison | heart_disease | XGBClassifier | ClassifierChain | {} | sigmoid | 0.1096 | 42 | False |
| unweighted_logistic_regression | imbalance | diabetes | LogisticRegression |  | {"C": 10.0} | sigmoid | 0.427 | 42 | False |
| unweighted_logistic_regression | imbalance | hypertension | LogisticRegression |  | {"C": 10.0} | sigmoid | 0.122 | 42 | False |
| unweighted_logistic_regression | imbalance | heart_disease | LogisticRegression |  | {"C": 1.0} | sigmoid | 0.1336 | 42 | False |
| smote_logistic_regression | imbalance | diabetes | LogisticRegression |  | {"C": 10.0} | sigmoid | 0.4447 | 42 | False |
| smote_logistic_regression | imbalance | hypertension | LogisticRegression |  | {"C": 10.0} | sigmoid | 0.1498 | 42 | False |
| smote_logistic_regression | imbalance | heart_disease | LogisticRegression |  | {"C": 1.0} | sigmoid | 0.1281 | 42 | False |
| unweighted_xgboost | imbalance | diabetes | XGBClassifier |  | {"learning_rate": 0.1, "max_depth": 3, "n_estimators": 200} | sigmoid | 0.4441 | 42 | False |
| unweighted_xgboost | imbalance | hypertension | XGBClassifier |  | {"learning_rate": 0.03, "max_depth": 3, "n_estimators": 200} | sigmoid | 0.1709 | 42 | False |
| unweighted_xgboost | imbalance | heart_disease | XGBClassifier |  | {"learning_rate": 0.03, "max_depth": 3, "n_estimators": 200} | sigmoid | 0.1221 | 42 | False |
| smote_xgboost | imbalance | diabetes | XGBClassifier |  | {"learning_rate": 0.1, "max_depth": 3, "n_estimators": 200} | sigmoid | 0.4397 | 42 | False |
| smote_xgboost | imbalance | hypertension | XGBClassifier |  | {"learning_rate": 0.03, "max_depth": 3, "n_estimators": 200} | sigmoid | 0.1609 | 42 | False |
| smote_xgboost | imbalance | heart_disease | XGBClassifier |  | {"learning_rate": 0.03, "max_depth": 3, "n_estimators": 200} | sigmoid | 0.1395 | 42 | False |
| no_glycaemic_logistic_regression | ablation | diabetes | LogisticRegression |  | {"C": 10.0} | sigmoid | 0.1457 | 42 | False |
| no_glycaemic_logistic_regression | ablation | hypertension | LogisticRegression |  | {"C": 10.0} | sigmoid | 0.1588 | 42 | False |
| no_glycaemic_logistic_regression | ablation | heart_disease | LogisticRegression |  | {"C": 1.0} | sigmoid | 0.1396 | 42 | False |
| no_glycaemic_xgboost | ablation | diabetes | XGBClassifier |  | {"learning_rate": 0.1, "max_depth": 3, "n_estimators": 200} | sigmoid | 0.185 | 42 | False |
| no_glycaemic_xgboost | ablation | hypertension | XGBClassifier |  | {"learning_rate": 0.03, "max_depth": 3, "n_estimators": 200} | sigmoid | 0.1712 | 42 | False |
| no_glycaemic_xgboost | ablation | heart_disease | XGBClassifier |  | {"learning_rate": 0.03, "max_depth": 3, "n_estimators": 200} | sigmoid | 0.1286 | 42 | False |
| leakage_demo_logistic_regression | leakage_demo | diabetes | LogisticRegression |  | {"C": 10.0} | sigmoid | 0.4485 | 42 | False |
| leakage_demo_logistic_regression | leakage_demo | hypertension | LogisticRegression |  | {"C": 10.0} | sigmoid | 0.1372 | 42 | False |
| leakage_demo_logistic_regression | leakage_demo | heart_disease | LogisticRegression |  | {"C": 1.0} | sigmoid | 0.1057 | 42 | False |
