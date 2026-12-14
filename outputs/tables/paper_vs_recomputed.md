| item | article | recomputed | status | note |
|---|---|---|---|---|
| Duplicate rows removed | stated, no count | 3,854 of 100,000 | recomputed | Exact duplicate rows of the Kaggle file. |
| Fig 5: heart disease by gender | male nearly 100%, female 50% | Female 2.77%, Male 5.92% | not directly comparable | The article's chart appears to be a percentile rank, not the share of patients with the disease. |
| Fig 7: hypertension by gender | female almost 100%, male nearly 50% | Female 7.44%, Male 8.21% | not directly comparable | The article describes a percentile rate. Recomputed values are prevalence. |
| Fig 6: SD of diabetes label by gender | male ~0.30, female ~0.27 | Female 0.270, Male 0.301 | recomputed | For a 0/1 label the SD is determined by prevalence; it does not measure glycaemic control. |
| Records with all three conditions | large proportion (section 4.3) | 358 (0.37%) | recomputed | Records with no label: 83.40%. |
| Fig 8: highest mean age by smoking group | former smokers, about 60 | former 57.0 | recomputed |  |
| Fig 9: regression observations | 49 | 96,146 | not directly comparable | The article's 49 observations cannot be reconstructed. |
| Fig 9: R squared | 0.4556 | 0.3534 | not directly comparable | Full-data ordinary least squares on the same columns. |
| Fig 9: coefficient intercept | -0.860128 | -0.880775 | not directly comparable | Uses disease labels as inputs; reproduced for comparison only (leakage). |
| Fig 9: coefficient age | 0.00171084 | 0.00147864 | not directly comparable | Uses disease labels as inputs; reproduced for comparison only (leakage). |
| Fig 9: coefficient hypertension | 0.12175 | 0.0923345 | not directly comparable | Uses disease labels as inputs; reproduced for comparison only (leakage). |
| Fig 9: coefficient heart_disease | -0.0808258 | 0.116209 | not directly comparable | Uses disease labels as inputs; reproduced for comparison only (leakage). |
| Fig 9: coefficient bmi | -0.0083051 | 0.00415231 | not directly comparable | Uses disease labels as inputs; reproduced for comparison only (leakage). |
| Fig 9: coefficient HbA1c_level | 0.121046 | 0.0833813 | not directly comparable | Uses disease labels as inputs; reproduced for comparison only (leakage). |
| Fig 9: coefficient blood_glucose_level | 0.00301969 | 0.00231899 | not directly comparable | Uses disease labels as inputs; reproduced for comparison only (leakage). |
| Classification metrics (LR, RF, XGBoost) | none reported | see final_test_metrics | not available | There is no published number to compare the model results with. |
| SHAP importance | method named, no output shown | see shap_importance_by_target | not available |  |
