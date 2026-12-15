# Model Card

## 1. What the model does
This project trains classification models to estimate whether a broadband customer will churn in the next month. It is an offline assessment prototype, not an automated decision system. A retention team could use a risk score to prioritize a voluntary service check-in.

## 2. Data
The model uses 600 cleaned customer records from the supplied fictional Malligai Fibernet dataset. It uses six numeric features and two service-related categorical features. Customer identifiers and location fields are excluded. The target is the recorded churn outcome. Missing speed values are imputed inside the training pipeline.

## 3. Results
| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| baseline | 0.733 | 0.000 | 0.000 | 0.000 |
| logistic | 0.800 | 0.750 | 0.375 | 0.500 |
| logistic_balanced | 0.680 | 0.429 | 0.600 | 0.500 |
| tree | 0.747 | 0.571 | 0.200 | 0.296 |
| leakage | 0.993 | 1.000 | 0.975 | 0.987 |

Balanced logistic regression training-only 5-fold F1: 0.527 ± 0.055.
Recall is important because a missed churner represents an estimated ₹8,388 annual loss, while a retention call costs ₹50. The balanced logistic model should therefore be considered when the business wants to find more likely leavers, while also checking the extra false-positive calls and available retention capacity.

## 4. Fairness check
The test-set group report compares recall and churn rates for Urban and Rural customers. Similar actual churn percentages do not guarantee similar model recall. Differences can arise from feature distributions, sample sizes, and model errors even when location is not a model feature. MFN should investigate the causes, monitor group-level outcomes, and avoid using predictions to deny service or offers.

## 5. Limitations and safe use
The dataset is small, fictional, and limited to a single snapshot. Predictions are associations, not explanations of why a customer may leave. The leakage experiment uses final_bill_raised, which is generated as part of account closure and would not be available as a valid advance-warning feature; its unusually strong score is not a deployable result. Do not use this prototype for pricing, eligibility, service restriction, or decisions without human review. Validate on newer real-world data before any operational use.
