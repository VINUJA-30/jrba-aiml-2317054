# AIML_<RegisterNumber>_Report – evidence template

> This is a working template, not a completed evidence report. Insert actual repository and Actions URLs, screenshots, and findings only after you have created them. Target 300–500 words excluding tables and the AI declaration.

## 1. Project Summary
Describe the project in 2–3 lines and add your public GitHub repository URL.

## 2. Data Cleaning and EDA
Insert `out/eda.png` and `out/churn_by_plan.png`. Add a rule-by-rule removed-row table. Use observed patterns from your generated charts and state one question the dataset cannot answer.

| Rule | Rows removed |
|---|---:|
| R4 – unknown churn outcome | 5 |
| R5 – duplicate customer IDs | 12 |
| R6 – invalid tenure | 4 |
| Total | 21 |

## 3. Churn Model and Fairness
Paste a screenshot of your actual `python train.py` output. Compare recall and business costs; explain why `final_bill_raised` is leakage. Discuss the actual Urban/Rural group report.

## 4. Ticket Classifier
Insert the actual test confusion matrix and top five words for each category from your run. Explain one actual misclassified test ticket and why low-confidence tickets go to a human.

## 5. Bug Fix Summary
Explain the hardest bug in 2–4 lines and how the failing test helped identify it. Insert a screenshot of the actual green GitHub Actions run after pushing.

## 6. Next Improvements
Describe two realistic improvements, such as evaluating on newer customer data and collecting more representative Tamil/Tanglish ticket examples.

## 7. AI Use Declaration
I used ChatGPT to help explain concepts and review code. I checked generated suggestions by running the project and tests, and I changed any logic that did not match the official assessment requirements.
