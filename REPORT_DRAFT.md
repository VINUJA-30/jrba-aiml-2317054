# AIML_<RegisterNumber>_Report – Draft

## 1. Project Summary
I built a small end-to-end AI/ML workflow for the fictional Malligai Fibernet broadband company. It cleans customer records, compares churn models, classifies support tickets and tests six buggy helper functions. Public repository: **[add your GitHub repository URL after publishing]**.

## 2. Data Cleaning and EDA
The customer file contained 621 rows. After the specified cleaning rules, 600 rows remained; 21 were removed: five with unknown churn labels, 12 duplicate customer IDs and four invalid tenure values. The cleaned churn rate was 26.3%, with 158 churned customers and 31 missing speed readings. The charts are generated as `out/eda.png` and `out/churn_by_plan.png`.

Three patterns are visible in the supplied checks: Cash users had 37.9% churn compared with 15.9% for AutoPay users; churn generally increased with support calls, reaching 58.6% for customers with four calls and 71.4% for those with five; and Rural and Urban churn rates were relatively close at 27.8% and 25.2%. One limitation is that this snapshot cannot explain why a customer left or whether a retention offer would have changed the decision.

| Cleaning rule | Rows removed |
|---|---:|
| R4 – unknown churn | 5 |
| R5 – duplicate IDs | 12 |
| R6 – invalid tenure | 4 |
| **Total** | **21** |

## 3. Churn Model and Fairness
The balanced logistic model found 24 of 40 test-set churners (recall 0.600), while ordinary logistic regression found 15 (recall 0.375). I would consider the balanced model because a missed leaver represents an estimated ₹8,388 annual loss, compared with ₹50 for a call. Its 32 false positives imply up to ₹1,600 in call costs, while the nine additional churners detected could represent ₹75,492 in annual revenue at risk. This is an estimate, not a guarantee of retention. The leakage model scored 0.993 accuracy because `final_bill_raised` is linked to account closure and is not a valid advance-warning feature. The group report showed Rural recall 0.500 and Urban recall 0.682, despite similar actual churn percentages. **[Insert actual `python train.py` terminal screenshot.]**

## 4. Ticket Classifier
The ticket test set had 60 examples, with accuracy 0.967 and macro F1 0.963. Confusion matrix order is billing, installation, no_connection and slow_speed: `[[17,0,0,0],[1,10,1,0],[0,0,16,0],[0,0,0,15]]`. Top words were billing: bill, for, but, payment, month; installation: new, connection, installation, to, new connection; no_connection: internet, no, no internet, since, working; slow_speed: slow, speed, very, the, mbps. One installation ticket saying “bill paid, please activate connection soon” was predicted as billing, likely because billing terms dominate its short text. Low-confidence and Tamil-script tickets should go to a person.

## 5. Bug Fix Summary
The scaler leakage bug was the hardest to reason about: fitting before splitting lets test rows influence training statistics. A test comparing the scaler's mean with the training split exposed the problem. **[Insert screenshot of your actual green GitHub Actions run after pushing.]**

## 6. Next Improvements
I would test on newer customer records and collect more representative Tamil/Tanglish complaints. I would also monitor recall separately for customer groups before any operational use.

## 7. AI Use Declaration
I used ChatGPT for coding guidance and explanations, then ran the assessment commands and pytest locally. I corrected a test assertion after it compared the scaler's raw-data mean with the mean of already-scaled data. I will add the remaining exact prompts and verification notes to the AI log as I use AI during the final review.
