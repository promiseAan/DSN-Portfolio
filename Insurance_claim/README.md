# Car Insurance Claim Prediction

Predicting whether a car insurance customer will file a claim, and finding which customer and vehicle factors drive claim risk.

**Result:** logistic regression reached a test ROC-AUC of **0.893** (5-fold cross-validated AUC 0.903 ± 0.010) and caught **86%** of real claims.

## Problem

Insurers need to estimate which customers are more likely to claim so they can price policies and manage risk. This project builds a classifier for the binary target `OUTCOME` (claim or no claim) and explains what the model learned.

## Data

Customer records with demographics, driving history and vehicle details. The dataset has 10,000 customer records; the test set held out 2,000. Dataset source: add the link here (for example, the Kaggle page you downloaded it from).

| Group | Columns |
|---|---|
| Demographics | `AGE`, `GENDER`, `RACE`, `EDUCATION`, `INCOME`, `MARRIED`, `CHILDREN`, `POSTAL_CODE` |
| Driving history | `DRIVING_EXPERIENCE`, `SPEEDING_VIOLATIONS`, `DUIS`, `PAST_ACCIDENTS`, `ANNUAL_MILEAGE` |
| Vehicle and finance | `VEHICLE_OWNERSHIP`, `VEHICLE_YEAR`, `VEHICLE_TYPE`, `CREDIT_SCORE` |
| Target | `OUTCOME` (1 = claim, 0 = no claim) |

## Approach

1. **Exploratory analysis:** claim rate by age group, driving experience and vehicle year, plus distributions of mileage and credit score.
2. **Cleaning:** filled missing `CREDIT_SCORE` and `ANNUAL_MILEAGE` values with the mean, and one-hot encoded categorical columns.
3. **Split:** stratified 80/20 train/test split so both sets keep the same claim rate.
4. **Models:** logistic regression and random forest, both with `class_weight='balanced'` to handle the smaller claim class.
5. **Evaluation:** ROC-AUC, precision, recall and F1 on the held-out test set, plus 5-fold cross-validation.

## Results

| Model | AUC | Accuracy | Precision (claims) | Recall (claims) | F1 (claims) |
|---|---|---|---|---|---|
| **Logistic regression** | **0.893** | 0.81 | 0.65 | **0.86** | **0.74** |
| Random forest | 0.887 | 0.82 | 0.72 | 0.68 | 0.70 |

The AUC difference is small, so the models are effectively tied. I selected logistic regression because it catches far more real claims and its coefficients are easy to explain.

## What drives claims

From the logistic regression coefficients (positive raises claim risk, negative lowers it):

- **Driving experience** is the strongest factor. Customers with 10 or more years of experience claim much less often than new drivers.
- **Older vehicles** (before 2015) raise claim risk.
- **Vehicle ownership** lowers claim risk.
- **Male drivers** show a higher claim risk in this data.
- **Married status** and **higher credit score** lower risk slightly.
- Speeding violations, DUIs and income add little once the factors above are accounted for.

## Business impact

**Decision supported:** how an insurer prices policies, screens new customers and decides where to spend on prevention.

### Finding 1: one segment generates most of the claims

Claim rate by driving experience and vehicle year (average claim rate across all 10,000 customers: 31.4%):

| Driving experience | Vehicle year | Customers | Share of customers | Claim rate | Times average |
|---|---|---|---|---|---|
| 0-9 years | before 2015 | 2,728 | 27.3% | **73.4%** | **2.3x** |
| 10-19 years | before 2015 | 2,348 | 23.5% | 30.4% | 1.0x |
| 0-9 years | after 2015 | 802 | 8.0% | 26.9% | 0.9x |
| 10-19 years | after 2015 | 951 | 9.5% | 7.8% | 0.2x |
| 20-29 years | before 2015 | 1,322 | 13.2% | 6.4% | 0.2x |
| 20-29 years | after 2015 | 797 | 8.0% | 3.1% | 0.1x |
| 30+ years | before 2015 | 569 | 5.7% | 2.1% | 0.1x |
| 30+ years | after 2015 | 483 | 4.8% | 1.7% | 0.1x |

- Drivers with under 10 years of experience in pre-2015 vehicles are **27% of customers but about 64% of all claims**.
- Vehicle age matters at every experience level. New drivers claim at 73.4% in older vehicles versus 26.9% in newer ones, and drivers with 10-19 years claim at 30.4% versus 7.8%.
- Drivers with 20 or more years of experience claim at only 2-6%.

**Recommendations:** price on experience and vehicle age together rather than age alone; offer driver training, telematics or vehicle-upgrade incentives to new drivers in older vehicles; and use retention offers for the low-risk, high-experience segments.

### Finding 2: the best decision threshold depends on what errors cost

Customers are flagged as high risk when their predicted claim probability passes a threshold. The right threshold depends on how costly a missed claim is compared with a false alarm. Costs below are illustrative. The threshold was chosen with 5-fold cross-validation on the training data, then checked once on the 2,000-customer test set.

| Cost ratio (missed claim : false alarm) | Threshold chosen | Test cost per customer at chosen threshold | Test cost per customer at default 0.50 |
|---|---|---|---|
| 10:1 (1,000 : 100) | 0.25 | **47.5** | 59.4 |
| 3:1 (300 : 100) | 0.45 | 28.8 | 27.9 |

- When a missed claim is 10 times as costly as a false alarm, lowering the threshold to 0.25 cuts cost by about 20%.
- When it is only 3 times as costly, the default 0.50 is just as good, and the chosen threshold did not improve on it.
- The takeaway is that the threshold should be set with the insurer's real costs, not left at the default.

![Cost by threshold](threshold_cost.png)

### Model performance in plain terms

- 31% of test customers claimed, while 65% of customers the model flagged at the default threshold did.
- The model identified 86% of customers who went on to claim.

**Risks:** the model uses gender, race and postal code, which can be unfair or illegal to price on and may act as proxies for each other. Any real deployment should test the model without these features and check error rates across groups. Claim behaviour also changes over time, so predictions should be re-checked regularly.

## Limitations and next steps

- `GENDER`, `RACE` and `POSTAL_CODE` are sensitive features. Using them to price or judge customers can be unfair or illegal. A next step is to retrain without them and compare performance and error rates across groups.
- The decision threshold is the default 0.5. It could be tuned if missed claims cost more than false alarms.
- The data has no claim amounts or dates, so the project predicts whether a claim occurs, not how large it is.
- Possible extensions: SHAP explanations, probability calibration, and gradient boosting with hyperparameter tuning.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

Place the dataset CSV in a `data/` folder and update the file path in the first cells of the notebook.

## Tools

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn
