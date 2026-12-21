# Car Insurance Claim Prediction

Predicting whether a car insurance customer will file a claim, and finding which customer and vehicle factors drive claim risk.

**Result:** logistic regression reached a test ROC-AUC of **0.893** (5-fold cross-validated AUC 0.903 ± 0.010) and caught **86%** of real claims.

## Problem

Insurers need to estimate which customers are more likely to claim so they can price policies and manage risk. This project builds a classifier for the binary target `OUTCOME` (claim or no claim) and explains what the model learned.

## Data

Customer records with demographics, driving history and vehicle details. The test set held out 2,000 records. Dataset source: add the link here (for example, the Kaggle page you downloaded it from).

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
