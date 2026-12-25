# Diabetes Prediction and Risk Factor Analysis

Predicting whether a patient has diabetes from clinical, lifestyle and medical history data, and testing how much each group of features contributes.

**Headline result:** gradient boosting reached a test ROC-AUC of **0.959** (accuracy 94.1%, recall 91.3%) using all features. Without the blood tests (HbA1c and fasting blood sugar), the best model fell to an AUC of about **0.6**, only slightly better than guessing.

> **Data note:** the dataset appears to be synthetic. Most variables are spread evenly between a fixed minimum and maximum (for example age 20 to 90, HbA1c 4 to 10, total cholesterol 150 to 300), and well-known risk factors such as age and BMI show almost no link to the diagnosis. Conclusions describe this dataset, not real patients.

## Questions

1. How accurately can diabetes be predicted from the available data?
2. Which features are linked to a diabetes diagnosis, and which are not?
3. How much of the model's accuracy comes from blood test results?
4. Does a family history of diabetes raise the chance of diagnosis?

## Data

1,879 patients with 46 columns. No missing values and no duplicate rows. 40.0% of patients have a diabetes diagnosis (`Diagnosis` = 1).

| Group | Features |
|---|---|
| Demographics | Age, Gender, Ethnicity, SocioeconomicStatus, EducationLevel |
| Lifestyle | BMI, Smoking, AlcoholConsumption, PhysicalActivity, DietQuality, SleepQuality |
| Medical history | FamilyHistoryDiabetes, GestationalDiabetes, PolycysticOvarySyndrome, PreviousPreDiabetes, Hypertension |
| Vitals and labs | SystolicBP, DiastolicBP, FastingBloodSugar, HbA1c, SerumCreatinine, BUNLevels, four cholesterol measures |
| Medications | AntihypertensiveMedications, Statins, AntidiabeticMedications |
| Symptoms | FrequentUrination, ExcessiveThirst, UnexplainedWeightLoss, FatigueLevels, BlurredVision, SlowHealingSores, TinglingHandsFeet |
| Environment and care | HeavyMetalsExposure, OccupationalExposureChemicals, WaterQuality, MedicalCheckupsFrequency, MedicationAdherence, HealthLiteracy, QualityOfLifeScore |
| Target | Diagnosis (1 = diabetes, 0 = no diabetes) |

Dataset source: add the link here. The numeric codes for gender, ethnicity, socioeconomic status and education level are not decoded in this project.

## Approach

1. **Audit and clean.** Checked for missing values and duplicates (none). Dropped `PatientID` (an identifier) and `DoctorInCharge` (every value is "Confidential").
2. **Explore.** Summary statistics for every feature, and the correlation of each feature with the diagnosis.
3. **Two feature sets.** *All features*, and a *screening* set without `HbA1c`, `FastingBloodSugar` and `AntidiabeticMedications`. The screening set shows how well diabetes can be predicted without lab results or treatment information.
4. **Three models.** Logistic regression (with feature scaling), random forest (200 trees) and gradient boosting.
5. **Evaluate.** One stratified 80/20 train/test split shared by all models, scored on the test set. Stability was checked with 5-fold cross-validation on the training data only.
6. **Family history test.** Chi-square test and odds ratio.

## Results

Test set scores:

| Features | Model | AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| All | Logistic regression | 0.919 | 0.864 | 0.841 | 0.813 | 0.827 |
| All | Random forest | **0.961** | 0.920 | **0.948** | 0.847 | 0.894 |
| All | **Gradient boosting** | 0.959 | **0.941** | 0.938 | **0.913** | **0.926** |
| Screening | Logistic regression | **0.611** | 0.633 | 0.570 | 0.327 | 0.415 |
| Screening | Random forest | 0.586 | 0.601 | 0.500 | 0.173 | 0.257 |
| Screening | Gradient boosting | 0.595 | 0.633 | 0.581 | 0.287 | 0.384 |

Cross-validated AUC (training data, 5 folds):

| Features | Logistic regression | Random forest | Gradient boosting |
|---|---|---|---|
| All | 0.898 ± 0.014 | 0.951 ± 0.009 | 0.957 ± 0.018 |
| Screening | 0.577 ± 0.033 | 0.548 ± 0.026 | 0.554 ± 0.021 |

- **Best model: gradient boosting.** Random forest and gradient boosting are tied on AUC, but gradient boosting has the best accuracy, recall and F1, so it misses the fewest diabetic patients. Cross-validation agrees with the test scores, so overfitting is not a concern.
- **Blood tests carry most of the signal.** Removing HbA1c, fasting blood sugar and diabetes medication drops the AUC from about 0.96 to about 0.6, and recall falls to between 17% and 33%.
- **With weak signal, the simplest model wins.** On the screening set, logistic regression scores highest, while the more flexible models do no better than guessing, which suggests they are fitting noise.

## What is linked to diabetes

Correlation of each feature with the diagnosis:

| Feature | Correlation |
|---|---|
| FastingBloodSugar | 0.452 |
| HbA1c | 0.431 |
| FrequentUrination | 0.152 |
| Hypertension | 0.132 |
| ExcessiveThirst | 0.074 |
| UnexplainedWeightLoss | 0.061 |
| All other features | between -0.05 and 0.06 |

**Family history of diabetes**

| Family history | Patients | Diabetes rate |
|---|---|---|
| No | 1,431 | 38.7% |
| Yes | 448 | 44.2% |

The rate is 5.5 percentage points higher with a family history. The odds ratio is 1.25 and the chi-square p-value is 0.044, so the effect is small and only just statistically significant.

## Business impact

**Decision supported:** how a clinic or public-health team screens for diabetes.

- **Prioritise blood tests over questionnaires.** Lifestyle, history and demographic information alone barely predicted diabetes in this data (AUC about 0.6). A screening programme based only on a questionnaire would miss most cases, while including HbA1c and fasting blood sugar gives an AUC of 0.96.
- **Symptoms are a useful second signal.** Frequent urination and hypertension had the strongest links after the blood tests, so patients reporting them are reasonable candidates for early testing.
- **Family history is a small risk marker.** It raises the odds by about 25%, which can help prioritise who is tested first but should not be used on its own.

## Limitations

- The dataset appears synthetic, so the weak effect of factors like age and BMI should not be taken as medical evidence.
- Category codes (gender, ethnicity, socioeconomic status, education) are not decoded.
- Accuracy depends heavily on the two blood tests, which are the same tests used to diagnose diabetes, so the full-feature model is not a true "early prediction" model.
- The test set is small (about 376 patients), so scores can move by a point or two on a different split.
- Possible next steps: hyperparameter tuning, SHAP explanations, and checking calibration of the predicted probabilities.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook diabetes-analysis.ipynb
```

Place the dataset CSV in a `data/` folder and update the file path in the first cell of the notebook.

## Tools

Python, pandas, scikit-learn, Matplotlib, Seaborn, SciPy
