# Data sources

## UCI Heart Failure Clinical Records (`heart_failure_clinical_records_dataset.csv`)

| | |
|---|---|
| File | `data/heart_failure_clinical_records_dataset.csv`, 299 rows and 13 columns, 13,493 bytes with LF line endings, committed |
| Source | UCI Machine Learning Repository, dataset 519, https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records, zip at https://archive.ics.uci.edu/static/public/519/heart+failure+clinical+records.zip |
| What it is | Medical records of 299 adults with heart failure, treated at the Faisalabad Institute of Cardiology and the Allied Hospital in Faisalabad, Pakistan, from April to December 2015. Every column except `time` and `DEATH_EVENT` is measured at enrollment |
| Terms | CC BY 4.0, as the UCI page states. Redistribution and adaptation are allowed with attribution |
| Citation | Chicco, D. and Jurman, G. (2020). Machine learning can predict survival of patients with heart failure from serum creatinine and ejection fraction alone. BMC Medical Informatics and Decision Making 20, 16. https://doi.org/10.1186/s12911-020-1023-5 |
| Accessed | July 18, 2025, the licence read on the UCI page and the zip downloaded the same day |
| SHA 256 | `8e73886de77e8ccab902a616352ed596ef0b1db43c37bef14db0e68af1885037` |

Because the licence allows redistribution with the citation above, the CSV from the zip is committed unchanged and the notebooks run offline. The file holds no identifiers.

### Columns

Each notebook lowercases the column names when it reads the file, so the target appears as `death_event` in the code.

| Column | Meaning | Unit | Range in the cohort | Use in the models |
|---|---|---|---|---|
| `age` | age at enrollment | years | 40 to 95 | yes |
| `anaemia` | low red blood cells or hemoglobin | 0 or 1 | | yes |
| `creatinine_phosphokinase` | an enzyme released by damaged muscle, heart muscle included | mcg/L | 23 to 7,861 | yes, as a log |
| `diabetes` | diabetes recorded | 0 or 1 | | yes |
| `ejection_fraction` | share of blood the left ventricle pushes out per beat | % | 14 to 80 | yes, and in the two input model |
| `high_blood_pressure` | hypertension recorded | 0 or 1 | | yes |
| `platelets` | platelet count as the dataset records it | kiloplatelets/mL | 25,100 to 850,000 | yes |
| `serum_creatinine` | blood marker of kidney function | mg/dL | 0.5 to 9.4 | yes, as a log, and in the two input model |
| `serum_sodium` | blood sodium | mEq/L | 113 to 148 | yes |
| `sex` | recorded sex, 1 for male | 0 or 1 | | yes |
| `smoking` | smoker | 0 or 1 | | yes |
| `time` | days from enrollment to the end of follow up | days | 4 to 285 | never, it records the outcome |
| `DEATH_EVENT` | 1 if the patient died during follow up, otherwise 0 | 0 or 1 | | the target |

The shipped model uses only ejection fraction and the log of serum creatinine, while the eleven input candidates take the log of the two skewed lab values, scale the other continuous columns and pass the five yes or no columns through.

### Data audit

Counts are from the exploratory notebook.

| Check | Value |
|---|---|
| Patients and columns | 299 and 13 |
| Missing values | 0 |
| Deaths | 96, a rate of 32.1% |
| Men and women | 194 and 105, with death rates of 32.0% and 32.4% |
| Patients aged 70 or over | 77 |
| Median follow up, survivors and deaths | 172 and 44.5 days |
| Deaths within 30 days | 36.5% of the 96 |
| AUROC of shorter follow up alone | 0.836 |
| Distinct ejection fraction values | 17, with 254 of 299 patients on a multiple of five |
| Smokers who are men | 92 of 96 |

Follow up ends at death for a patient who died and at the last visit for a survivor. 87.5% of the 40 patients followed for 30 days or less died, against 5.0% of the 60 followed past 210 days, so the number of days restates the outcome and is never a model input. Only the Hyperparameter Optimization notebook adds it back, once, to measure the leak.

Ejection fraction takes only 17 distinct values, so the fifths of the cohort along it are partly single values. That explains part of the zigzag in its death rates.

### What the data cannot show

The cohort comes from one center in one year, with most patients in NYHA class III and IV and all of the cohort aged 40 to 95. Nothing here shows how a model would do on younger patients, other populations or current treatment.

The file has no medication, comorbidity or socioeconomic columns, and it records only three conditions. Every difference between groups is an association in an observational cohort, and none shows what would change a patient's outcome.

Why follow up ended for survivors is not recorded. If patients censored early were sicker than those followed long, the survival estimates are too high.

Because the cohort is small, most rates carry an interval 14 to 30 points wide, and the held out split holds only 19 deaths.

## Looked at and not used

* MIMIC-IV and eICU hold far larger heart failure cohorts but need credentialed access and a data use agreement, so neither can be committed to a public repository.
* Kaggle's Heart Failure Prediction (918 rows) predicts a heart disease diagnosis, a different question from death during follow up.
* No openly licensed Kenyan or East African heart failure outcome dataset could be found.
