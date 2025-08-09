# Patient Outcome Prediction

The notebooks study death during follow up in 299 heart failure patients from the UCI clinical records cohort. The first step finds the column that leaks the outcome. Four classifiers are then compared under a rule that keeps the simplest one unless another wins by more than the noise, and the chosen model is tested on held out patients. A Cox survival model follows, and the last notebook scores three example patients. This is research on public data, and no number here should be used to decide or change anyone's care.

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)

## The question

The main question is which patients a clinic should call back first, given only what is known at enrollment, and it splits into smaller ones. Which column gives the outcome away, and by how much? Do ejection fraction and serum creatinine, the two inputs Chicco and Jurman (2020) found most useful, do as well as all eleven clinical columns? Does a random forest or gradient boosting beat logistic regression by more than one standard error? Are the predicted risks right on average, and would acting on those risks help a clinic more than calling everyone or no one? Does a survival model that uses the timing of deaths rank patients better than a classifier with the same inputs? What does the score say about one patient, and which measurements move it?

## The data

`data/heart_failure_clinical_records_dataset.csv` is the UCI Heart Failure Clinical Records cohort, 299 adults aged 40 to 95 treated at one hospital in Faisalabad, Pakistan, from April to December 2015. Each row holds eleven clinical measurements taken at enrollment, the days of follow up and whether the patient died during follow up. 96 patients died, a rate of 32.1%. Every notebook that fits a classifier holds out a fifth of the patients, stratified on death with seed 42, which leaves 239 to train on and 60 held out, including 19 deaths.

Because follow up time ends at death, it records the outcome a second time. Used alone it ranks deaths with an AUROC of 0.836, and it never enters a model. [DATA_SOURCES.md](DATA_SOURCES.md) covers the source and licence, what each column means, the audit of the file and the datasets that were considered and left out.

## Results

In the Hyperparameter Optimization notebook, four candidates run on the same 25 folds (five repeats of five folds) of the 239 training patients. The published two input logistic regression stays unless another candidate leads its mean CV AUROC by more than one standard error.

| Candidate | CV AUROC (mean ± sd) |
|---|---|
| Logistic regression on ejection fraction and log creatinine (shipped) | 0.7796 ± 0.0699 |
| Logistic regression on all eleven inputs | 0.7891 ± 0.0624 |
| Random forest, 400 trees | 0.7862 ± 0.0645 |
| Gradient boosting, 200 trees of depth 2 | 0.7606 ± 0.0622 |

The best candidate leads by only 0.0096, inside one standard error of 0.0140, so the two input model ships. Fold by fold, the eleven input model wins 13 of 25 folds and the forest 14, both within what a coin would give. Adding follow up time lifts the eleven input CV AUROC from 0.7891 to 0.8936, and that jump is the size of the leak.

For the held out test in the Model Evaluation and Interpretation notebook, the shipped model is wrapped in sigmoid calibration with five folds. Its threshold of 0.3292 maximizes Youden's J on out of fold predictions for the training patients.

| Measure on the 60 held out patients | Value |
|---|---|
| AUROC (95% bootstrap interval, 1,000 resamples) | 0.686 (0.529 to 0.825) |
| AUROC of the calibrated eleven input model | 0.750 |
| Paired difference, eleven input minus two input (2,000 resamples) | 0.064 (-0.037 to 0.184) |
| Average precision, against a death rate of 0.317 | 0.519 |
| Brier score | 0.195 |
| Deaths caught at the threshold | 11 of 19 |
| Deaths among the 22 flagged | 11 |

The held out deaths have a median creatinine of 1.2 mg/dL against 1.4 for the training deaths, so this split is on the unlucky side for a model built on creatinine. Out of fold risks are right on average, 32.0% predicted against 32.1% observed, with a calibration slope of 1.081. At every threshold from 18% to 60% the model beats both calling everyone back and calling no one. At 30% its net benefit of 0.151 compares with 0.030 for calling everyone.

The Survival Modeling with Cox Proportional Hazards notebook uses the same split.

| Model on the 60 held out patients | Concordance | AUROC |
|---|---|---|
| Cox, eleven covariates | 0.724 | 0.763 |
| Cox, two covariates | 0.642 | 0.693 |
| Classifier, two inputs | 0.622 | 0.686 |
| Classifier, eleven inputs | 0.697 | 0.750 |

With the same inputs, the Cox model leads by 0.02 to 0.03 in concordance. Going from two inputs to eleven adds 0.06 to 0.08, so the number of inputs matters more than the timing of deaths. The Cox hazard ratios are 1.40 per mg/dL of creatinine, 0.952 per point of ejection fraction and 1.039 per year of age. Ejection fraction, creatinine and sodium break the proportional hazards assumption. The ratios for ejection fraction and creatinine are both stronger after day 90 than before.

## The notebooks

Read the notebooks in this order. Each one reads the cohort from `data/` and rebuilds every model it needs with seed 42, so any notebook also runs on its own. Run times are from the committed run and vary with the load on the machine.

| Notebook | Question it answers | Run time |
|---|---|---|
| [Exploratory Data Analysis](notebooks/Patient_Outcome_Prediction_Exploratory_Data_Analysis_%28EDA%29.ipynb) | Who is in the cohort, does follow up time give the outcome away, where along each measurement does the risk sit, and which inputs move together? | about 15 seconds |
| [Feature Engineering](notebooks/Patient_Outcome_Prediction_Feature_Engineering.ipynb) | What does the log of the skewed lab values change, which columns separate deaths alone, how many inputs does a model need, and would a bend in ejection fraction help? | about 35 seconds |
| [Hyperparameter Optimization](notebooks/Patient_Outcome_Prediction_Hyperparameter_Optimization.ipynb) | Which candidate does the selection rule keep, how much of the ranking is fold noise, do the settings matter, and what would follow up time add? | about 80 seconds |
| [Model Evaluation and Interpretation](notebooks/Patient_Outcome_Prediction_Model_Evaluation_and_Interpretation.ipynb) | How does the shipped model do on the held out patients, are its risks right, where should the threshold sit, and which deaths does it miss? | about 25 seconds |
| [Survival Modeling with Cox Proportional Hazards](notebooks/Patient_Outcome_Prediction_Survival_Modeling_with_Cox_Proportional_Hazards.ipynb) | When do the deaths happen, what does each covariate do to the hazard, and does using the timing of deaths rank patients better? | about 15 seconds |
| [Scoring the Example Patients](notebooks/Patient_Outcome_Prediction_Scoring_the_Example_Patients.ipynb) | What risk, band and flag does each of three example patients get, which measurements move the score, and does it agree with similar patients in the cohort? | about 15 seconds |

## Quickstart

```bash
make setup       # uv sync --locked into .venv
make notebooks   # rerun all notebooks in place and keep the outputs
make check       # ruff, then execute every notebook without saving
```

The cohort is committed, so nothing needs the network after `make setup`. jupyterlab is not a dependency of the project. If it is installed in `.venv`, `uv run jupyter lab` opens the notebooks, and on a fresh setup `uv run --with jupyterlab jupyter lab` adds it for that session only. `make help` lists every target.

## Project structure

```text
Patient-Outcome-Prediction/
├── data/
│   └── heart_failure_clinical_records_dataset.csv   UCI cohort, 299 patients
├── notebooks/
│   ├── Patient_Outcome_Prediction_Exploratory_Data_Analysis_(EDA).ipynb
│   ├── Patient_Outcome_Prediction_Feature_Engineering.ipynb
│   ├── Patient_Outcome_Prediction_Hyperparameter_Optimization.ipynb
│   ├── Patient_Outcome_Prediction_Model_Evaluation_and_Interpretation.ipynb
│   ├── Patient_Outcome_Prediction_Survival_Modeling_with_Cox_Proportional_Hazards.ipynb
│   └── Patient_Outcome_Prediction_Scoring_the_Example_Patients.ipynb
├── .gitattributes
├── .gitignore
├── .pre-commit-config.yaml
├── DATA_SOURCES.md
├── Makefile
├── README.md
├── pyproject.toml
└── uv.lock
```

## Tech stack

| Part | Choice |
|---|---|
| Language | Python 3.12 and 3.13 |
| Environment | uv with `uv.lock`, `package = false` |
| Data | pandas, NumPy |
| Models and metrics | scikit-learn (logistic regression, random forest, gradient boosting, sigmoid calibration, permutation importance) |
| Survival analysis | lifelines (Kaplan Meier, log rank tests, Cox proportional hazards) |
| Statistics | SciPy |
| Plots | seaborn on matplotlib |
| Notebook execution | Jupyter through nbclient and ipykernel |
| Lint and format | ruff, pre-commit |

## Limitations and next steps

Every result comes from 299 patients at one hospital in one year, with nobody under 40 and no medication, comorbidity or socioeconomic columns. With 19 deaths in the held out split, its AUROC interval runs from 0.529 to 0.825, and single folds of the whole cohort range from 0.651 to 0.869 for the shipped model. This data cannot separate the two input and eleven input models. Over ten other splits the eleven input model scored higher on the held out patients in 8 of 10, which points to a small advantage for the larger model that the cohort is too small to confirm.

The model misses deaths whose two inputs look unremarkable, 12 of 30 out of fold misses among patients with an ejection fraction above 45%. Errors differ by sex and age by only a few deaths, too few for a fairness audit. Every pattern is an association in an observational cohort, and none shows what would change a patient's outcome. Why follow up ended for survivors is not recorded, and the Cox model's main covariates break its central assumption.

The first thing to test is age as a third input, since in the Feature Engineering notebook age adds about two thirds as much as ejection fraction. A spline on ejection fraction raised the two input CV AUROC from 0.7583 to 0.7762 but was chosen after looking at the data, so it needs testing on other patients. A second cohort, scored without retraining, would show whether any of these numbers survive another hospital.
