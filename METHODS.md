# Explaining 30-day hospital readmissions

How well can information available at discharge identify hospital stays followed by a recorded return in less than 30 days? This is a retrospective data science project on historical UCI diabetes encounters. It is an educational experiment with no clinical use.

## Start in the browser

Extract the project and open **Readmission-Lab.html** in Edge, Chrome or Firefox. It works offline and displays only aggregate results.

1. Choose **SQL practice**. The initial expression counts both early and later returns. Change the condition until it counts exactly 11,314 early returns. Write the full CASE expression from memory, then compare it with `sql/02_cohort.sql`.
2. In **Threshold lab**, try 0.50, then reset to 0.13. Say what happens to the number of false alarms and the fraction of actual early returns caught. The slider uses development predictions. The test result stays fixed.
3. Answer the questions in **Interview** before opening the explanations. Start with why several rows can belong to one patient.

**Start-Here.ipynb** expands this into eight steps. It includes saved outputs, SQL exercises and a walkthrough of model selection. Steps 4–8 read the recorded experiment, so the notebook runs without retraining.

## Run the project

The updated training script also performs the follow-up simulation. Its results and interpretation are in [README.md](README.md).

The repository includes the results and reports. Training and notebook execution download the source data on first use. Use Python 3.12 and run commands in the folder containing this file. Internet access is needed for the initial package installation. The default path runs SQL in a temporary SQLite database with no server setup.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe report.py
```

To run the notebook, install JupyterLab in the same environment. These two commands are optional.

```powershell
.\.venv\Scripts\python.exe -m pip install jupyterlab
.\.venv\Scripts\python.exe -m jupyter lab Start-Here.ipynb
```

### macOS or Linux

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python train.py
.venv/bin/python report.py
```

### Run the same SQL on MySQL 8

Use a local MySQL 8 server, an existing database and an account with permission to create temporary tables in it. If you need a new database and have permission, run the following in MySQL Workbench.

```sql
CREATE DATABASE IF NOT EXISTS readmission_lab;
```

Set your account name in PowerShell and let the script prompt for your password. You can also set MYSQL_HOST, MYSQL_PORT and MYSQL_DATABASE if your settings differ from 127.0.0.1, 3306 and readmission_lab.

```powershell
$env:MYSQL_USER = "your_account"
.\.venv\Scripts\python.exe train.py --db mysql
.\.venv\Scripts\python.exe report.py
```

The Python process owns the temporary tables. Each batch of scores gets its own connection and ranking table. A second Workbench session cannot see them. The tables disappear when the connection closes. Running training replaces the aggregate results in this project folder. The training command now refreshes both HTML reports automatically.

## What the code does

| File | What to look for |
| --- | --- |
| data_access.py | Check the input CSV checksum, preserve the literal A1C category None, and insert rows using bound parameters. |
| sql/01_stage.sql | Create a temporary table with one row per encounter. The same patient can have several encounters. |
| sql/02_cohort.sql | Exclude discharges ending in death or hospice. Map the UCI label `<30` to 1, and `>30` and `NO` to 0. |
| sql/03_history.sql | Join eligible encounters to distinct development patients. Group by prior inpatient visits with CASE, COUNT and SUM. |
| sql/04_label_check.sql | Check the positive count against the three original labels. |
| train.py | Split by patient, fit two pipelines, select a model and cutoff, compute metrics and verify explanations. |
| report.py and template.html | Generate a standalone HTML report from results/results.json. |
| tests/test_readmission.py | Test SQL, feature exclusions, patient separation, threshold ties and consistency of the saved results. |

### Study design

- **Prediction time.** At discharge, 14 inputs are assumed available. These include prior visits, diagnoses, length of stay and discharge destination. An admission-time model would need a different feature set.
- **Scope.** Of 101,766 stays, 2,423 were excluded using discharge codes 11, 13, 14, 19, 20 and 21. The remaining 99,343 stays include 69,990 patients. Repeated stays count separately.
- **Leakage controls.** Patient ID groups the rows. Both IDs and all outcome fields stay out of the features. A seeded group split reserves 13,998 patients for testing, leaving 55,992 for development. Nobody appears in both sets. Each fold fits its own preprocessing.
- **Model selection.** Compare logistic regression and XGBoost on the same three patient-grouped development folds. Average precision rewards ranking early returns above other stays. XGBoost had a small lead, 0.2175 versus 0.2127. The result alone cannot establish a reliable advantage across other samples.
- **Threshold.** Each development stay gets a score from a model trained without that patient. On these pooled predictions, 0.13 maximised F1 among 100 cutoffs from 0.01 to 1.00. F1 balances precision and recall. Any practical decision would also need error costs and capacity constraints.
- **Final evaluation.** Refit the selected pipeline on all development patients. Evaluate the fixed rule on 19,802 stays from unseen patients. The CSV for validation thresholds supports exploration. The test threshold table is a diagnostic record. Using it to select a new cutoff would compromise this test.
- **Explanation.** TreeSHAP contributions are computed on the raw log-odds scale. For each stay, signed contributions from the one-hot columns of a field are added before taking the absolute value. The chart averages these magnitudes across stays. The code verifies that the sum of contributions plus the base value reproduces each prediction after applying the logistic function. Feature importance cannot show causation.

### Results you should be able to explain

| Held-out measure | Result |
| --- | ---: |
| Recorded early returns | 2,216 of 19,802 |
| Correctly flagged returns | 1,052 |
| Missed returns | 1,164 |
| False alarms | 4,543 |
| Correct negatives | 13,043 |
| Precision | 18.8% |
| Recall | 47.5% |
| Average precision | 0.219 |
| Constant-score average precision | 0.112 |
| ROC AUC | 0.659 |

**Why accuracy can mislead.** Predicting no early returns for every stay gets 88.8% accuracy and misses every positive. At the chosen cutoff, the model catches nearly half the returns, but most flagged stays have no recorded early return. The false alarms are a major limitation.

**What the SQL adds.** Among development stays, the early return rate was 8.59% for zero prior inpatient visits and 26.23% for three or more. Check the denominators in results/history.csv. These rates describe groups of stays. They do not show that more visits caused a later return.

**Limits.** The source covers 1999–2008. Recorded readmission may miss returns elsewhere and may include planned care or transfers. This extract lacks the dates and hospital identifiers needed to test on future periods or separate hospitals. No external validation or clinical deployment was performed. The capacity extension in README.md resamples whole patients to quantify uncertainty in the difference between rankings.

## Dataset and attribution

Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). [Diabetes 130-US Hospitals for Years 1999–2008](https://doi.org/10.24432/C5230J) [Dataset]. UCI Machine Learning Repository. Licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

The loader caches the original dataset at `data/uci.zip` from the [UCI source archive](https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip). This project selects fields, filters stays, derives an outcome, trains models and presents aggregate findings. If the archive is absent, the loader fetches it from UCI and checks the SHA-256 digest of diabetic_data.csv against the value in data_access.py. The included .gitignore keeps the source data and local environment out of version control.
