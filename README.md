# Hospital readmission risk and follow-up prioritization

**With 1,980 follow-up slots, which discharges would a model flag for review?** In a retrospective comparison, XGBoost identified 527 recorded readmissions within 30 days. Ranking by prior inpatient visits identified 466 at the same workload.

**[Open the live Streamlit dashboard](https://readmission-priority.streamlit.app/)**

In **Capacity simulator**, move the slider from 10% to 20% to see how precision and recall change on the development set. Open **Test result** for the fixed 10% comparison on patients held out of training. **Model and SQL** shows the model scores and ranking query.

[Analysis notebook](Start-Here.ipynb) · [SQL queries](sql/) · [Model training](train.py) · [Methods](METHODS.md) · [Aggregate results](results/)

![Results on 19,802 stays from patients held out of model training](assets/test-results.png)

## Explore offline

1. Download the repository ZIP and extract the folder. Open **Readmission-Priority.html** in a browser to explore how changing the follow-up capacity affects precision and recall.
2. Select **Test results** to compare the three ranking strategies at a fixed 10% capacity. The charts use aggregate results and work offline.
3. Open **Readmission-Lab.html** to explore score thresholds, calibration and feature contributions. The [notebook](Start-Here.ipynb) walks through the SQL cohort, model comparison and follow-up simulation.

The analysis uses historical UCI diabetes encounters for education. Each slot represents one discharge. A person may have multiple discharges. The project does not estimate how many readmissions could have been prevented.

## Results at one fixed workload

Among 19,802 held-out stays from 13,998 patients, 2,216 had a recorded return in fewer than 30 days. Rounding 10% down gives 1,980 slots for every strategy.

| Ranking | Early returns identified | Selected without an early return | Precision | Recall | Lift over random |
| --- | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 527 | 1,453 | 26.6% | 23.8% | 2.38× |
| Prior inpatient visits | 466 | 1,514 | 23.5% | 21.0% | 2.10× |
| Random selection, expectation | 221.6 | 1,758.4 | 11.2% | 10.0% | 1.00× |

The model identified **61 more** early returns at the same workload. It still missed **1,689**. A recorded return after a selected discharge does not mean a call could have prevented it. The dataset has no randomized follow-up assignments or measured treatment effects.

The model's 527 hits divided by 1,980 slots gives precision. Dividing by 2,216 actual early returns gives recall. Dividing precision by the overall test return rate gives lift. The random row uses the exact expected count, 1,980 × 2,216 / 19,802. All percentages use unrounded inputs.

### Why the original dashboard shows different numbers

The original experiment used a score cutoff of 0.13, selected by validation F1. It flagged 5,595 test stays, more than the 1,980 available slots here. A score cutoff fixes the minimum score. A capacity limit fixes the number of slots. Both use the same fitted model.

The interactive curve uses 79,541 development stays with 9,098 early returns. At 10%, those 7,954 slots identify 2,104 returns with the model versus 1,887 by history. These counts differ from the test results because the cohorts differ. The browser explores 1–50% and Streamlit covers 1–100%. The 10% test comparison stays fixed.

## Run locally

Python 3.12 is recommended. Extract the entire ZIP first. In VS Code, use **File → Open Folder** and choose the directory containing this README. Run the following in its terminal. The first package installation needs internet. The repository includes aggregate results. The tests and dashboards use these results offline. Running the training script or executing the notebook downloads the source archive from UCI on first use and verifies the CSV checksum.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### macOS or Linux

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m streamlit run app.py
```

The local dashboard uses saved aggregate results. Open the localhost address printed in the terminal. Press Ctrl+C to stop. The HTML files need no Python setup.

### Reproduce the experiment

Use the same environment. On Windows run `.\.venv\Scripts\python.exe train.py` and on macOS or Linux run `.venv/bin/python train.py`. This rebuilds both HTML files and overwrites the generated results. The script uses SQLite in memory by default. It trains logistic regression and XGBoost, selects by mean average precision, scores the held-out patients and runs 2,000 paired bootstrap samples. Run the tests again afterward.

To refresh the reports after editing only their templates, run `python report.py` in the activated environment. For the notebook, select the same interpreter as your Python kernel and install JupyterLab or ipykernel if needed. The optional MySQL 8 setup is in [METHODS.md](METHODS.md). It needs permission to create temporary tables. SQLite is the verified database path for this build.

## What the experiment measures

- **Cohort.** SQL filters out 2,423 stays ending in death or hospice. The remaining 99,343 stays belong to 69,990 patients. The target is the recorded UCI label `<30`. The `>30` and `NO` labels count as zero.
- **Prediction time.** The 14 features are assumed available by discharge. Moving prediction earlier would require removing fields that become known later. No identifiers or outcome columns enter the model.
- **Patient grouping.** The original experiment set aside 20% of patients for testing. The development set uses three patient-grouped folds. All preprocessing is fitted inside each fold. The extension reuses the original holdout at one fixed 10% capacity, so this is an internal comparison on a previously examined cohort. It still needs fresh external validation.
- **Validation.** Mean average precision was 0.2175 for XGBoost and 0.2127 for logistic regression. This is a small gap. The selected model's test average precision was 0.219, compared with 0.112 for a constant score. Test ROC AUC was 0.659. The follow-up simulation compares the selected model against a prior-visit rule.
- **Ranking.** The top K discharges are selected from the full evaluation cohort in a single batch. This is a retrospective approximation because the data have no exact dates for modelling a daily queue. The history rule uses the actual count of prior inpatient stays in the previous year. It does not collapse counts of three or more into a single group. That grouping is used only in the descriptive chart.
- **Statistics.** The observed difference in recall was 2.75 percentage points, with a 95% percentile interval of 1.21 to 4.05 points. The paired bootstrap samples whole test patients with replacement and reuses each person's multiplicity across both policies. Each draw refills both queues up to 10% of the resampled stays. The model, scores and tie order stay fixed. The interval measures variation across sampled patients and excludes model refitting uncertainty. A two-sided, null-centred bootstrap check of zero recall difference is saved in `comparison.p_two_sided`. This is an approximate exploratory check, conditional on the selected model.
- **Limits.** Records cover 1999–2008. The dataset may miss returns elsewhere and may include planned returns or transfers. It lacks dates and hospital identifiers needed to validate across time or sites. Predictions cannot show that an intervention works. A credible evaluation would need more recent data and a comparison of care strategies.

### Could a different tie-break change the result?

There are 1,444 stays with exactly two prior inpatient visits competing for 674 remaining slots. Among the tied stays, 236 have early returns. Selecting all higher counts first already identifies 354 returns. The expected total using a fair lottery is 354 + 674 × 236 / 1,444 = **464.2**. The fixed seed identified 466. An exact hypergeometric calculation gives a central 95% range of **450 to 478** for this lottery alone. This check varies the tie order on the same data. The patient bootstrap above measures a different source of uncertainty.

## Code map

| File | Purpose |
| --- | --- |
| `data_access.py` | Check the UCI archive and load selected fields using bound SQL parameters |
| `sql/01_stage.sql` through `sql/04_label_check.sql` | Stage, filter, aggregate and verify the target |
| `sql/05_priorities.sql` | Compute two independent rankings using ROW_NUMBER |
| `train.py` | Train, validate, compare and explain the models |
| `prioritization.py` | Fill the queues, compute metrics, check ties and bootstrap patients |
| `results/capacity.csv` | Three policies at each of 100 development budgets and one fixed test budget |
| `results/capacity.json` | Store all comparisons and the uncertainty checks |
| `app.py` | Run the Streamlit dashboard on the saved aggregate results |
| `report.py` | Build the standalone reports from HTML templates and aggregate results |
| `tests/` | Check cohort rules, leakage controls, rankings, bootstrap logic, reported counts and the app |
| `METHODS.md` | Review the original classification study and optional MySQL instructions |

## Source and attribution

Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). [Diabetes 130-US Hospitals for Years 1999–2008](https://doi.org/10.24432/C5230J). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The project adds filters, derived labels, models, aggregate results and visualizations. The source archive is excluded from Git. If automatic download fails, save the [original archive](https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip) locally at `data/uci.zip`.

The research question was inspired by [Kaiser Permanente Northern California's Transitions Program](https://divisionofresearch.kaiserpermanente.org/reduced-readmitted-patients/). This student project uses independent UCI data and does not reproduce the program's scoring system or estimate its impact.
