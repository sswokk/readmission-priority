"""Reproduce the 30-day readmission experiment. Run python train.py --help."""
import os
for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "2"
import argparse
from contextlib import closing
import json
import platform

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_access import ROOT, raw_data, cohort, connect, history, query

from prioritization import simulate, export

SEED = 42
OUT = ROOT / "results"
NUMERIC = ["time_in_hospital", "num_lab_procedures", "num_procedures",
           "num_medications", "number_outpatient", "number_emergency",
           "number_inpatient", "number_diagnoses"]
CATEGORICAL = ["age_band", "admission_type", "discharge_code", "a1c", "insulin", "diabetes_med"]
FEATURES = NUMERIC + CATEGORICAL
CANDIDATES = ["Logistic regression", "XGBoost"]
GRID = np.arange(1, 101) / 100


def make_pipeline(name):
    # Encode unordered integer codes as categories, never continuous values.
    transform = ColumnTransformer([
        ("numeric", StandardScaler() if name == CANDIDATES[0] else "passthrough", NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ], sparse_threshold=0.0)
    if name == CANDIDATES[0]:
        model = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    elif name == CANDIDATES[1]:
        model = xgb.XGBClassifier(n_estimators=140, learning_rate=0.05, max_depth=4,
                                  min_child_weight=15, tree_method="hist",
                                  objective="binary:logistic", eval_metric="logloss",
                                  n_jobs=2, random_state=SEED)
    else:
        raise ValueError(name)
    return Pipeline([("encode", transform), ("model", model)])


def split_patients(df):
    split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    i, j = next(split.split(df, groups=df.patient_nbr))
    train, test = df.iloc[i].reset_index(drop=True), df.iloc[j].reset_index(drop=True)
    assert set(train.patient_nbr).isdisjoint(test.patient_nbr)
    return train, test


def threshold_counts(y, p):
    """Each row contains TP, FP, FN, TN in that order."""
    positive = np.asarray(y) == 1
    rows = []
    for t in GRID:
        flagged = np.asarray(p) >= t
        rows.append([int(sum_.sum()) for sum_ in (flagged & positive, flagged & ~positive,
                                                  ~flagged & positive, ~flagged & ~positive)])
    return rows


def scores(row):
    tp, fp, fn, tn = row
    return dict(precision=tp / max(1, tp+fp), recall=tp / max(1, tp+fn),
                f1=2*tp / max(1, 2*tp+fp+fn), accuracy=(tp+tn) / (tp+tn+fp+fn))


def validation(train):
    x, y, group = train[FEATURES], train.early_return, train.patient_nbr
    folds = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
                 .split(x, y, group))
    oof, summary = {}, []
    for name in CANDIDATES:
        prob = np.full(len(y), np.nan)
        fold_ap = []
        for fit_idx, val_idx in folds:
            assert set(group.iloc[fit_idx]).isdisjoint(group.iloc[val_idx])
            pipeline = make_pipeline(name).fit(x.iloc[fit_idx], y.iloc[fit_idx])
            prob[val_idx] = pipeline.predict_proba(x.iloc[val_idx])[:, 1]
            fold_ap.append(float(average_precision_score(y.iloc[val_idx], prob[val_idx])))
        assert np.isfinite(prob).all()
        oof[name] = prob
        result = dict(name=name, fold_ap=fold_ap, cv_ap=float(np.mean(fold_ap)))
        print("Validation:", result, flush=True)
        summary.append(result)
    winner = max(summary, key=lambda m: m["cv_ap"])["name"]
    rows = threshold_counts(y, oof[winner])
    # Illustrative objective, locked BEFORE examining the held-out labels.
    index = max(range(len(rows)), key=lambda i: scores(rows[i])["f1"])
    return winner, index, summary, rows, oof[winner]


def explain(pipe, x, name):
    """Describe the scale of each original field's contribution to the raw logit."""
    prep, fitted = pipe.named_steps["encode"], pipe.named_steps["model"]
    z = prep.transform(x)
    if name == "XGBoost":
        # TreeSHAP: last column is the common bias term, not an input.
        phi = fitted.get_booster().predict(xgb.DMatrix(z), pred_contribs=True)
        bias, terms = phi[:, -1], phi[:, :-1]
        method = "TreeSHAP"
    else:
        terms = z * fitted.coef_[0]
        bias, method = fitted.intercept_[0], "Linear contributions"
    p = 1 / (1 + np.exp(-(bias + terms.sum(axis=1))))
    np.testing.assert_allclose(p, pipe.predict_proba(x)[:, 1], atol=1e-5)
    # Sum signed dummy terms inside each field before taking an absolute value.
    sizes = [1]*len(NUMERIC) + [len(c) for c in prep.named_transformers_["categorical"].categories_]
    assert sum(sizes) == terms.shape[1]
    effect, start = {}, 0
    for field, size in zip(FEATURES, sizes):
        effect[field] = float(np.abs(terms[:, start:start+size].sum(axis=1)).mean())
        start += size
    return method, dict(sorted(effect.items(), key=lambda item: -item[1]))


def describe(data):
    return dict(n=len(data), patients=int(data.patient_nbr.nunique()),
                events=int(data.early_return.sum()), rate=float(data.early_return.mean()))


def run(engine="sqlite"):
    OUT.mkdir(exist_ok=True)
    raw = raw_data()
    print(f"Loading {len(raw):,} stays via {engine}", flush=True)
    with closing(connect(engine)) as db:
        eligible = cohort(db, raw)
        assert len(eligible) == 99343 and eligible.early_return.sum() == 11314
        labels = query(db, "04_label_check.sql").set_index("readmitted").stays.to_dict()
        assert sum(labels.values()) == len(eligible)
        assert labels["<30"] == eligible.early_return.sum()
        train, test = split_patients(eligible)
        by_history = history(db, train)
    by_history.to_csv(OUT/"history.csv", index=False)
    winner, selected, cv, validation_grid, oof = validation(train)
    print(f"Frozen candidate: {winner}, cutoff {GRID[selected]:.2f}", flush=True)
    # Only the chosen model is fitted again and evaluated on the test patients.
    model = make_pipeline(winner).fit(train[FEATURES], train.early_return)
    x, y = test[FEATURES], test.early_return.to_numpy()
    p = model.predict_proba(x)[:, 1].astype(float)
    grid = threshold_counts(y, p)
    method, effects = explain(model, x, winner)
    test_metrics = dict(ap=float(average_precision_score(y, p)), auc=float(roc_auc_score(y, p)),
                        brier=float(brier_score_loss(y, p)), **scores(grid[selected]))
    baseline = dict(ap=float(y.mean()), auc=0.5, accuracy=float(1-y.mean()),
                    brier=float(brier_score_loss(y, np.full(len(y), train.early_return.mean()))))
    # Fixed ranges capture how often observed events match the model scores.
    calibration = []
    for lo, hi in zip([0, .05, .10, .15, .20, .30], [.05, .10, .15, .20, .30, 1.01]):
        keep = (p>=lo) & (p<hi)
        if keep.any():
            calibration.append(dict(low=lo, high=min(hi,1), n=int(keep.sum()),
                                    predicted=float(p[keep].mean()), observed=float(y[keep].mean())))
    result = dict(seed=SEED, engine=engine, features=FEATURES, winner=winner,
                  versions=dict(python=platform.python_version(), pandas=pd.__version__,
                                numpy=np.__version__, sklearn=sklearn.__version__, xgboost=xgb.__version__),
                  source_rows=len(raw), source_patients=int(raw.patient_nbr.nunique()),
                  excluded=len(raw)-len(eligible), cohort=describe(eligible), label_counts=labels,
                  train=describe(train), test=describe(test), patient_overlap=0,
                  cv=cv, cutoff=float(GRID[selected]), validation_grid=validation_grid,
                  counts=grid, metrics=test_metrics, baseline=baseline, calibration=calibration,
                  method=method, effects=effects, history=by_history.to_dict("records"))
    (OUT/"results.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    for title, rows in [("validation", validation_grid), ("test", grid)]:
        table = pd.DataFrame(rows, columns=["tp", "fp", "fn", "tn"])
        table.insert(0, "cutoff", GRID)
        table["locked"] = table.cutoff == GRID[selected]
        table.join(pd.DataFrame(list(map(scores, rows)))).to_csv(OUT/f"{title}_thresholds.csv", index=False)
    print("Test metrics:", test_metrics, flush=True)
    comparison = simulate(train, oof, test, p, engine, winner)
    export(comparison)
    print("Fixed capacity:", comparison["fixed"])
    print("Paired bootstrap:", comparison["comparison"])
    from report import render
    render()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", choices=["sqlite", "mysql"], default="sqlite")
    run(parser.parse_args().db)
