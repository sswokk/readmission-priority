"""Local Streamlit companion. No network, raw health data or live scoring required."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Readmission Lab", page_icon="📊", layout="wide")
cap = json.loads((ROOT/"results/capacity.json").read_text(encoding="utf-8"))
run = json.loads((ROOT/"results/results.json").read_text(encoding="utf-8"))
names = {"model":cap["name"], "history":"Prior stays", "random":"Random (expected)"}


def show_results(point, section):
    policies = point["policies"]
    m, h = policies["model"], policies["history"]
    c = st.columns(4)
    c[0].metric("Follow-up slots", f"{point['k']:,}")
    c[1].metric("Early returns found", f"{m['found']:,}",
                f"{m['found']-h['found']:+,} vs prior stays", delta_color="off")
    c[2].metric("Precision", f"{m['precision']:.1%}")
    c[3].metric("Recall", f"{m['recall']:.1%}")
    rows = [{"Strategy":names[key], "Slots":point["k"], "Returns found":s["found"],
             "False flags":s["no_return"], "Missed":s["missed"],
             "Precision":s["precision"], "Recall":s["recall"], "Lift":s["lift"]}
            for key, s in policies.items()]
    df = pd.DataFrame(rows)
    view = df.copy()
    for col in ["Precision", "Recall"]:
        view[col] = view[col].map("{:.1%}".format)
    for col in ["Returns found", "False flags", "Missed"]:
        view[col] = view[col].map(lambda v: f"{v:,.1f}".removesuffix(".0"))
    view["Lift"] = view.Lift.map("{:.2f}×".format)
    st.dataframe(view, hide_index=True, width="stretch")
    st.caption("Random selection is an expectation. Lift compares precision with the overall return rate. "
               "A false flag is a selected stay with no recorded early return.")
    st.download_button("Download comparison", df.to_csv(index=False),
                       file_name=f"{section}-{point['pct']}pct.csv", mime="text/csv", key=section)


st.title("Readmission risk and follow-up capacity")
st.write("If only a fraction of discharges can receive follow-up, which ranking finds more recorded returns in under 30 days?")
st.caption("Historical simulation • UCI diabetes encounters, 1999–2008 • Educational use only")
live, locked, explain = st.tabs(["Capacity simulator", "Test result", "Model and SQL"])
with live:
    st.subheader("Explore the development set")
    st.write("Each score was computed by a model trained on other patients. Each discharge uses one slot.")
    pct = st.slider("Follow-up capacity as a share of discharges", 1, 100, 10, format="%d%%")
    pt = cap["dev"][pct-1]
    show_results(pt, "development")
    st.subheader("What happens as capacity increases?")
    metric = st.radio("Compare strategies by", ["Recall", "Precision"], horizontal=True)
    chart = pd.DataFrame([{"Capacity (%)":p["pct"],
                           **{name:100*p["policies"][key][metric.lower()] for key,name in names.items()}}
                          for p in cap["dev"]])
    st.line_chart(chart, x="Capacity (%)", y=list(names.values()), y_label=metric+" (%)",
                  color=["#007360", "#bc542f", "#697990"], height=310)
    st.caption("Recall measures the share of all early returns identified. "
               "Precision measures the share of selected stays that were followed by an early return.")
with locked:
    q, ci = cap["fixed"], cap["comparison"]
    st.subheader(f"One fixed test budget of {q['pct']}%")
    st.write(f"{q['n']:,} discharges from {run['test']['patients']:,} held-out patients. "
             "Changing the simulator leaves these results unchanged.")
    show_results(q, "heldout")
    st.info(f"Recall difference between {cap['name']} and the prior-stay rule was "
            f"{100*ci['delta']:.2f} percentage points. The 95% interval was "
            f"{100*ci['low']:.2f} to {100*ci['high']:.2f} using {ci['draws']:,} paired patient bootstrap samples.")
    st.write("Both rankings were evaluated on the same resampled patients, with each patient’s stays kept together. "
             "The interval conditions on the fitted model and tie-break lottery.")
    st.write("Observed returns measure how well the ranking worked. An intervention study would be needed to estimate the benefit of calls.")
with explain:
    st.subheader("Model choice")
    st.write("The target is an early return after discharge. We selected the higher mean average precision across three patient-grouped validation folds.")
    st.dataframe(pd.DataFrame([{"Model":m["name"], "Mean AP":m["cv_ap"],
                                **{f"Fold {j+1}":v for j,v in enumerate(m["fold_ap"])}} for m in run["cv"]]),
                 hide_index=True, width="stretch")
    st.caption(f"Test average precision {run['metrics']['ap']:.3f} • Constant baseline {run['baseline']['ap']:.3f} • ROC AUC {run['metrics']['auc']:.3f}")
    st.subheader("What influenced the model?")
    st.caption(f"{run['method']} • Mean absolute contribution on the log-odds scale. Associations do not establish causation.")
    effects = pd.DataFrame([{"Feature":k, "Magnitude":v} for k,v in run["effects"].items()])
    st.bar_chart(effects,x="Feature",y="Magnitude",horizontal=True,sort="-Magnitude",color="#007360",height=430)
    st.subheader("SQL ranking")
    st.code((ROOT/"sql/05_priorities.sql").read_text(encoding="utf-8"),language="sql")
    st.write("ROW_NUMBER gives every stay one unique position in each list. A fixed random permutation resolves ties independently of outcomes.")
    st.caption("The data lack dates and site identifiers. Results on these held-out patients cannot establish performance in new hospitals or years.")
st.divider()
st.caption("Data from [Clore et al., UCI (2014)](https://doi.org/10.24432/C5230J), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cohort filtering, modelling and analysis added.")
