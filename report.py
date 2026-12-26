"""Build both standalone HTML reports from aggregate results."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def write_report(source, target, marker, data):
    template = (ROOT/source).read_text(encoding="utf-8")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    assert template.count(marker) == 1
    (ROOT/target).write_text(template.replace(marker, payload), encoding="utf-8")
    print("Generated", target)


def render():
    experiment = json.loads((ROOT/"results/results.json").read_text(encoding="utf-8"))
    experiment["locked_counts"] = experiment.pop("counts")[round(experiment["cutoff"]*100)-1]
    write_report("template.html", "Readmission-Lab.html", "__EXPERIMENT__", experiment)
    data = json.loads((ROOT/"results/capacity.json").read_text(encoding="utf-8"))
    assert data["name"] == experiment["winner"] and data["fixed"]["n"] == experiment["test"]["n"]
    data["experiment"] = {k: experiment[k] for k in ("cohort","train","test","cutoff","method")}
    data["experiment"]["threshold_flags"] = sum(experiment["locked_counts"][:2])
    write_report("capacity_template.html", "Readmission-Priority.html", "__CAPACITY__", data)


if __name__ == "__main__":
    render()
