"""Small deterministic tests. No server or downloaded source required."""
import unittest
from contextlib import closing

import numpy as np
import pandas as pd

from data_access import COLUMNS, connect, cohort, history
from train import FEATURES, threshold_counts, scores, split_patients


def row(i, pid, status, code=1, prior=0):
    return [i, pid, "[50-60)", 1, code, 4, 32, 1, 8, 0, 1, prior, 3,
            "None", "Steady", "Yes", status]


class Checks(unittest.TestCase):
    def test_label_and_exclusions(self):
        sample = [row(1, 2, "<30"), row(2, 2, ">30"), row(3, 3, "NO", prior=5)]
        sample += [row(10+i, 10+i, "NO", i) for i in [11, 13, 14, 19, 20, 21]]
        with closing(connect("sqlite")) as db:
            df = cohort(db, pd.DataFrame(sample, columns=COLUMNS))
            self.assertEqual(df.early_return.tolist(), [1, 0, 0])
            self.assertEqual(df.a1c.unique().tolist(), ["None"])
            self.assertEqual(df.patient_nbr.nunique(), 2)
            bands = history(db, df)
            self.assertEqual(bands.stays.tolist(), [2, 1])
            self.assertEqual(bands.prior_band.tolist(), [0, 3])
            self.assertEqual(bands.percent_early.tolist(), [50, 0])

    def test_groups(self):
        df = pd.DataFrame({"patient_nbr":np.repeat(np.arange(80), 3)})
        train, test = split_patients(df)
        self.assertFalse(set(train.patient_nbr) & set(test.patient_nbr))
        self.assertEqual(len(train)+len(test), len(df))

    def test_feature_safety(self):
        self.assertEqual(14, len(set(FEATURES)))
        self.assertFalse(set(FEATURES) & {"readmitted","early_return","patient_nbr","encounter_id"})

    def test_cutoff_includes_ties(self):
        table = threshold_counts([1, 0, 1, 0, 0], [.50, .51, .3, .1, .2])
        self.assertEqual(table[49], [1, 1, 1, 2])
        self.assertEqual(scores(table[49])["f1"], .5)
        self.assertEqual(scores(table[-1])["recall"], 0)

    def test_saved_results_if_present(self):
        import json
        from train import OUT
        if not (OUT / "results.json").exists():
            self.skipTest("Run training first for the aggregate checks.")
        r = json.loads((OUT/"results.json").read_text())
        self.assertEqual(r["patient_overlap"], 0)
        self.assertEqual(r["test"]["patients"] + r["train"]["patients"], r["cohort"]["patients"])
        self.assertEqual(r["source_rows"], r["cohort"]["n"] + r["excluded"])
        self.assertEqual(sum(r["label_counts"].values()), r["cohort"]["n"])
        self.assertEqual(r["label_counts"]["<30"], r["cohort"]["events"])
        self.assertEqual(max(r["cv"], key=lambda m: m["cv_ap"])["name"], r["winner"])
        best = max(range(100), key=lambda i:scores(r["validation_grid"][i])["f1"])
        self.assertEqual((best+1)/100, r["cutoff"])
        self.assertEqual(scores(r["counts"][best])["f1"], r["metrics"]["f1"])
        self.assertEqual(sum(b["n"] for b in r["calibration"]), r["test"]["n"])
        for tp, fp, fn, tn in r["counts"]:
            self.assertEqual(tp+fn, r["test"]["events"])
            self.assertEqual(tp+fp+fn+tn, r["test"]["n"])


if __name__ == "__main__":
    unittest.main()
