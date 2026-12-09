import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pandas as pd

from retention import FEATURES, KEY, build_panel, digest
from retention import outcome_metrics, rank, validate


class WorkflowTest(unittest.TestCase):
    def test_end_to_end(self):
        rows = []
        for customer in range(100):
            last_year = 2 + customer % 4
            for year in range(1, last_year + 1):
                row = dict.fromkeys(FEATURES, customer % 3)
                row.update(PolID=f"{customer:03d}", year=year,
                           Retention=int(year < last_year), Client_Seniority=year)
                rows.append(row)
        panel = pd.DataFrame(rows)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "fixture.csv"
            panel.to_csv(source, index=False)
            run = root / "train"
            scores = root / "scores"
            monitor = root / "monitor.json"

            def cli(*args):
                result = subprocess.run([sys.executable, "retention.py", *map(str, args)],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)

            cli("train", source, run, "--fixture")
            manifest = json.loads((run / "golden_manifest.json").read_text())
            self.assertEqual(manifest["included"], 50)
            self.assertEqual(manifest["golden_sha256"], digest(run / "golden.parquet"))
            self.assertEqual(set(pd.read_parquet(run / "golden.parquet")["year"]), {4})
            snapshot = pd.read_csv(run / "scoring_snapshot.csv")
            self.assertEqual(set(snapshot["Client_Seniority"]), {3})
            self.assertNotIn("Retention", snapshot)
            cli("score", run / "scoring_snapshot.csv", run / "model.joblib", scores)
            ranked = pd.read_csv(scores / "ranked_customers.csv")
            chosen = pd.read_csv(scores / "outreach.csv")
            self.assertEqual(list(chosen["rank"]), list(range(1, 6)))
            self.assertTrue(ranked["score"].is_monotonic_decreasing)
            cli("monitor", scores / "ranked_customers.csv", source, monitor)
            observed = json.loads(monitor.read_text())
            evaluated = pd.read_csv(run / "evaluation.csv")
            expected = evaluated.query("cohort == 'Full holdout' and method == 'Logistic regression'")
            self.assertEqual(observed["captured_observed"], expected["captured"].item())
            self.assertEqual(observed["known_outcomes"], 50)

            missing = panel.loc[~(panel["year"].eq(4) & panel["PolID"].eq("002"))]
            missing[KEY + ["Retention"]].to_csv(source, index=False)
            cli("monitor", scores / "ranked_customers.csv", source, monitor)
            self.assertIsNone(json.loads(monitor.read_text())["recall"])

            panel[KEY + ["Retention"]].head(0).to_csv(source, index=False)
            cli("monitor", scores / "ranked_customers.csv", source, monitor)
            unobserved = json.loads(monitor.read_text())
            self.assertEqual(unobserved["known_outcomes"], 0)
            self.assertIsNone(unobserved["precision"])

    def test_capacity_and_partial_labels(self):
        frame = pd.DataFrame({
            "PolID": [f"{index:03}" for index in range(100)],
            "year": 2027,
            "Client_Seniority": 1,
        })
        frame = validate(frame, KEY + ["Client_Seniority"])
        ranked = rank(frame, 1, 0.29)
        self.assertEqual(ranked.loc[ranked["selected"], "PolID"].tolist(),
                         [f"{index:03}" for index in range(29)])
        labels = pd.Series([1, None] + [0] * 98)
        metrics = outcome_metrics(labels, ranked["selected"])
        self.assertEqual(metrics["captured"], 1)
        self.assertEqual(metrics["known_selected_outcomes"], 28)
        self.assertIsNone(metrics["precision"])
        self.assertIsNone(metrics["recall"])

    def test_label_audit_distinguishes_gaps_and_right_censoring(self):
        rows = []
        for customer, history in {"01": [(2, 0), (4, 1)], "02": [(4, 0), (5, 1)],
                                  "03": [(4, 1), (5, 1)], "04": [(4, 0)]}.items():
            for year, retention in history:
                rows.append(dict.fromkeys(FEATURES, 1) |
                            dict(PolID=customer, year=year, Retention=retention))
        result = build_panel(pd.DataFrame(rows)).set_index(KEY)["label_check"]
        self.assertEqual(result.loc["01", 2], "history_disagrees")
        self.assertEqual(result.loc["02", 4], "history_disagrees")
        self.assertEqual(result.loc["03", 4], "renewal_agrees")
        self.assertEqual(result.loc["04", 4], "nonrenewal_agrees")
        self.assertEqual(result.loc["03", 5], "outside_followup")
