"""metrics: the cut a recall needs, calibration error, the held-out split, choice scores, and
the calibrate report, --write and the record `ask` attaches."""
import json
import unittest
from pathlib import Path
from unittest import mock

from tests.harness import AugurCase

from augur import ask, choice
from augurlib import calibrate as cal
from augurlib import client, metrics, thresholds


class Metrics(unittest.TestCase):
    def test_cut_for_recall_keeps_the_recall_at_the_fewest_false_positives(self):
        pos, neg = [0.9, 0.8, 0.7, 0.2], [0.1, 0.3, 0.75]
        self.assertEqual(metrics.cut_for_recall(pos, neg, 0.75), 0.7)
        self.assertEqual(metrics.cut_for_recall(pos, neg, 1.0), 0.2)
        r = metrics.at_cut(pos, neg, 0.7)
        self.assertEqual((r["tp"], r["fp"], r["fn"], r["tn"]), (3, 1, 1, 2))
        self.assertAlmostEqual(r["precision"], 0.75)
        self.assertIsNone(metrics.cut_for_recall([], neg, 0.9))

    def test_brier_and_ece_read_a_perfect_and_an_overconfident_model(self):
        self.assertEqual(metrics.brier([1.0, 0.0], [True, False]), 0.0)
        self.assertEqual(metrics.ece(metrics.reliability([1.0, 0.0], [True, False])), 0.0)
        # always 0.9, right half the time: ECE is the 0.4 gap, in the one bin used
        probs, ys = [0.9] * 4, [True, False, True, False]
        self.assertAlmostEqual(metrics.ece(metrics.reliability(probs, ys)), 0.4)
        self.assertEqual([b["n"] for b in metrics.reliability(probs, ys)], [4])
        self.assertEqual(metrics.reliability([1.0], [True])[0]["hi"], 1.0)   # 1.0 falls in the last bin

    def test_bootstrap_is_seeded_and_brackets_the_estimate(self):
        pos, neg = [0.9, 0.8, 0.6, 0.55], [0.1, 0.5, 0.65, 0.2]
        a = metrics.bootstrap(pos, neg, metrics.auroc)
        self.assertEqual(a, metrics.bootstrap(pos, neg, metrics.auroc))
        self.assertTrue(a[0] <= metrics.auroc(pos, neg) <= a[1], a)
        self.assertIsNone(metrics.bootstrap([], neg, metrics.auroc))

    def test_held_out_is_stable_and_near_its_fraction(self):
        ids = [f"item-{i}" for i in range(2000)]
        held = [i for i in ids if metrics.held_out(i, 0.25)]
        self.assertEqual(held, [i for i in ids if metrics.held_out(i, 0.25)])
        self.assertTrue(400 < len(held) < 600, len(held))
        self.assertTrue(set(held) <= {i for i in ids if metrics.held_out(i, 0.5)}, "a larger fraction moved an item out")

    def test_choice_scores(self):
        probs = [{"a": 0.8, "b": 0.2}, {"a": 0.3, "b": 0.7}, {"a": 0.6, "b": 0.4}]
        got = metrics.choice_scores(probs, ["a", "b", "b"])
        self.assertAlmostEqual(got["accuracy"], 2 / 3)
        self.assertAlmostEqual(got["auroc"]["a"], 1.0)
        self.assertGreater(got["log_loss"], 0)

    def test_cut_for_recall_survives_float_error(self):
        # 0.28 * 25 is 7.000000000000001: the seventh highest, never the eighth
        self.assertEqual(metrics.cut_for_recall(list(range(25)), [], 0.28), 18)

    def test_finite_turns_nan_into_null(self):
        got = metrics.finite({"a": float("nan"), "b": [1.0, float("inf")], "c": (0.5,)})
        self.assertEqual(json.loads(json.dumps(got, allow_nan=False)), {"a": None, "b": [1.0, None], "c": [0.5]})

    def test_disagreements_only_count_ids_both_runs_scored(self):
        a = {"1": 0.9, "2": 0.4, "3": 0.6, "4": None}
        b = {"1": 0.2, "2": 0.3, "3": 0.7, "4": 0.9}
        self.assertEqual(metrics.disagreements(a, b, 0.5), ["1"])


class Report(AugurCase):
    def spec(self):
        words = ["banana", "apple banana", "pear banana", "brick", "stone", "chair", "sand", "lamp"]
        return {"name": "fruits", "questions": self.fruit,
                "items": [{"id": w, "text": w, "labels": {"fruit": "banana" in w}} for w in words]}

    def test_report_prints_the_cut_and_calibration(self):
        lines = []
        cal.calibrate(self.spec(), workers=1, log=lines.append)
        text = "\n".join(lines)
        self.assertIn("cut 0.950", text)
        self.assertIn("recall >= 0.95: precision 1.000 recall 1.000", text)
        self.assertIn("Brier", text)

    def test_write_binds_the_cut_to_backend_model_and_wording_and_ask_reports_it(self):
        lines = []
        cal.calibrate(self.spec(), workers=1, log=lines.append, write=True)
        self.assertTrue(any("written to" in ln for ln in lines), lines)
        r = ask("banana", self.fruit)
        self.assertEqual(r["calibration"]["fruit"]["threshold"], 0.95)
        self.assertEqual(r["calibration"]["fruit"]["n_positive"], 3)
        reworded = {"fruit": dict(self.fruit["fruit"], instructions="Is `text` a fruit's name?")}
        self.assertNotIn("calibration", ask("banana", reworded))
        # another model or backend: the record does not carry over
        self.assertEqual(thresholds.lookup("jev", "jev-other", self.fruit), {})
        self.assertEqual(thresholds.lookup("nimble", r["model"], self.fruit), {})

    def test_a_key_beside_the_wording_keeps_the_match(self):
        cal.calibrate(self.spec(), workers=1, log=lambda s: None, write=True)
        noted = {"fruit": dict(self.fruit["fruit"], note="for the pantry")}
        self.assertEqual(ask("banana", noted)["calibration"]["fruit"]["threshold"], 0.95)

    def test_a_failing_lookup_costs_no_answer(self):
        with mock.patch.object(thresholds, "_load", side_effect=RuntimeError("no home")):
            r = ask("banana", self.fruit)
        self.assertGreater(r["answers"]["fruit"]["noul"], 0.5)
        self.assertNotIn("calibration", r)

    def test_no_negatives_to_cost_a_cut_writes_none(self):
        # every negative falls in the held-out split, so the fitting split cannot price a cut
        ids = [f"x{i}" for i in range(200)]
        held = [i for i in ids if metrics.held_out(i, 0.5)][:4]
        fit = [i for i in ids if not metrics.held_out(i, 0.5)][:4]
        spec = {"questions": self.fruit,
                "items": [{"id": i, "text": "banana", "labels": {"fruit": True}} for i in fit + held[:2]]
                + [{"id": i, "text": "brick", "labels": {"fruit": False}} for i in held[2:]]}
        lines = []
        cal.calibrate(spec, workers=1, log=lines.append, holdout=0.5, write=True)
        self.assertIn("  no cut: the fitting split holds no negatives to cost it", lines)
        self.assertEqual(thresholds.lookup("jev", "jev-1.13.0", self.fruit), {})

    def test_a_given_cut_with_no_fitting_positives_writes_none(self):
        ids = [f"x{i}" for i in range(200)]
        held = [i for i in ids if metrics.held_out(i, 0.5)][:4]
        fit = [i for i in ids if not metrics.held_out(i, 0.5)][:4]
        spec = {"questions": self.fruit,
                "items": [{"id": i, "text": "brick", "labels": {"fruit": False}} for i in fit + held[:2]]
                + [{"id": i, "text": "banana", "labels": {"fruit": True}} for i in held[2:]]}
        lines = []
        cal.calibrate(spec, workers=1, log=lines.append, holdout=0.5, cut=0.3, write=True)
        self.assertIn("  no cut: the fitting split holds no positives to measure it on", lines)
        self.assertEqual(thresholds.lookup("jev", "jev-1.13.0", self.fruit), {})

    def test_an_old_journal_choice_number_is_asked_again(self):
        # 0.8 kept a choice's confidence as a number; mixed with 0.9's distributions it crashed the mean
        qs = {"kind": choice("What is `text`?", {"fruit": None, "tool": None})}
        spec = {"questions": qs, "items": [{"id": "b", "text": "banana", "labels": {"kind": "fruit"}},
                                           {"id": "h", "text": "hammer", "labels": {"kind": "tool"}}]}
        out = Path(self.home, "run")
        out.mkdir()
        fps = {it["id"]: cal.fingerprint(it, qs) for it in spec["items"]}
        (out / "results-jev.jsonl").write_text("".join(
            json.dumps({"id": i, "fp": fp, "values": {"kind": 0.7}, "tokens": 1}) + "\n" for i, fp in fps.items()))

        def fake(text, questions, **kw):
            p = 0.9 if text == "banana" else 0.2
            return {"model": "m", "usage": {"input_tokens": 1},
                    "answers": {"kind": {"type": "choice", "probabilities": {"fruit": p, "tool": 1 - p}}}}
        with mock.patch.object(client, "ask", fake):
            means = cal.calibrate(spec, workers=1, log=lambda s: None, out_dir=str(out), resume=True, runs=2)
        self.assertEqual(means["b"]["kind"]["fruit"], 0.9)

    def test_the_summary_is_strict_json_when_a_figure_is_undefined(self):
        # every label one option: that option's one-vs-rest AUROC has no negatives, so NaN
        qs = {"kind": choice("What is `text`?", {"fruit": None, "tool": None})}
        spec = {"questions": qs, "items": [{"id": "b", "text": "banana", "labels": {"kind": "fruit"}}]}

        def fake(text, questions, **kw):
            return {"model": "m", "usage": {"input_tokens": 1},
                    "answers": {"kind": {"type": "choice", "probabilities": {"fruit": 0.9, "tool": 0.1}}}}
        out = Path(self.home, "run")
        with mock.patch.object(client, "ask", fake):
            cal.calibrate(spec, workers=1, log=lambda s: None, out_dir=str(out))
        text = (out / "summary-jev.json").read_text()
        got = json.loads(text, parse_constant=lambda c: self.fail(f"{c} in the summary"))
        self.assertIsNone(got["questions"]["kind"]["auroc"]["fruit"])

    def test_a_given_cut_is_measured_and_stored_unmoved(self):
        lines = []
        cal.calibrate(self.spec(), workers=1, log=lines.append, cut=0.3, write=True)
        self.assertTrue(any(ln.startswith("  cut 0.300 as given: precision 1.000 recall 1.000") for ln in lines), lines)
        rec = ask("banana", self.fruit)["calibration"]["fruit"]
        self.assertEqual((rec["threshold"], rec["chosen"], rec["recall"]), (0.3, "given", 1.0))
        self.assertNotIn("recall_target", rec)

    def test_the_contract_reads_a_written_threshold_from_ask_request(self):
        import contextlib, io, sys
        import _scorer_contract as contract
        from augur import main
        q = contract.REQUEST["questions"]
        spec = {"questions": q, "items": [{"id": "p", "text": "banana", "labels": {contract.QUESTION: True}},
                                          {"id": "n", "text": "brick", "labels": {contract.QUESTION: False}}]}
        self.stub.answer = lambda state, qid, qq: 0.9 if "banana" in json.dumps(state) else 0.05
        cal.calibrate(spec, workers=1, log=lambda s: None, cut=0.3, write=True)
        saved, sys.stdin = sys.stdin, io.StringIO(json.dumps(contract.REQUEST))
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                main(["ask", "--request", "-", "--caller", "grille"])
        finally:
            sys.stdin = saved
        self.assertEqual(contract.threshold(json.loads(out.getvalue())), 0.3)

    def test_an_unreadable_thresholds_file_reads_as_no_record(self):
        Path(self.home, "thresholds.json").write_text("{not json")
        self.assertNotIn("calibration", ask("banana", self.fruit))

    def test_holdout_checks_the_cut_on_items_it_was_not_chosen_on(self):
        spec = self.spec()
        spec["items"] = [{"id": f"{w}-{i}", "text": w, "labels": {"fruit": "banana" in w}}
                         for i in range(20) for w in ("banana", "brick")]
        lines = []
        cal.calibrate(spec, workers=1, log=lines.append, holdout=0.3, write=True)
        self.assertTrue(any(ln.startswith("  held out (") for ln in lines), lines)
        rec = thresholds.lookup("jev", "jev-1.13.0", self.fruit)
        self.assertEqual(rec["fruit"]["held_out_recall"], 1.0, rec)

    def test_disagree_lists_the_items_two_runs_split_on(self):
        out = Path(self.home, "run")
        cal.calibrate(self.spec(), workers=1, log=lambda s: None, out_dir=str(out))
        means = json.loads((out / "means-jev.json").read_text())
        means["brick"]["fruit"] = 0.9                          # a second run that calls brick a fruit
        prev = Path(self.home, "prev.json")
        prev.write_text(json.dumps(means))
        lines = []
        cal.calibrate(self.spec(), workers=1, log=lines.append, compare=str(prev), disagree=0.5, out_dir=str(out))
        self.assertIn("  disagree at 0.5: 1 of 8: brick", lines)
        summary = json.loads((out / "summary-jev.json").read_text())
        self.assertEqual(summary["questions"]["fruit"]["disagree"]["ids"], ["brick"])
        with self.assertRaises(ValueError):
            cal.calibrate(self.spec(), workers=1, log=lambda s: None, disagree=0.5)

    def test_choice_labels_are_scored(self):
        qs = {"kind": choice("What is `text`?", {"fruit": None, "tool": None})}
        spec = {"questions": qs, "items": [
            {"id": "b", "text": "banana", "labels": {"kind": "fruit"}},
            {"id": "h", "text": "hammer", "labels": {"kind": "tool"}},
            {"id": "s", "text": "saw", "labels": {"kind": "tool"}}]}

        def fake(text, questions, **kw):
            p = 0.9 if text == "banana" else 0.2
            return {"model": "m", "usage": {"input_tokens": 1},
                    "answers": {"kind": {"type": "choice", "choice": "fruit" if p > 0.5 else "tool",
                                         "confidence": max(p, 1 - p), "probabilities": {"fruit": p, "tool": 1 - p}}}}
        lines = []
        with mock.patch.object(client, "ask", fake):
            means = cal.calibrate(spec, workers=1, log=lines.append)
        self.assertEqual(means["b"]["kind"], {"fruit": 0.9, "tool": 0.09999999999999998})
        self.assertTrue(any("accuracy 1.000" in ln for ln in lines), lines)
        bad = dict(spec, items=[{"id": "x", "text": "x", "labels": {"kind": "vehicle"}}])
        with self.assertRaises(ValueError):
            cal.check_spec(bad)
        with self.assertRaises(ValueError):
            cal.check_spec(dict(spec, items=[{"id": "x", "text": "x", "labels": {"kind": True}}]))


if __name__ == "__main__":
    unittest.main()
