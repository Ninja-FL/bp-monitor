"""No-fit regression tests for Phase 3's independent acceptance boundaries."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from bp_monitor_report import neural_verify as verifier


def metric(error):
    return {"SBP_MAE": float(error), "DBP_MAE": float(error), "weighted_MAE": float(error)}


def blend_fixture(classical_error, neural_error):
    targets = np.array([[100., 70.], [120., 80.]])
    arrays, rows = {}, []
    for partition in verifier.PARTITIONS:
        arrays[partition + "_targets"] = targets.copy()
        arrays["C01_ensemble_" + partition] = targets + classical_error
        arrays["N01-01__main__" + partition] = targets + neural_error
    for index in range(11):
        alpha = index / 10
        row = {"alpha_index": index, "alpha": alpha}
        for partition in verifier.PARTITIONS:
            arrays[f"hybrid__alpha{index}__{partition}"] = (
                (1 - alpha) * arrays["C01_ensemble_" + partition]
                + alpha * arrays["N01-01__main__" + partition])
            row[partition] = metric(abs((1 - alpha) * classical_error + alpha * neural_error))
        rows.append(row)
    selection = {"classical": "C01", "dnn": "N01-01"}
    return arrays, rows, selection


def neural_fixture():
    """All sixteen recipes; a final-epoch score may be better but is ineligible."""
    targets = np.array([[100., 70.], [120., 80.]])
    arrays = {partition + "_" + key: values.copy()
              for partition in verifier.PARTITIONS
              for key, values in {"ids": np.array(["one", "two"]),
                                  "subjects": np.array(["a", "b"]), "targets": targets}.items()}
    exports = {"baseline": copy.deepcopy(arrays), "existing": copy.deepcopy(arrays)}
    inventory = {"dnn": {"architectures": []}}
    candidates = {}
    for index, candidate in enumerate(verifier.CANDIDATES):
        architecture = candidate.split("-")[0]
        fixed = candidate in ("N02-01", "N03-01", "N04-01")
        seeds = [42, 43, 44] if candidate == "N01-01" else [0, 1, 2]
        epochs = 8 if fixed else (15 if candidate == "N01-01" else 32)
        policy = "final" if fixed else "best_validation_selected"
        condition = {"report_candidate_id": candidate, "condition_id": "recipe_" + candidate,
                     "new_report_candidate_policy": policy, "epochs": epochs}
        inventory["dnn"]["architectures"].append({
            "protocol_row_id": architecture, "name": architecture, "conditions": [condition]})
        item = {"architecture_id": architecture, "condition_id": condition["condition_id"],
                "name": architecture, "seeds": seeds, "main_policy": policy,
                "epochs": {"main": {str(seed): epochs if fixed else 1 for seed in seeds},
                           "final": {str(seed): epochs for seed in seeds}}}
        for which in ("main", "final"):
            # Selected errors are 1,2,...,16; final supplement is exact for
            # nonfixed candidates, and must never enter main selection.
            error = float(index + 1) if which == "main" or fixed else 0.
            item[which] = {"per_seed": {str(seed): {} for seed in seeds}, "ensemble": {}}
            for partition in verifier.PARTITIONS:
                predictions = np.stack([targets + error] * 3)
                mean = targets + error
                prefix = f"{candidate}__{which}__"
                arrays[prefix + "per_seed_" + partition] = predictions
                arrays[prefix + partition] = mean
                if candidate == "N01-01":
                    name = "selected" if which == "main" else "final"
                    for number, seed in enumerate(seeds):
                        exports["baseline"][f"{name}_seed{seed}_{partition}"] = predictions[number].copy()
                    exports["baseline"][f"{name}_ensemble_{partition}"] = mean.copy()
                else:
                    exports["existing"][prefix + "per_seed_" + partition] = predictions.copy()
                    exports["existing"][prefix + partition] = mean.copy()
                for seed in seeds:
                    item[which]["per_seed"][str(seed)][partition] = metric(error)
                item[which]["ensemble"][partition] = metric(error)
        candidates[candidate] = item
    return candidates, arrays, inventory, exports


class NeuralVerifyTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="bp_neural_verify_test_")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_ties_are_relative_to_global_minimum_not_sequential_incumbent(self):
        # A and B tie; B and C tie; A and C do not. The first eligible ID is B.
        scores = {"N01-01": 10. + 1.8e-9, "N02-01": 10. + .9e-9, "N03-01": 10.}
        self.assertEqual(verifier.choose_minimum(scores), "N02-01")
        self.assertEqual(verifier.choose_minimum({0: 3., 1: 3., 2: 4.}), 0)
        with self.assertRaisesRegex(ValueError, "finite"):
            verifier.choose_minimum({"N01-01": float("nan")})

    def test_checkpoint_rules_keep_historical_incumbent(self):
        history = [(1, 4.), (2, 4.), (3, 4. - .5e-9), (4, 4. - 1.5e-9)]
        self.assertEqual(verifier.historical_best_epoch(history[:3], 0), 3)
        self.assertEqual(verifier.historical_best_epoch(history[:3], 1e-9), 1)
        self.assertEqual(verifier.historical_best_epoch(history, 1e-9), 4)
        with self.assertRaisesRegex(ValueError, "chronological"):
            verifier.historical_best_epoch([(1, 3.), (3, 2.)], 0)

    def test_raw_metrics_use_ensemble_predictions_not_average_seed_errors(self):
        truth = np.array([[110., 75.], [120., 85.]])
        seeds = np.stack([truth - 10., truth, truth + 10.])
        self.assertEqual(verifier.score(truth, seeds.mean(axis=0)), metric(0))
        self.assertEqual(verifier.score(truth, seeds[0]), metric(10))
        self.assertEqual(verifier.score(truth, truth + [10., 2.]),
                         {"SBP_MAE": 10., "DBP_MAE": 2., "weighted_MAE": 6.8})
        with self.assertRaisesRegex(ValueError, "float64"):
            verifier.exact(seeds.mean(axis=0).astype(np.float32), truth, "ensemble", float64=True)

    def test_all_candidates_final_supplements_and_source_order_are_verified(self):
        metrics, arrays, inventory, exports = neural_fixture()
        scores, count = verifier.verify_candidates(metrics, arrays, inventory, exports)
        self.assertEqual(count, 256)
        self.assertEqual(scores["N01-01"], 1.)
        self.assertEqual(scores["N10-01"], 16.)
        self.assertEqual(verifier.choose_minimum(scores), "N01-01")
        altered = copy.deepcopy(exports)
        altered["existing"]["validation_ids"] = altered["existing"]["validation_ids"][::-1]
        with self.assertRaisesRegex(ValueError, "source validation_ids"):
            verifier.verify_candidates(metrics, arrays, inventory, altered)
        altered = copy.deepcopy(arrays)
        altered["N10-01__final__train"][0, 0] += .01
        with self.assertRaisesRegex(ValueError, "N10-01__final__train"):
            verifier.verify_candidates(metrics, altered, inventory, exports)

    def test_rejects_missing_candidate_wrong_policy_and_rounded_aggregate(self):
        metrics, arrays, inventory, exports = neural_fixture()
        missing = copy.deepcopy(metrics)
        missing.pop("N04-04")
        with self.assertRaisesRegex(ValueError, "candidate inventory"):
            verifier.verify_candidates(missing, arrays, inventory, exports)
        wrong = copy.deepcopy(metrics)
        wrong["N03-01"]["main_policy"] = "best_validation_selected"
        with self.assertRaisesRegex(ValueError, "checkpoint policy"):
            verifier.verify_candidates(wrong, arrays, inventory, exports)
        rounded = copy.deepcopy(arrays)
        rounded["N01-01__main__train"] = rounded["N01-01__main__train"].astype(np.float32)
        with self.assertRaisesRegex(ValueError, "float64"):
            verifier.verify_candidates(metrics, rounded, inventory, exports)

    def test_blend_selects_raw_validation_and_allows_endpoints_and_ties(self):
        for classical, neural, expected in ((2., -2., 5), (0., 2., 0), (2., 0., 10), (2., 2., 0)):
            arrays, rows, selection = blend_fixture(classical, neural)
            selection.update(alpha_index=expected, alpha=expected / 10)
            with self.subTest(classical=classical, neural=neural):
                self.assertEqual(verifier.verify_blends(rows, arrays, selection), 22)
                selection.update(alpha_index=(expected + 1) % 11, alpha=((expected + 1) % 11) / 10)
                with self.assertRaisesRegex(ValueError, "Raw alpha selection"):
                    verifier.verify_blends(rows, arrays, selection)

    def test_median_reference_cannot_win_classical_selection(self):
        targets = np.array([[100., 70.], [100., 70.]])
        arrays = {part + "_targets": targets.copy() for part in verifier.PARTITIONS}
        original, methods = {}, {}
        for index, candidate in enumerate(verifier.CLASSICAL):
            methods[candidate] = {"per_seed": {}, "ensemble": {}}
            for part in verifier.PARTITIONS:
                values = targets + index
                arrays[f"{candidate}_ensemble_{part}"] = values.copy()
                original[f"{candidate}_ensemble_{part}"] = values.copy()
                methods[candidate]["ensemble"][part] = metric(index)
                if index:
                    arrays[f"{candidate}_per_seed_{part}"] = np.stack([values] * 3)
                    for seed in range(3):
                        original[f"{candidate}_seed{seed}_{part}"] = values.copy()
                        methods[candidate]["per_seed"].setdefault(str(seed), {})[part] = metric(index)
        scores, count = verifier.verify_classical(methods, arrays, {"methods": methods}, original)
        self.assertEqual(count, 74)
        self.assertNotIn("C00", scores)
        self.assertEqual(verifier.choose_minimum(scores), "C01")

    def test_receipt_must_bind_exact_run_completion_and_unchanged_artifacts(self):
        run = self.root / "source"
        run.mkdir()
        payload = run / "predictions.npz"
        payload.write_bytes(b"test artifact")
        complete_path = run / "complete.json"
        complete_path.write_text(json.dumps({"schema_version": 1, "files": {
            "predictions.npz": verifier.hash_file(payload)}}))
        receipt_path = self.root / "verification.json"
        receipt = {"status": "passed", "run": str(run), "complete_sha256": verifier.hash_file(complete_path)}
        receipt_path.write_text(json.dumps(receipt))
        def reference():
            return {"run": str(run), "complete": {"path": str(complete_path), "sha256": verifier.hash_file(complete_path)},
                    "verification": {"path": str(receipt_path), "sha256": verifier.hash_file(receipt_path)}}
        verifier.accepted_input(reference(), "test")
        receipt["run"] = str(self.root / "other")
        receipt_path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, "not bound"):
            verifier.accepted_input(reference(), "test")
        receipt["run"] = str(run)
        receipt_path.write_text(json.dumps(receipt))
        payload.write_bytes(b"changed artifact")
        with self.assertRaisesRegex(ValueError, "artifact changed"):
            verifier.accepted_input(reference(), "test")

    def test_failure_does_not_publish_or_mutate_run(self):
        run = self.root / "run"
        run.mkdir()
        marker = run / "preserve.txt"
        marker.write_text("original")
        output = self.root / "receipt"
        with patch.object(verifier, "_verify", side_effect=ValueError("invalid source")):
            with self.assertRaisesRegex(ValueError, "invalid source"):
                verifier.verify(run, output)
        self.assertFalse(output.exists())
        self.assertEqual(marker.read_text(), "original")
        with patch.object(verifier, "_verify") as verification:
            for target in (run, run / "inside", self.root):
                with self.assertRaisesRegex(ValueError, "fresh separate"):
                    verifier.verify(run, target)
            verification.assert_not_called()


if __name__ == "__main__":
    unittest.main()
