"""Independent verification checks for the isolated 32-epoch exploration."""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from contextlib import ExitStack

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
SPEC = importlib.util.spec_from_file_location("extra_verification", ROOT / "scripts/verify_track1_att_fusion_m4_extra.py")
verifier = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verifier)

from bp_monitor_att_fusion import exploration_analysis as production
from bp_monitor_att_fusion.runtime import atomic_json, hash_file, hash_json


def fixture():
    rng = np.random.default_rng(971)
    targets = {"train": rng.normal(size=(3, 2)) + [120, 80],
               "validation": rng.normal(size=(7, 2)) + [120, 80]}
    predictions = {rate: {variant: {seed: {
        part: (truth + rng.normal(scale=2 + seed, size=(32, len(truth), 2))).astype(np.float32)
        for part, truth in targets.items()} for seed in range(3)} for variant in verifier.VARIANTS}
        for rate in verifier.RATES}
    return predictions, targets, ["c", "a", "a", "b", "c", "a", "c"]


def seal(payload):
    return {**payload, "sha256": hash_json(payload)}


def history_fixture():
    targets = {"train": np.zeros((2, 2)), "validation": np.zeros((3, 2))}
    predictions = {part: np.ones((32, len(target), 2), dtype=np.float32) for part, target in targets.items()}
    predictions["validation"][2] = .5
    predictions["validation"][4] = .5
    canonical = {"batch_hashes": [f"{index:064x}" for index in range(1472)], "final_data_generator_sha256": "d" * 64}
    schedule = verifier._schedule(.004)
    steps = [{"step": index + 1, "epoch": index // 46 + 1, "rows": 16 if index % 46 == 45 else 64,
              "all_gradients_finite": True, "sampled_data_sha256": canonical["batch_hashes"][index],
              "weighted_loss_standardized": .25, "gradient_norm_before_clip": 1.8,
              "learning_rate_used": schedule[index][0], "learning_rate_next": schedule[index + 1][0],
              "beta1_used": schedule[index][1], "augmented_training_weighted_mae_mmhg": 3.}
             for index in range(1472)]
    epochs = [{"epoch": index + 1, "rows_seen": 2896, "optimizer_steps": 46, "complete_epoch": True,
               "monitoring_preserved_model_and_rng": True,
               **{part: verifier.metrics(predictions[part][index], target) for part, target in targets.items()},
               "best_validation_so_far": index in (0, 2), "best_epoch_so_far": 1 if index < 2 else 3,
               "augmented_training_weighted_mae_mmhg": 3., "learning_rate_next": schedule[(index + 1) * 46][0],
               "data_generator_sha256": "d" * 64}
              for index in range(32)]
    history = {"steps": steps, "epochs": epochs, "sampled_data_sha256": canonical["batch_hashes"],
               "initial_state_sha256": "f" * 64, "backend": {"device": "cuda:0"}, "qa_training_only": False}
    manifest = {"max_lr": .004, "initial_state_sha256": "f" * 64, "backend": history["backend"], "best_epoch": 3,
                "final_data_generator_sha256": "d" * 64, "best_validation_weighted_mae": .5,
                "final_metrics": {part: epochs[-1][part] for part in targets},
                "best_metrics": {part: epochs[2][part] for part in targets}}
    return history, predictions, targets, canonical, manifest


class ExplorationVerificationTests(unittest.TestCase):
    def test_original_float64_targets_and_sbp_dbp_weights(self):
        target = np.array([[120.000000003, 80.000000004]])
        result = verifier.metrics(np.array([[123, 78]], dtype=np.float32), target)
        self.assertAlmostEqual(result["sbp_mae"], 2.999999997)
        self.assertAlmostEqual(result["dbp_mae"], 2.000000004)
        self.assertAlmostEqual(result["weighted_mae"], .6 * 2.999999997 + .4 * 2.000000004)
        self.assertNotEqual(result["sbp_mae"], 3.)

    def test_best_earliest_strict_tolerance(self):
        self.assertEqual(verifier.best_epoch([1e-9, 0.] + [0.] * 30), 1)
        self.assertEqual(verifier.best_epoch([np.nextafter(1e-9, np.inf), 0.] + [0.] * 30), 2)
        self.assertEqual(verifier.best_epoch([3e-9, 2.5e-9, 1e-9] + [1e-9] * 29), 3)
        with self.assertRaises(ValueError):
            verifier.best_epoch([1.])

    def test_all_seven_contrast_directions(self):
        specs = verifier.contrast_specs()
        self.assertEqual(len(specs), 7)
        for name, first, second in specs[:3]:
            self.assertEqual(first[1], verifier.VARIANTS[1])
            self.assertEqual(second[1], verifier.VARIANTS[0])
            self.assertEqual(first[0], second[0])
        for name, first, second in specs[3:]:
            self.assertIn(first[0], verifier.RATES[1:])
            self.assertEqual(second[0], verifier.RATES[0])
            self.assertEqual(first[1], second[1])

    def test_independent_all_epochs_selection_and_10000_row_expansion(self):
        predictions, targets, subjects = fixture()
        expected, arrays = verifier.independent_analysis(predictions, targets, subjects)
        actual, actual_arrays = production.analyze(predictions, targets, subjects)
        self.assertLessEqual(verifier.compare_nested(actual, expected), 1e-10)
        self.assertEqual(set(arrays), set(actual_arrays))
        self.assertEqual(len(arrays), 31)
        for name, reference in arrays.items():
            if name.startswith("ensembles/"):
                np.testing.assert_array_equal(actual_arrays[name], reference)
            else:
                self.assertEqual(reference.shape, (10000, 3))
                np.testing.assert_allclose(actual_arrays[name], reference, rtol=0, atol=1e-10)

    def test_bootstrap_preserves_unequal_cluster_recording_weights(self):
        predictions, targets, subjects = fixture()
        for part in targets:
            targets[part][:] = 0
        for rate in verifier.RATES:
            for variant in verifier.VARIANTS:
                for seed in range(3):
                    for part in targets:
                        predictions[rate][variant][seed][part][:] = 0
        for seed in range(3):
            predictions["lr_0p002"][verifier.VARIANTS[1]][seed]["validation"][:, 3, :] = 7.
        summary, arrays = verifier.independent_analysis(predictions, targets, subjects, draws=100)
        contrast = summary["contrasts"]["architecture_lr_0p002"]
        self.assertEqual(contrast["difference"]["weighted_mae"], 1.)
        draws = np.random.default_rng(20261012).integers(0, 3, size=(100, 3))
        expected = [7 * np.sum(draw == 1) / (3 * np.sum(draw == 0) + np.sum(draw == 1) + 3 * np.sum(draw == 2)) for draw in draws]
        np.testing.assert_allclose(arrays["bootstrap/architecture_lr_0p002.npy"][:, 2], expected, atol=1e-15)

    def test_fixed_schedule_scalar_formula_matches_optimizer(self):
        # This is a mathematical oracle comparison, with no fitted network.
        from bp_monitor_att_fusion.exploration_engine import build_optimizer
        for rate in (.002, .004, .008):
            parameter = torch.nn.Parameter(torch.zeros(1))
            optimizer, scheduler = build_optimizer(torch.nn.ParameterList([parameter]), max_lr=rate, total_steps=1472)
            reference = verifier._schedule(rate)
            for index in range(1472):
                self.assertAlmostEqual(optimizer.param_groups[0]["lr"], reference[index][0], places=14)
                self.assertAlmostEqual(optimizer.param_groups[0]["betas"][0], reference[index][1], places=14)
                optimizer.step()
                scheduler.step()
            self.assertAlmostEqual(optimizer.param_groups[0]["lr"], reference[-1][0], places=14)

    def test_history_accepts_fixed_complete_training(self):
        self.assertEqual(verifier.verify_history(*history_fixture()), 0.)

    def test_history_rejects_incomplete_or_unpaired_training(self):
        for mutation in ("step", "epoch", "hash", "monitor", "best", "schedule", "loss"):
            with self.subTest(mutation=mutation):
                args = history_fixture()
                history, _, _, _, manifest = args
                if mutation == "step":
                    history["steps"].pop()
                elif mutation == "epoch":
                    history["epochs"][0]["rows_seen"] = 2895
                elif mutation == "hash":
                    history["steps"][290]["sampled_data_sha256"] = "0" * 64
                elif mutation == "monitor":
                    history["epochs"][0]["monitoring_preserved_model_and_rng"] = False
                elif mutation == "best":
                    manifest["best_epoch"] = 5
                elif mutation == "schedule":
                    history["steps"][367]["learning_rate_next"] = 0
                else:
                    history["epochs"][0]["augmented_training_weighted_mae_mmhg"] = 4
                with self.assertRaises(ValueError):
                    verifier.verify_history(*args)

    def test_attempt_audit_requires_exact_committed_epoch_recovery_and_honest_resources(self):
        attempts = [{"attempt": 1, "completed_epoch_at_start": 0, "start_epoch": 1,
            "started_unix": 100., "status": "interrupted", "elapsed_seconds": 2.,
            "last_committed_epoch": 1, "error": "Canonical mismatch before step 49", "peak_cuda_allocated_bytes": 100},
            {"attempt": 2, "completed_epoch_at_start": 1, "start_epoch": 2,
            "started_unix": 105., "status": "complete", "elapsed_seconds": 62.,
            "last_committed_epoch": 32, "peak_cuda_allocated_bytes": 120}]
        history = {"epochs": [{"training_seconds": 1., "monitoring_seconds": .5} for _ in range(32)]}
        fit = {"resumed_from_epoch": 1, "resources": {"committed_training_seconds": 32.,
            "committed_monitoring_seconds": 16., "recorded_attempt_seconds": 64.,
            "attempts_with_unknown_elapsed": 0, "attempt_count": 2, "peak_cuda_allocated_bytes": 120}}
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            atomic_json(directory / "attempts.json", attempts)
            result = verifier.verify_attempts(directory, fit, history)
            self.assertEqual(result["attempts"], 2)
            self.assertEqual(result["committed_updates"], 1472)
            self.assertEqual(result["resumed_from_epoch"], 1)
            for mutation in ("skip", "resources", "incomplete", "missing_error"):
                changed, altered_fit = copy.deepcopy(attempts), copy.deepcopy(fit)
                if mutation == "skip":
                    changed[1]["completed_epoch_at_start"] = 2
                    changed[1]["start_epoch"] = 3
                    altered_fit["resumed_from_epoch"] = 2
                elif mutation == "resources":
                    altered_fit["resources"]["recorded_attempt_seconds"] = 62.
                elif mutation == "incomplete":
                    changed[1]["last_committed_epoch"] = 31
                else:
                    changed[0].pop("error")
                atomic_json(directory / "attempts.json", changed)
                with self.assertRaises(ValueError):
                    verifier.verify_attempts(directory, altered_fit, history)

    def test_incident_audit_distinguishes_uninterrupted_runs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fit = root / "fits/only"
            fit.mkdir(parents=True)
            atomic_json(fit / "attempts.json", [{"status": "complete"}])
            result = verifier.audit_technical_incident(root, {"fits": {"only": {"path": "fits/only"}}}, {})
            self.assertEqual(result, {"used": False, "discarded_uncommitted_optimizer_updates": 0})

    def test_incident_audit_rejects_unaccounted_retry_or_missing_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "study"
            fit = root / "fits/one"
            fit.mkdir(parents=True)
            attempts = [{"status": "interrupted", "error": "mismatch at step 49", "last_committed_epoch": 1},
                        {"status": "complete", "completed_epoch_at_start": 1}]
            atomic_json(fit / "attempts.json", attempts)
            with self.assertRaisesRegex(ValueError, "Missing or invalid retained"):
                verifier.audit_technical_incident(root, {"fits": {"undeclared": {"path": "fits/one"}}}, {})
            key = "lr_0p002/temporal_patch_v1/seed1"
            with self.assertRaisesRegex(ValueError, "Missing or invalid retained"):
                verifier.audit_technical_incident(root, {"fits": {key: {"path": "fits/one"}}}, {})

    def test_incident_inventory_routes_each_fit_and_counts_discarded_updates(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            bundle = workspace / "study"
            keys = ["lr_0p002/temporal_patch_v1/seed1", "lr_0p004/matched_global_v1/seed1"]
            manifests, incidents = {}, {}
            for index, (key, failed_step) in enumerate(zip(keys, (49, 363))):
                fit = bundle / "fits" / key
                fit.mkdir(parents=True)
                atomic_json(fit / "attempts.json", [{"status": "interrupted"}, {"status": "complete"}])
                manifests[key] = {"path": f"fits/{key}"}
                directory = workspace / f"input_mismatch_diagnostic_{failed_step}"
                directory.mkdir()
                atomic_json(directory / "relocation.json", {"original_path": str((fit / f"mismatch_step{failed_step}.pt").relative_to(workspace))})
                incidents[key] = {"fit": key, "interrupted_attempt": 1,
                    "discarded_uncommitted_optimizer_updates": (2, 40)[index]}
            def audit(bundle_arg, manifest, context, directory, key, attempts):
                self.assertEqual(len(attempts), 2)
                return incidents[key]
            with patch.object(verifier, "ROOT", workspace), patch.object(verifier, "_audit_one_incident", side_effect=audit):
                result = verifier.audit_technical_incident(bundle, {"fits": manifests}, {})
                self.assertEqual(result["incident_count"], 2)
                self.assertEqual(result["discarded_uncommitted_optimizer_updates"], 42)
                self.assertEqual({row["fit"] for row in result["incidents"]}, set(keys))

    def test_manifest_requires_exact_inventory_hash_and_seal(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "prediction.bin").write_bytes(b"exact")
            record = seal({"kind": "fixture", "status": "complete", "files": {"prediction.bin": hash_file(root / "prediction.bin")}})
            atomic_json(root / "manifest.json", record)
            self.assertEqual(verifier.verify_file_manifest(root, "fixture"), record)
            (root / "extra.bin").write_bytes(b"unexpected")
            with self.assertRaisesRegex(ValueError, "inventory"):
                verifier.verify_file_manifest(root, "fixture")
            (root / "extra.bin").unlink()
            (root / "prediction.bin").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                verifier.verify_file_manifest(root, "fixture")

    def test_manifest_allows_only_explicit_fit_lock_exclusion(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / ".fit.lock").touch()
            atomic_json(root / "manifest.json", seal({"kind": "fixture", "status": "complete", "files": {}}))
            verifier.verify_file_manifest(root, "fixture", excluded=(".fit.lock",))
            with self.assertRaises(ValueError):
                verifier.verify_file_manifest(root, "fixture")

    def test_no_path_escape_or_nonfinite_numerical_evidence(self):
        with self.assertRaises(ValueError):
            verifier.safe_path(ROOT, "../outside")
        with self.assertRaises(ValueError):
            verifier.compare_nested({"value": np.nan}, {"value": 0.})
        with self.assertRaises(ValueError):
            verifier.finite(np.ones((2, 2), dtype=np.float32), (2, 2), "ensemble", "float64")

    def test_ensemble_precision_and_bootstrap_tolerance_are_distinct(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            expected = {"ensembles/x.npy": np.ones((2, 2)), "bootstrap/x.npy": np.ones((10000, 3))}
            for name, value in expected.items():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                np.save(root / name, value)
            self.assertEqual(verifier.verify_array_artifacts(root, expected), 0.)
            np.save(root / "bootstrap/x.npy", expected["bootstrap/x.npy"] + 1e-12)
            self.assertLess(verifier.verify_array_artifacts(root, expected), 1e-10)
            np.save(root / "ensembles/x.npy", expected["ensembles/x.npy"] + 1e-12)
            with self.assertRaisesRegex(ValueError, "ensemble"):
                verifier.verify_array_artifacts(root, expected)

    def test_wrapper_blocks_all_fitting_and_refuses_completed_output(self):
        from bp_monitor_att_fusion import data, engine, exploration, exploration_engine, model_runs, preparation
        predictions, targets, subjects = fixture()
        report, arrays = production.analyze(predictions, targets, subjects)
        identity = {"immutable": "fixture"}
        context = {"exploration_identity": identity, "extra_config": {"preservation_before": "fixture.json"},
                   "targets_by_partition": targets, "subjects": subjects, "backend": {"device": "cuda:0"}}
        def replay(*args):
            for module, name in ((engine, "fit_model"), (exploration_engine, "fit_run"),
                                 (exploration_engine, "_fit_impl"), (data, "fit_preprocessing"),
                                 (preparation, "fit_preprocessing")):
                with self.assertRaisesRegex(AssertionError, "cannot fit"):
                    getattr(module, name)()
            return {"fixture": {"exact": True}}
        with tempfile.TemporaryDirectory() as temporary:
            bundle, output = Path(temporary) / "study", Path(temporary) / "audit"
            bundle.mkdir()
            for name, values in arrays.items():
                (bundle / name).parent.mkdir(parents=True, exist_ok=True)
                np.save(bundle / name, values)
            atomic_json(bundle / "metrics.json", report)
            inventory = {str(path.relative_to(bundle)): hash_file(path) for path in bundle.rglob("*") if path.is_file()}
            atomic_json(bundle / "manifest.json", seal({"kind": "att_fusion_m4_extra_study", "status": "complete",
                "identity": identity, "files": inventory}))
            with ExitStack() as stack:
                stack.enter_context(patch.object(exploration, "load_context", return_value=context))
                stack.enter_context(patch.object(model_runs, "_guard_output"))
                stack.enter_context(patch.object(verifier, "preservation", return_value={"unchanged": True}))
                stack.enter_context(patch.object(verifier, "verify_extra_cuda_acceptance", return_value={"passed": True}))
                stack.enter_context(patch.object(verifier, "audit_artifacts", return_value=(predictions, {}, 0.)))
                stack.enter_context(patch.object(verifier, "audit_technical_incident", return_value={"used": False}))
                stack.enter_context(patch.object(verifier, "verify_report_metadata"))  # Tiny fixture intentionally lacks 720/180 subjects.
                stack.enter_context(patch.object(verifier, "replay_checkpoints", side_effect=replay))
                result = verifier.verify(bundle, output)
                self.assertEqual(result["status"], "passed")
                self.assertFalse(result["training_performed"])
                self.assertFalse(result["preprocessing_fitted"])
                self.assertEqual(len(list((output / "bootstrap").glob("*.npy"))), 7)
                with self.assertRaisesRegex(ValueError, "fresh"):
                    verifier.verify(bundle, output)
            self.assertEqual(verifier.verify_file_manifest(bundle, "att_fusion_m4_extra_study")["files"], inventory)

    def test_cuda_acceptance_binds_scope_sources_inputs_and_all_artifacts(self):
        from bp_monitor_att_fusion import exploration
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original, bundle, prepared = root / "preflight", root / "study", root / "prepared"
            for directory in (original, bundle, prepared):
                directory.mkdir()
            atomic_json(prepared / "manifest.json", {"fixture": "prepared identity"})
            (original / "checkpoint.bin").write_bytes(b"exact prerequisite evidence")
            context = {"backend": {"device": "cuda:0"}, "prepared": prepared,
                "preprocessing": {"state_sha256": "fixture"}, "exploration_identity": {"sources": exploration.sources()}}
            record = {"schema_version": 1, "status": "passed", "scope": "training_only_cuda_prerequisite",
                "sources": exploration.sources(), "backend": context["backend"],
                "prepared_manifest_sha256": hash_file(prepared / "manifest.json"),
                "preprocessing_state_sha256": "fixture", "total_training_only_fits": 6,
                "total_optimizer_updates": 24, "validation_subjects_used_for_fitting_or_monitoring": False,
                "qa_final_scores_not_development_results": True,
                "script_sha256": hash_file(ROOT / "scripts/verify_track1_att_fusion_m4_extra_cuda.py"),
                "checks": {variant: {"exact_epoch_boundary_resume": True, "monitoring_on_off_identical_training": True,
                    "final_and_best_saved_predictions_exact": True, "checkpoint_file_count_each": 3,
                    "initialization_matches_M4": True, "completed_training_only_fits": 3,
                    "optimizer_updates": 12, "intentional_interruption_after_epoch": 1} for variant in verifier.VARIANTS},
                "files": {"checkpoint.bin": hash_file(original / "checkpoint.bin")}}
            def save(value):
                atomic_json(original / "verification.json", value)
                atomic_json(bundle / "cuda_acceptance.json", value)
            save(record)
            result = verifier.verify_extra_cuda_acceptance(bundle, context, original / "verification.json")
            self.assertTrue(result["source_input_backend_exact"])
            for mutation in ("source", "script", "scope", "resume", "count", "prepared"):
                with self.subTest(mutation=mutation):
                    altered = copy.deepcopy(record)
                    if mutation == "source":
                        altered["sources"] = {}
                    elif mutation == "script":
                        altered["script_sha256"] = "bad"
                    elif mutation == "scope":
                        altered["validation_subjects_used_for_fitting_or_monitoring"] = True
                    elif mutation == "resume":
                        altered["checks"][verifier.VARIANTS[0]]["exact_epoch_boundary_resume"] = False
                    elif mutation == "count":
                        altered["total_optimizer_updates"] = 23
                    else:
                        altered["prepared_manifest_sha256"] = "bad"
                    save(altered)
                    with self.assertRaises(ValueError):
                        verifier.verify_extra_cuda_acceptance(bundle, context, original / "verification.json")
            save(record)
            (original / "checkpoint.bin").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                verifier.verify_extra_cuda_acceptance(bundle, context, original / "verification.json")


if __name__ == "__main__":
    unittest.main()
