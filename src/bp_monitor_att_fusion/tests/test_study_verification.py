"""Independent M4 numerical and completed-artifact verification contracts."""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from bp_monitor_att_fusion import comparison
from bp_monitor_att_fusion.runtime import atomic_json, hash_file, hash_json

spec = importlib.util.spec_from_file_location("independent_m4_verifier", ROOT / "scripts/verify_track1_att_fusion_m4.py")
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)


def fixture():
    targets = np.array([[120., 80.], [135., 88.], [133., 84.], [137., 89.]], dtype=np.float64)
    subjects = ["b", "a", "a", "a"]
    predictions = {}
    for variant, base in zip(verifier.VARIANTS, (3., 2.)):
        predictions[variant] = {seed: (targets + base + seed * 0.25).astype(np.float32) for seed in (0, 1, 2)}
    return predictions, targets, subjects


class IndependentStatisticsTests(unittest.TestCase):
    def test_independent_full_draws_match_production_on_synthetic_inputs(self):
        predictions, targets, subjects = fixture()
        historical = targets + 7.0
        production, saved = comparison.analyze(predictions, targets, subjects, historical)
        result, draws, ensembles = verifier.independent_statistics(predictions, targets, subjects, historical)
        self.assertLessEqual(verifier.verify_statistics(production, result, draws, saved), 1e-12)
        self.assertEqual(draws.shape, (10000,))
        self.assertEqual(draws.dtype, np.float64)
        self.assertTrue(all(values.dtype == np.float64 for values in ensembles.values()))

    def test_bootstrap_expands_all_recordings_in_unequal_subject_clusters(self):
        targets = np.zeros((4, 2), dtype=np.float64)
        predictions = {verifier.VARIANTS[0]: {seed: targets.copy() for seed in (0, 1, 2)},
                       verifier.VARIANTS[1]: {seed: np.array([[10., 10.], [0., 0.], [0., 0.], [0., 0.]]) for seed in (0, 1, 2)}}
        result, draws, _ = verifier.independent_statistics(predictions, targets, ["a", "b", "b", "b"])
        self.assertEqual(result["contrast"]["ensemble"]["weighted_mae"], 2.5)
        self.assertEqual(set(np.unique(draws)), {0.0, 2.5, 10.0})
        self.assertNotIn(5.0, draws)

    def test_ensemble_averages_predictions_before_absolute_error(self):
        predictions, targets, subjects = fixture()
        predictions[verifier.VARIANTS[1]] = {seed: targets + delta for seed, delta in enumerate((-3., 0., 3.))}
        result, _, _ = verifier.independent_statistics(predictions, targets, subjects, draws=12)
        temporal = result["variants"][verifier.VARIANTS[1]]
        self.assertEqual(temporal["ensemble"]["weighted_mae"], 0.0)
        self.assertEqual(np.mean([temporal["per_seed"][str(seed)]["weighted_mae"] for seed in (0, 1, 2)]), 2.0)

    def test_gate_uses_strict_tolerance_seed_agreement_and_both_targets(self):
        good = {"sbp_mae": -1., "dbp_mae": 0.}
        decision = verifier.independent_decision([-2., -1.], [-1., -1., 0.], good)
        self.assertEqual(decision["outcome"], "promising")
        for interval, seeds, difference in [([-2., -1e-9], [-1., -1., 0.], good),
                                            ([-2., -1.], [-1., 0., 0.], good),
                                            ([-2., -1.], [-1., -1., 0.], {"sbp_mae": -2., "dbp_mae": 1e-8})]:
            self.assertEqual(verifier.independent_decision(interval, seeds, difference)["outcome"], "inconclusive")
        self.assertEqual(verifier.independent_decision([1e-9, 1.], [1., 1., 1.], good)["outcome"], "inconclusive")
        self.assertEqual(verifier.independent_decision([1.1e-9, 1.], [1., 1., 1.], good)["outcome"], "negative")

    def test_incorrect_metric_bootstrap_or_decision_is_rejected(self):
        predictions, targets, subjects = fixture()
        report, saved = comparison.analyze(predictions, targets, subjects)
        reference, draws, _ = verifier.independent_statistics(predictions, targets, subjects)
        changed = copy.deepcopy(report)
        changed["variants"][verifier.VARIANTS[0]]["ensemble"]["sbp_mae"] += 0.01
        with self.assertRaisesRegex(ValueError, "numerical mismatch"):
            verifier.verify_statistics(changed, reference, draws, saved)
        changed_draws = saved.copy()
        changed_draws[0] += 1e-8
        with self.assertRaisesRegex(ValueError, "bootstrap"):
            verifier.verify_statistics(report, reference, draws, changed_draws)
        changed = copy.deepcopy(report)
        changed["contrast"]["decision"]["outcome"] = "inconclusive"
        with self.assertRaisesRegex(ValueError, "decision differs"):
            verifier.verify_statistics(changed, reference, draws, saved)

    def test_nonfinite_or_incomplete_prediction_inputs_are_rejected(self):
        predictions, targets, subjects = fixture()
        predictions[verifier.VARIANTS[0]][0][0, 0] = np.nan
        with self.assertRaises(ValueError):
            verifier.independent_statistics(predictions, targets, subjects)
        predictions, targets, subjects = fixture()
        del predictions[verifier.VARIANTS[1]][2]
        with self.assertRaisesRegex(ValueError, "seeds"):
            verifier.independent_statistics(predictions, targets, subjects)


class IndependentManifestTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "artifact.json").write_text("{}")
        self.manifest = {"kind": "att_fusion_m4_study", "status": "complete",
                         "files": {"artifact.json": hash_file(self.root / "artifact.json")}}
        self.manifest["manifest_sha256"] = hash_json(self.manifest)
        atomic_json(self.root / "manifest.json", self.manifest)

    def test_complete_inventory_is_verified_before_any_metrics_are_read(self):
        self.assertEqual(verifier.verify_manifest(self.root), self.manifest)
        (self.root / "artifact.json").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "checksum"):
            verifier.verify_manifest(self.root)

    def test_incomplete_extra_files_and_path_escape_are_rejected(self):
        (self.root / "manifest.json").unlink()
        with self.assertRaisesRegex(ValueError, "complete M4"):
            verifier.verify_manifest(self.root)
        atomic_json(self.root / "manifest.json", self.manifest)
        (self.root / "unexpected").write_text("extra")
        with self.assertRaisesRegex(ValueError, "inventory"):
            verifier.verify_manifest(self.root)
        for name in ("../outside.json", "/absolute.json"):
            with self.assertRaises(ValueError):
                verifier.safe_path(self.root, name)


class IndependentRecoveryTests(unittest.TestCase):
    """Build synthetic receipt lineage independently of the recovery helper."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.original, self.bundle = self.root / "original", self.root / "recovered"
        self.original.mkdir()
        self.bundle.mkdir()
        self.identity = {"backend": {"device_type": "cuda"}, "model_sources": {"model": "original"},
                         "study_sources": {"study": "original"}}
        started = {"identity": self.identity}
        started["sha256"] = hash_json(started)
        atomic_json(self.original / "started.json", started)
        for name in ("config.json", "environment.json", "locations.json"):
            atomic_json(self.original / name, {"fixture": name})
        self.histories = {variant: {} for variant in verifier.VARIANTS}
        self.stages = {}
        for variant in verifier.VARIANTS:
            for seed in verifier.SEEDS:
                history = {"initial_state_sha256": f"initial{seed}", "final_data_generator_sha256": f"generator{seed}",
                           "sampled_data_sha256": [f"seed{seed}step{index}" for index in range(368)]}
                self.histories[variant][seed] = history
                original_history = copy.deepcopy(history)
                if variant == verifier.VARIANTS[0] and seed == 0:
                    original_history["sampled_data_sha256"][290] = "original-anomaly"
                self.stages[f"{variant}/seed{seed}"] = self.write_stage(self.original, variant, seed, original_history)
        self.original_files = {str(path.relative_to(self.original)): hash_file(path)
                               for path in self.original.rglob("*") if path.is_file()}
        excluded = "matched_global_v1/seed0"
        retained = {}
        for name in ("started.json", "config.json", "environment.json", "locations.json"):
            shutil.copy2(self.original / name, self.bundle / name)
        for key, stage in self.stages.items():
            if key == excluded:
                continue
            for field in ("model_path", "prediction_path"):
                relative = Path(stage[field]).parent
                shutil.copytree(self.original / relative, self.bundle / relative)
            name = f"stages/{stage['variant']}_seed{stage['seed']}.json"
            (self.bundle / "stages").mkdir(exist_ok=True)
            shutil.copy2(self.original / name, self.bundle / name)
            retained[key] = {"stage_path": name, "stage_sha256": hash_file(self.original / name),
                             "model_manifest_sha256": stage["model_manifest_sha256"],
                             "prediction_receipt_sha256": stage["prediction_receipt_sha256"]}
        copied = {str(path.relative_to(self.bundle)): hash_file(path) for path in self.bundle.rglob("*") if path.is_file()}
        failure = {"kind": "technical_pairing_guard_failure", "all_six_final_fits_complete": True,
                   "validation_scores_computed": False, "study_manifest_created": False, "guard_weakened": False,
                   "files": self.original_files,
                   "mismatch": {"seed": 0, "step": 291, "epoch": 7, "batch_in_epoch": 15,
                                "global_sha256": "original-anomaly", "temporal_sha256": "seed0step290"}}
        self.replay = {"status": "completed", "training_performed": False, "validation_metrics_computed": False,
                      "backend": self.identity["backend"], "source": self.identity["model_sources"], "records": [
                          {"repeat": repeat, "hashes": self.histories[verifier.VARIANTS[1]][0]["sampled_data_sha256"],
                           "final_generator_sha256": "generator0", "cpu_cuda_transfer_differences": [],
                           "mismatch_steps": {"matched_global_v1": [291], "temporal_patch_v1": []}}
                          for repeat in range(3)]}
        atomic_json(self.root / "failure.json", failure)
        atomic_json(self.root / "replay.json", self.replay)
        self.receipt = {"schema_version": 1, "kind": "att_fusion_m4_technical_recovery", "status": "prepared",
                        "training_performed": False, "validation_scores_computed": False,
                        "root_cause": "unresolved; original anomalous batch tensors unavailable",
                        "study_identity_sha256": hash_json(self.identity), "model_sources": self.identity["model_sources"],
                        "study_sources": self.identity["study_sources"],
                        "recovery_script_sha256": hash_file(ROOT / "scripts/recover_track1_att_fusion_m4.py"),
                        "original_study": str(self.original), "original_files": self.original_files,
                        "original_files_sha256": hash_json(self.original_files),
                        "failure_record": {"path": str(self.root / "failure.json"), "sha256": hash_file(self.root / "failure.json")},
                        "canonical_data_replay": {"path": str(self.root / "replay.json"), "sha256": hash_file(self.root / "replay.json")},
                        "retained_stages": retained, "copied_files": copied,
                        "planned_restart": {"variant": verifier.VARIANTS[0], "seed": 0,
                                            "additional_full_fits": 1, "settings_changed": False},
                        "excluded_stage": {"variant": verifier.VARIANTS[0], "seed": 0,
                                           "reason": "step291 input digest differs from three canonical replays",
                                           "original_stage_sha256": hash_file(self.original / "stages/matched_global_v1_seed0.json")}}
        self.seal_receipt()
        selected = self.stages.copy()
        selected[excluded] = self.write_stage(self.bundle, verifier.VARIANTS[0], 0, self.histories[verifier.VARIANTS[0]][0])
        self.manifest = {"identity": self.identity, "stages": selected}

    def write_stage(self, root, variant, seed, history):
        model_path = Path("models") / variant / f"seed{seed}" / "attempt_0001"
        prediction_path = Path("validation") / variant / f"seed{seed}" / "attempt_0001"
        (root / model_path).mkdir(parents=True)
        (root / prediction_path).mkdir(parents=True)
        atomic_json(root / model_path / "history.json", history)
        model_manifest = {"status": "complete", "final_epoch_checkpoint": True, "completed_updates": 368,
                          "identity": {"variant": variant, "seed": seed, "run_kind": "development"},
                          "files": {"history.json": hash_file(root / model_path / "history.json")}}
        model_manifest["manifest_sha256"] = hash_json(model_manifest)
        atomic_json(root / model_path / "manifest.json", model_manifest)
        atomic_json(root / prediction_path / "prediction.json", {"fixture": f"{variant}{seed}"})
        stage = {"variant": variant, "seed": seed, "status": "complete", "model_path": str(model_path),
                 "prediction_path": str(prediction_path), "model_manifest_sha256": hash_file(root / model_path / "manifest.json"),
                 "prediction_receipt_sha256": hash_file(root / prediction_path / "prediction.json")}
        stage["sha256"] = hash_json(stage)
        (root / "stages").mkdir(exist_ok=True)
        atomic_json(root / "stages" / f"{variant}_seed{seed}.json", stage)
        return stage

    def seal_receipt(self):
        self.receipt.pop("sha256", None)
        self.receipt["sha256"] = hash_json(self.receipt)
        atomic_json(self.bundle / "recovery.json", self.receipt)

    def test_optional_recovery_audit_proves_five_retained_and_one_same_seed_restart(self):
        result = verifier.audit_recovery(self.bundle, self.manifest, self.histories)
        self.assertTrue(result["original_artifacts_unchanged"])
        self.assertEqual(result["retained_fits"], 5)
        self.assertEqual(result["selected_fits"], 6)
        self.assertEqual(result["total_full_fits_including_excluded"], 7)
        self.assertTrue(result["three_canonical_replays_and_selected_seed0_data_exact"])
        (self.bundle / "recovery.json").unlink()
        self.assertEqual(verifier.audit_recovery(self.bundle, self.manifest, self.histories), {"used": False})

    def test_original_artifact_mutation_is_rejected(self):
        (self.original / "config.json").write_text("changed")
        with self.assertRaisesRegex(ValueError, "original file changed"):
            verifier.audit_recovery(self.bundle, self.manifest, self.histories)

    def test_recovery_cannot_hide_extra_fits_or_change_retained_artifacts(self):
        self.receipt["planned_restart"]["additional_full_fits"] = 2
        self.seal_receipt()
        with self.assertRaisesRegex(ValueError, "restart budget"):
            verifier.audit_recovery(self.bundle, self.manifest, self.histories)
        self.receipt["planned_restart"]["additional_full_fits"] = 1
        self.seal_receipt()
        (self.bundle / "models/temporal_patch_v1/seed1/attempt_0001/history.json").write_text("changed")
        with self.assertRaisesRegex(ValueError, "retained artifact changed"):
            verifier.audit_recovery(self.bundle, self.manifest, self.histories)

    def test_recovery_rejects_noncanonical_restart_even_with_intact_lineage(self):
        self.histories[verifier.VARIANTS[0]][0]["sampled_data_sha256"][15] = "different"
        with self.assertRaisesRegex(ValueError, "selected seed-0 data"):
            verifier.audit_recovery(self.bundle, self.manifest, self.histories)

    def test_recovery_rejects_changed_replay_and_false_resolution_claim(self):
        self.replay["records"][1]["cpu_cuda_transfer_differences"] = [291]
        atomic_json(self.root / "replay.json", self.replay)
        self.receipt["canonical_data_replay"]["sha256"] = hash_file(self.root / "replay.json")
        self.seal_receipt()
        with self.assertRaisesRegex(ValueError, "canonical replay does not isolate"):
            verifier.audit_recovery(self.bundle, self.manifest, self.histories)
        self.receipt["root_cause"] = "fixed"
        self.seal_receipt()
        with self.assertRaisesRegex(ValueError, "unresolved-cause"):
            verifier.audit_recovery(self.bundle, self.manifest, self.histories)


class IndependentVerificationLifecycleTests(unittest.TestCase):
    """Exercise no-fit dispatch and fresh-output protection without GPU access."""

    def setUp(self):
        from bp_monitor_att_fusion import study
        self.study_module = study
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bundle = self.root / "study"
        self.bundle.mkdir()
        (self.bundle / "fixture.json").write_text("{}")
        manifest = {"kind": "att_fusion_m4_study", "status": "complete",
                    "files": {"fixture.json": hash_file(self.bundle / "fixture.json")}}
        manifest["manifest_sha256"] = hash_json(manifest)
        atomic_json(self.bundle / "manifest.json", manifest)
        self.prepared = self.root / "prepared"
        self.prepared.mkdir()
        self.options = {"prepared": self.prepared, "data_root": self.root / "raw",
                        "cache_dir": self.root / "cache", "split_path": self.root / "split.json"}
        self.options["data_root"].mkdir()
        self.options["cache_dir"].mkdir()
        self.output = self.root / "verification"
        self.receipt = {"status": "passed", "models_verified": 6,
                        "model_validation_replay_exact": True, "training_performed": False,
                        "preprocessing_fitted": False}

    def replay(self, bundle, output, **options):
        self.assertEqual(bundle, self.bundle)
        self.assertEqual(options["prepared"], self.prepared)
        # These assertions verify actual temporary call guards, not merely
        # claims in a saved receipt.
        with self.assertRaisesRegex(AssertionError, "cannot train"):
            verifier.engine.fit_model()
        for module in (verifier.data, verifier.preparation):
            with self.assertRaisesRegex(AssertionError, "cannot refit"):
                module.fit_preprocessing()
        output.mkdir(parents=True)
        atomic_json(output / "verification.json", self.receipt)
        return self.receipt

    def test_public_verification_blocks_fitting_and_writes_separate_receipt(self):
        before = {path.name: hash_file(path) for path in self.bundle.iterdir()}
        with patch.object(self.study_module, "verify_study", side_effect=self.replay) as replay, \
             patch.object(verifier, "audit_artifacts", return_value=({"status": "passed"}, np.zeros(10000))):
            result = verifier.verify(self.bundle, self.output, **self.options)
        self.assertEqual(replay.call_count, 1)
        self.assertFalse(result["training_performed"])
        self.assertFalse(result["preprocessing_fitted"])
        self.assertTrue(result["model_validation_replay_exact"])
        self.assertEqual(result["study_manifest_sha256"], hash_file(self.bundle / "manifest.json"))
        self.assertEqual(before, {path.name: hash_file(path) for path in self.bundle.iterdir()})
        self.assertTrue((self.output / "independent_bootstrap_delta.npy").is_file())
        self.assertTrue((self.output / "verification.json").is_file())

    def test_completed_output_and_nested_input_output_are_rejected_before_replay(self):
        self.output.mkdir()
        (self.output / "existing").write_text("preserve")
        with patch.object(self.study_module, "verify_study") as replay:
            with self.assertRaisesRegex(ValueError, "output exists"):
                verifier.verify(self.bundle, self.output, **self.options)
            for output in (self.bundle / "nested", self.prepared / "nested", self.options["data_root"] / "nested"):
                with self.subTest(output=output), self.assertRaisesRegex(ValueError, "overlaps"):
                    verifier.verify(self.bundle, output, **self.options)
            replay.assert_not_called()

    def test_incomplete_study_never_dispatches_replay_or_numerical_analysis(self):
        (self.bundle / "manifest.json").unlink()
        with patch.object(self.study_module, "verify_study") as replay, patch.object(verifier, "audit_artifacts") as audit:
            with self.assertRaisesRegex(ValueError, "complete M4"):
                verifier.verify(self.bundle, self.output, **self.options)
            replay.assert_not_called()
            audit.assert_not_called()
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
