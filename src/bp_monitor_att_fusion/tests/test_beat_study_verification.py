"""Independent BS4 acceptance checks with no model fitting or GPU operations."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("bs4_independent_acceptance", ROOT / "scripts/verify_track1_att_fusion_bs4.py")
verification = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verification)


class StatisticsTests(unittest.TestCase):
    def test_metrics_use_original_float64_targets(self):
        targets = np.array([[100.0000000001, 75.], [130., 85.]], np.float64)
        predictions = np.array([[110., 80.], [120., 80.]], np.float32)
        metrics = verification.metric_values(predictions, targets)
        self.assertEqual(metrics["sbp_mae"], np.abs(predictions.astype(np.float64) - targets)[:, 0].mean())
        self.assertAlmostEqual(metrics["weighted_mae"], 8.)

    def test_metrics_reject_broadcasting_and_nonfinite(self):
        for prediction in (np.zeros((2, 1)), np.full((2, 2), np.nan)):
            with self.assertRaises(ValueError):
                verification.metric_values(prediction, np.zeros((2, 2)))

    def test_earliest_best_uses_strict_improvement(self):
        self.assertEqual(verification.earliest_best([8., 7., 7., 7. - 5e-10, 7. + 1e-10]), 2)
        self.assertEqual(verification.earliest_best([8., 7., 7. - 2e-9]), 3)
        with self.assertRaises(ValueError):
            verification.earliest_best([1., np.nan])

    def test_bootstrap_keeps_subject_multiplicity_and_recording_weights(self):
        target = np.zeros((4, 2))
        left = np.array([[1., 2.], [2., 4.], [3., 6.], [10., 20.]])
        right = np.zeros_like(left)
        subjects = ["z", "z", "z", "a"]
        actual, intervals = verification.bootstrap_difference(left, right, target, subjects, draws=30)
        samples = np.random.default_rng(20261012).integers(0, 2, size=(30, 2))
        groups = [np.array([3]), np.array([0, 1, 2])]
        expected = []
        for sample in samples:
            rows = np.concatenate([groups[index] for index in sample])
            expected.append(list(verification.metric_values(left[rows], target[rows]).values()))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)
        np.testing.assert_allclose(intervals["weighted_mae"], np.percentile(actual[:, 2], [2.5, 97.5], method="linear"))
        # When each subject occurs once, recording weighting is 4, not 6.
        self.assertIn(4., actual[:, 0])

    def test_identical_draws_and_contrast_sign(self):
        target = np.zeros((6, 2))
        left = np.arange(12, dtype=float).reshape(6, 2)
        subjects = ["a", "a", "b", "b", "b", "c"]
        positive, _ = verification.bootstrap_difference(left, target, target, subjects, draws=50)
        negative, _ = verification.bootstrap_difference(target, left, target, subjects, draws=50)
        np.testing.assert_array_equal(positive, -negative)

    def test_advancement_needs_both_targets_and_two_seeds(self):
        difference = {"sbp_mae": -.1, "dbp_mae": -.2, "weighted_mae": -.14}
        seeds = {str(seed): dict(difference) for seed in range(3)}
        interval = {"weighted_mae": [-.2, -.05]}
        self.assertEqual(verification.classification(difference, seeds, interval), "promising")
        self.assertEqual(verification.classification({**difference, "dbp_mae": .001}, seeds, interval), "inconclusive")
        seeds["1"]["weighted_mae"] = seeds["2"]["weighted_mae"] = .1
        self.assertEqual(verification.classification(difference, seeds, interval), "inconclusive")
        self.assertEqual(verification.classification(difference, seeds, {"weighted_mae": [.01, .2]}), "negative")
        self.assertEqual(verification.classification(difference, seeds, {"weighted_mae": [-.01, .2]}), "inconclusive")

    def test_close_comparison_rejects_modified_metrics_and_missing_fields(self):
        verification.close_values({"metric": 1. + 1e-13}, {"metric": 1.})
        for value in ({"metric": 1. + 1e-5}, {}, {"metric": True}, {"metric": np.inf}):
            with self.assertRaises(ValueError):
                verification.close_values(value, {"metric": 1.})

    def test_complete_synthetic_matrix_has_fixed_policies_and_eight_contrasts(self):
        targets = {"train": np.zeros((3, 2)), "validation": np.zeros((4, 2))}
        predictions = {}
        for arm, variant in enumerate(verification.VARIANTS):
            predictions[variant] = {}
            for seed in verification.SEEDS:
                # Each arm improves consistently; best is epoch 10, followed
                # by worsening. Both ensemble policies remain available.
                curve = np.abs(np.arange(32) - 9) * .01 + 4. - arm * .25 + seed * .1
                predictions[variant][seed] = {part: np.broadcast_to(curve[:, None, None], (32, len(truth), 2)).astype(np.float32)
                                              for part, truth in targets.items()}
        results, arrays = verification.recompute(predictions, targets, ["a", "a", "b", "c"])
        self.assertEqual(len(arrays), 48)
        self.assertEqual(sum(len(value) for value in results["contrasts"].values()), 8)
        for variant in verification.VARIANTS:
            cell = results["variants"][variant]
            self.assertEqual([value["best_validation_epoch"] for value in cell["per_seed"].values()], [10, 10, 10])
            self.assertGreater(cell["ensemble"]["final"]["validation"]["weighted_mae"],
                               cell["ensemble"]["best_validation_selected"]["validation"]["weighted_mae"])
        for contrast in ("retention_B_minus_A", "timing_D_minus_C"):
            self.assertEqual(results["contrasts"]["final"][contrast]["classification"]["outcome"], "promising")
            self.assertIsNone(results["contrasts"]["best_validation_selected"][contrast]["classification"])


class TrainingFeatureReconstructionTests(unittest.TestCase):
    """Raw-cache layout parity, including metadata absent until load time."""
    def setUp(self):
        import pandas as pd
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.csv = self.root / "features.csv"
        self.raw = pd.DataFrame({
            "ID": ["train_a", "validation_outlier", "train_b"], "pid": ["0001", "0003", "0002"],
            "age": [20, 99, 40], "sex": ["male", "female", "Male"],
            "height": [160., 200., 180.], "weight": [64., 1000., 81.],
            "med_his": ["yes", "yes", "Yes"], "med_today": ["no", "yes", "yes"],
            "med_type": ["01", "987654", "unknown"], "round": [1, 9, 2],
            "hr_ppg": [65.12345678912345, 99999., 75.], "acc_gx": [.1, 9999., .3],
        })
        self.raw.to_csv(self.csv, index=False)
        spec = importlib.util.spec_from_file_location("untouched_upstream_common_reconstruction_test",
            ROOT / "src/bp_monitor_hybrid/upstream/t1_common.py")
        self.upstream = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.upstream)
        self.upstream.CACHE = self.root
        self.columns = self.upstream.DEMO + ["hr_ppg", "ecg_shape_q", "acc_gx"]
        self.training_ids = ["train_b", "train_a"]

    def test_raw_layout_matches_untouched_upstream_derived_fields_and_missing_signals(self):
        import pandas as pd
        self.assertFalse(set(("male", "bmi", "med_his_yes", "med_today_yes", "med_type_num")) & set(self.raw.columns))
        expected = self.upstream.load_data().set_index("ID").loc[self.training_ids]
        actual = verification.reconstruct_training_features(self.csv, self.training_ids, self.columns)
        pd.testing.assert_frame_equal(actual[self.columns], expected[self.columns], check_exact=True)
        self.assertEqual(actual["pid"].tolist(), ["0002", "0001"])
        self.assertEqual(actual["male"].tolist(), [0, 1])
        self.assertEqual(actual["med_his_yes"].tolist(), [0, 1])
        self.assertEqual(actual["bmi"].tolist(), [25., 24.999999999999996])
        self.assertTrue(np.isnan(actual.loc["train_b", "med_type_num"]))
        self.assertEqual(actual.loc["train_a", "med_type_num"], 1.)
        self.assertTrue(actual["ecg_shape_q"].isna().all())

    def test_training_only_statistics_match_saved_layout_and_reject_validation_leakage(self):
        expected = self.upstream.load_data().set_index("ID").loc[self.training_ids]
        state = {"stats": {}}
        for branch, columns in (("tab", self.columns), ("acc", ["acc_gx", "ecg_shape_q"])):
            values = expected[columns].astype(float)
            state["stats"][branch] = {"columns": columns,
                "mean": [float(x) if np.isfinite(x) else None for x in values.mean()],
                "std_plus_epsilon": [float(x) if np.isfinite(x) else None for x in values.std() + 1e-6]}
        verification.check_training_normalization(self.csv, self.training_ids, state)
        with self.assertRaisesRegex(ValueError, "training_normalization"):
            verification.check_training_normalization(self.csv, [*self.training_ids, "validation_outlier"], state)

    def test_missing_metadata_or_duplicate_ids_cannot_be_filled_as_signal_columns(self):
        self.raw.drop(columns=["med_his"]).to_csv(self.csv, index=False)
        with self.assertRaisesRegex(ValueError, "metadata"):
            verification.reconstruct_training_features(self.csv, self.training_ids, self.columns)
        self.raw.to_csv(self.csv, index=False)
        with self.assertRaisesRegex(ValueError, "duplicated"):
            verification.reconstruct_training_features(self.csv, ["train_a", "train_a"], self.columns)


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.file = self.root / "payload.bin"
        self.file.write_bytes(b"immutable fitted model")
        self.files = {"payload.bin": verification.hash_file(self.file)}

    def test_corrupt_model_artifact_rejected(self):
        verification.verify_files(self.root, self.files)
        self.file.write_bytes(b"corrupted model")
        with self.assertRaisesRegex(ValueError, "checksum"):
            verification.verify_files(self.root, self.files)

    def test_inventory_addition_and_removal_rejected(self):
        (self.root / "unexpected.pt").write_bytes(b"extra checkpoint")
        with self.assertRaisesRegex(ValueError, "inventory"):
            verification.verify_files(self.root, self.files)
        self.file.unlink()
        with self.assertRaisesRegex(ValueError, "checksum"):
            verification.verify_files(self.root, self.files)

    def test_path_escape_and_symlink_rejected(self):
        with self.assertRaisesRegex(ValueError, "escapes"):
            verification.checked_file(self.root, "../outside", "x")
        link = self.root / "linked.bin"
        link.symlink_to(self.file)
        with self.assertRaisesRegex(ValueError, "escapes"):
            verification.checked_file(self.root, link.name, verification.hash_file(self.file))

    def test_json_seal_detects_changes(self):
        value = {"status": "complete", "updates": 1472}
        path = self.root / "manifest.json"
        verification.atomic_json(path, {**value, "sha256": verification.hash_json(value)})
        self.assertEqual(verification.sealed(path)["updates"], 1472)
        verification.atomic_json(path, {**value, "updates": 1473, "sha256": verification.hash_json(value)})
        with self.assertRaisesRegex(ValueError, "seal"):
            verification.sealed(path)

    def replay_receipt(self):
        identity = {"source": "frozen", "seed": 2, "policy": "final"}
        receipt = {"status": "passed", "identity": identity, "files": self.files}
        verification.atomic_json(self.root / "replay.json", {**receipt, "sha256": verification.hash_json(receipt)})
        return identity

    def test_resume_rejects_changed_provenance(self):
        identity = self.replay_receipt()
        self.assertEqual(verification.resume_replay(self.root, identity)["status"], "passed")
        with self.assertRaisesRegex(ValueError, "provenance"):
            verification.resume_replay(self.root, {**identity, "source": "changed"})

    def test_resume_rejects_corrupt_payload_and_incomplete_receipt(self):
        identity = self.replay_receipt()
        self.file.write_bytes(b"corrupt predictions")
        with self.assertRaisesRegex(ValueError, "checksum"):
            verification.resume_replay(self.root, identity)
        (self.root / "replay.json").unlink()
        with self.assertRaises(FileNotFoundError):
            verification.resume_replay(self.root, identity)

    def checkpoint_fixture(self):
        from bp_monitor_att_fusion import engine
        state = {"weight": torch.tensor([1., 2.])}
        preprocessing = {"bp_center": [115., 75.], "bp_scale": 12.}
        manifest = {"variant": "average_waveform", "seed": 1, "best_epoch": 5,
                    "final_state_sha256": engine.state_dict_sha256(state)}
        checkpoint = {"epoch": 32, "selection": "final_epoch", "target_state": preprocessing,
                      "variant": manifest["variant"], "seed": 1, "max_lr": .002,
                      "qa_training_only": False, "state_dict": state}
        return manifest, checkpoint, {"preprocessing": preprocessing}

    def test_checkpoint_wrong_epoch_is_rejected_before_inference(self):
        manifest, checkpoint, context = self.checkpoint_fixture()
        checkpoint["epoch"] = 31
        with mock.patch.object(torch, "load", return_value=checkpoint):
            with self.assertRaisesRegex(ValueError, "metadata"):
                verification.replay_checkpoint(self.root, self.root / "replay", "final", manifest, {}, context, {})

    def test_checkpoint_wrong_state_digest_is_rejected_before_inference(self):
        manifest, checkpoint, context = self.checkpoint_fixture()
        manifest["final_state_sha256"] = "0" * 64
        with mock.patch.object(torch, "load", return_value=checkpoint):
            with self.assertRaisesRegex(ValueError, "model state"):
                verification.replay_checkpoint(self.root, self.root / "replay", "final", manifest, {}, context, {})


class RetainedArtifactRecoveryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.original = self.root / "original.pt"
        with zipfile.ZipFile(self.original, "w", compression=zipfile.ZIP_STORED) as archive:
            archive.writestr("archive/data.pkl", b"a uniquely identifiable saved artifact payload")
        value = bytearray(self.original.read_bytes())
        self.offset = value.index(b"uniquely")
        value[self.offset] ^= 0x40
        self.damaged = self.root / "damaged.pt"
        self.damaged.write_bytes(value)

    def seal(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        verification.atomic_json(path, {**value, "sha256": verification.hash_json(value)})
        return {"path": str(path), "sha256": verification.hash_file(path)}

    def test_single_bit_and_crc_are_checked_without_deserialization(self):
        result = verification.compare_artifact_bytes(self.damaged, self.original)
        self.assertEqual(result["bytes"], self.original.stat().st_size)
        self.assertEqual(result["byte_differences"], [{"offset": self.offset, "expected_byte": ord("u"),
            "observed_byte": ord("u") ^ 0x40, "xor": 64, "changed_bits": 1}])
        self.assertEqual(result["zip_bad_member_before"], "archive/data.pkl")
        self.assertIsNone(result["zip_bad_member_after"])

    def test_restoration_size_mismatch_rejected(self):
        self.damaged.write_bytes(self.damaged.read_bytes() + b"extra")
        with self.assertRaisesRegex(ValueError, "size differs"):
            verification.compare_artifact_bytes(self.damaged, self.original)

    def copy_fixture(self):
        study, partial = self.root / "study", self.root / "partial"
        relative = "fits/mean_beat_embeddings/seed2/latest.pt"
        source, copy = study / relative, partial / relative
        source.parent.mkdir(parents=True)
        copy.parent.mkdir(parents=True)
        source.write_bytes(self.original.read_bytes())
        copy.write_bytes(self.damaged.read_bytes())
        expected, observed = verification.hash_file(source), verification.hash_file(copy)
        self.seal(source.parent / "manifest.json", {"files": {"latest.pt": expected}})
        incident_ref = self.seal(study / "incidents/incident_0007.json", {"files": {relative: expected}})
        difference = verification.compare_artifact_bytes(copy, source)["byte_differences"][0]
        difference.pop("changed_bits")
        receipt = {"kind": "att_fusion_bs4_archive_copy_rejection", "status": "rejected",
            "optimizer_updates": 0, "root_cause_resolved": False,
            "source_unchanged_and_matches_fit_manifest": True, "source_incident": incident_ref,
            "partial_archive_path": str(partial), "files": {relative: observed}, "relative_file": relative,
            "source_file": str(source), "expected_sha256": expected, "observed_copy_sha256": observed,
            "bytes": source.stat().st_size, "different_bytes": 1, "first_differences": [difference],
            "copy_zip_first_bad_crc_member": "archive/data.pkl"}
        reference = self.seal(self.root / "copy_rejection.json", receipt)
        return study, partial, source, reference, incident_ref

    def test_rejected_copy_remains_separate_and_source_is_bound(self):
        study, partial, source, reference, incident = self.copy_fixture()
        result = verification.check_archive_copy_rejection(study, reference, incident["sha256"])
        self.assertEqual(result["optimizer_updates"], 0)
        self.assertEqual(result["report_copy_rejection"]["archived_files"], 1)
        self.assertEqual(result["report_copy_rejection"]["different_bytes"], 1)
        source.write_bytes(self.damaged.read_bytes())
        with self.assertRaisesRegex(ValueError, "checksum"):
            verification.check_archive_copy_rejection(study, reference, incident["sha256"])

    def test_rejected_copy_cannot_have_an_accepted_archive_manifest(self):
        study, partial, source, reference, incident = self.copy_fixture()
        (partial / "manifest.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "acceptance manifest"):
            verification.check_archive_copy_rejection(study, reference, incident["sha256"])

    def test_archive_resource_counts_are_unique_and_repairs_add_no_updates(self):
        repair = {"receipt": {"sha256": "repair"}, "damaged_archive": {"path": str(self.root / "old")},
            "damaged_archive_bytes": 30, "optimizer_updates": 0}
        rejection = {"receipt": {"sha256": "copy"}, "partial_archive_path": str(self.root / "partial"),
            "partial_archive_bytes": 20, "optimizer_updates": 0}
        recovery = {"incident_archive": {"path": str(self.root / "accepted")}, "archive_bytes": 50,
            "artifact_repair": repair, "artifact_archive_copy_rejection": rejection}
        result = verification.recovery_resource_accounting([{"report_recovery": recovery}] * 2)
        self.assertEqual(result["incident_archive_count"], 3)
        self.assertEqual(result["incident_archive_bytes"], 100)
        self.assertEqual(result["artifact_repair_count"], 1)
        self.assertEqual(result["archive_copy_rejection_count"], 1)
        self.assertEqual(result["artifact_repair_optimizer_updates"], 0)
        with self.assertRaisesRegex(ValueError, "Conflicting evidence"):
            verification.recovery_resource_accounting([{"report_recovery": recovery},
                {"report_recovery": {**recovery, "archive_bytes": 51}}])

    def test_zero_update_restoration_preserves_prior_discarded_work(self):
        review = {"committed_optimizer_updates_before_resume": 14812, "discarded_successful_updates": 0,
            "prior_discarded_successful_updates": 108, "successful_optimizer_updates_before_resume": 14920,
            "rejected_step_optimizer_updates": 0}
        audit = {"discarded_updates_requiring_replay": 0, "durable_updates_before_stop": 14812,
            "prior_discarded_successful_updates": 108, "new_optimizer_updates_in_this_audit": 0,
            "total_optimizer_updates_executed_before_stop": 14920}
        result = verification.check_incident_update_accounting(review, audit,
            durable=14812, discarded=0, prior_discarded=108)
        self.assertEqual(result["successful_updates_total"], 14920)
        with self.assertRaisesRegex(ValueError, "Prior discarded"):
            verification.check_incident_update_accounting(review, audit, durable=14812, discarded=0, prior_discarded=0)


class DiagnosticAccountingTests(unittest.TestCase):
    def setUp(self):
        from bp_monitor_att_fusion import engine
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        batch = {"waveform": torch.tensor([1., 2.]), "ids": ["training-only-fixture"]}
        expected = engine.batch_sha256(batch)
        self.canonical = [expected] * 1472
        self.diagnostic = {"step": 304, "epoch": 7, "expected": expected, "actual": "0" * 64, "batch": batch}
        self.path = self.root / "mismatch_attempt1_step304.pt"
        torch.save(self.diagnostic, self.path)
        self.attempts = [{"attempt": 1, "status": "interrupted", "last_committed_epoch": 6,
            "error": "ValueError: Canonical sampled training input mismatch at step 304; batch and RNG saved"}]

    def test_preupdate_rejection_accounts_for_27_successful_updates(self):
        records = verification.diagnostic_accounting(self.root, self.attempts, self.canonical)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["durable_updates"], 276)
        self.assertEqual(records[0]["registered_successful_updates"], 303)
        self.assertEqual(records[0]["discarded_successful_updates"], 27)
        self.assertTrue(records[0]["rejected_before_optimizer_update"])
        self.assertEqual(records[0]["saved_CPU_clone_batch_sha256"], records[0]["expected_batch_sha256"])
        self.assertNotEqual(records[0]["saved_CPU_clone_batch_sha256"], records[0]["original_observed_batch_sha256"])

    def test_missing_and_orphan_diagnostic_rejected(self):
        with self.assertRaisesRegex(ValueError, "absent fit attempt"):
            verification.diagnostic_accounting(self.root, [], self.canonical)
        self.path.unlink()
        with self.assertRaisesRegex(ValueError, "Missing retained"):
            verification.diagnostic_accounting(self.root, self.attempts, self.canonical)

    def test_changed_canonical_digest_or_counter_rejected(self):
        self.diagnostic["expected"] = "1" * 64
        torch.save(self.diagnostic, self.path)
        with self.assertRaisesRegex(ValueError, "identity"):
            verification.diagnostic_accounting(self.root, self.attempts, self.canonical)

    def test_recovery_boundary_cannot_exceed_executed_updates(self):
        self.attempts[0]["last_committed_epoch"] = 7
        with self.assertRaisesRegex(ValueError, "recovery boundary"):
            verification.diagnostic_accounting(self.root, self.attempts, self.canonical)

    def test_second_incident_counts_prior_discarded_updates_once(self):
        first_review = {"committed_optimizer_updates_before_resume": 3220,
            "discarded_successful_updates": 27, "successful_optimizer_updates_before_resume": 3247,
            "rejected_step_optimizer_updates": 0}
        first_audit = {"discarded_updates_requiring_replay": 27, "durable_updates_before_stop": 3220,
            "new_optimizer_updates_in_this_audit": 0, "total_optimizer_updates_executed_before_stop": 3247}
        first = verification.check_incident_update_accounting(first_review, first_audit,
            durable=3220, discarded=27, prior_discarded=0)
        self.assertEqual(first["prior_discarded_successful_updates"], 0)
        # Four completed seed-0 models plus epoch 25 of seed-1 A. Step 1172
        # was rejected before update, leaving 21 current discarded updates.
        durable, prior, current = 4 * 1472 + 25 * 46, 27, 21
        review = {"committed_optimizer_updates_before_resume": durable, "discarded_successful_updates": current,
            "prior_discarded_successful_updates": prior,
            "successful_optimizer_updates_before_resume": durable + current + prior,
            "rejected_step_optimizer_updates": 0}
        audit = {"discarded_updates_requiring_replay": current, "durable_updates_before_stop": durable,
            "prior_discarded_successful_updates": prior, "new_optimizer_updates_in_this_audit": 0,
            "total_optimizer_updates_executed_before_stop": durable + current + prior}
        second = verification.check_incident_update_accounting(review, audit,
            durable=durable, discarded=current, prior_discarded=first["current_discarded_successful_updates"])
        self.assertEqual(second["successful_updates_total"], 7086)
        with self.assertRaisesRegex(ValueError, "review update accounting"):
            verification.check_incident_update_accounting({**review, "successful_optimizer_updates_before_resume": durable + current},
                audit, durable=durable, discarded=current, prior_discarded=prior)
        with self.assertRaisesRegex(ValueError, "Prior discarded"):
            verification.check_incident_update_accounting(review, {**audit, "prior_discarded_successful_updates": 0},
                durable=durable, discarded=current, prior_discarded=prior)

if __name__ == "__main__":
    unittest.main()
