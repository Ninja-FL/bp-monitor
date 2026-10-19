"""Portable M5 operational boundaries; no GPU, data loading or fitting."""
from contextlib import ExitStack
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from bp_monitor_att_fusion import readout_study as subject
from bp_monitor_att_fusion.runtime import atomic_json, hash_file, read_json


class ReadoutStudyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_frozen_scope_has_six_new_fits_and_distinct_checkpoint_policies(self):
        config = subject.load_configuration()
        self.assertEqual(config["new_development_fits"], 6)
        self.assertEqual(config["reused_control_fits"], 6)
        self.assertEqual(config["new_development_updates"], 8832)
        self.assertEqual(config["max_learning_rate"], .002)
        self.assertEqual(config["active_parameters"], {"cls_plus_globals": 417218, "cls_only": 361794})
        self.assertEqual(config["checkpoint"]["primary"], "final_epoch_32")
        self.assertEqual(config["checkpoint"]["secondary"], "per_fit_best_validation_weighted_mae")
        self.assertFalse(config["checkpoint"]["keep_all_epoch_model_files"])
        self.assertFalse(config["comparison"]["automatic_promotion"])

    def test_config_mutation_rejected_but_identical_relocated_file_allowed(self):
        path = self.root / "config.yaml"
        path.write_bytes(subject.DEFAULT_CONFIG.read_bytes())
        self.assertEqual(subject.load_configuration(path), subject.load_configuration())
        path.write_text(path.read_text().replace("epochs: 32", "epochs: 64"))
        with self.assertRaisesRegex(ValueError, "configuration differs"):
            subject.load_configuration(path)

    def test_protocol_identity_is_independently_checked(self):
        actual = subject.hash_file
        def changed_protocol(path):
            return "0" * 64 if Path(path).suffix == ".md" else actual(path)
        with mock.patch.object(subject, "hash_file", side_effect=changed_protocol):
            with self.assertRaisesRegex(ValueError, "protocol differs"):
                subject.load_configuration()

    def test_completed_output_refused_before_gpu_or_input_loading(self):
        output = self.root / "complete"
        output.mkdir()
        (output / "manifest.json").write_text("{}")
        with mock.patch.object(subject, "load_context", side_effect=AssertionError("must not load")):
            with self.assertRaisesRegex(ValueError, "exists"):
                subject.run_study(output)

    def _bundle(self, root):
        root.mkdir(exist_ok=True)
        (root / "metrics.json").write_text('{"score": 1}\n')
        value = subject.study._sealed({"kind": subject.KIND, "status": "complete",
            "identity": {"source": "pinned"}, "fits": {}, "controls": {},
            "files": {"metrics.json": hash_file(root / "metrics.json")}})
        atomic_json(root / "manifest.json", value)
        return value

    def test_completed_manifest_checks_identity_inventory_and_content(self):
        output = self.root / "bundle"
        expected = self._bundle(output)
        self.assertEqual(subject.read_study_manifest(output, {"source": "pinned"}), expected)
        with self.assertRaisesRegex(ValueError, "provenance"):
            subject.read_study_manifest(output, {"source": "other"})
        (output / "metrics.json").write_text('{"score": 2}\n')
        with self.assertRaisesRegex(ValueError, "checksum"):
            subject.read_study_manifest(output)
        (output / "metrics.json").write_text('{"score": 1}\n')
        (output / "extra.bin").write_bytes(b"unexpected")
        with self.assertRaisesRegex(ValueError, "inventory"):
            subject.read_study_manifest(output)

    def test_completed_resume_reads_without_fitting_or_rewriting(self):
        output = self.root / "results/track1/att_fusion/m5_cls_readout_v1/complete"
        output.mkdir(parents=True)
        expected = self._bundle(output)
        before = subject.study._files(output)
        context = {"readout_identity": expected["identity"], "control_study": self.root / "control"}
        with mock.patch.object(subject, "ROOT", self.root), \
             mock.patch.object(subject, "load_context", return_value=context), \
             mock.patch.object(subject, "check_acceptance", return_value={}), \
             mock.patch.object(subject.model_runs, "_guard_output"), \
             mock.patch.object(subject.fitting, "fit_run", side_effect=AssertionError("no fitting")):
            self.assertEqual(subject.run_study(output, resume=True), expected)
        self.assertEqual(subject.study._files(output), before)

    def test_namespace_and_control_path_overlap_are_refused_before_fitting(self):
        context = {"readout_identity": {}, "control_study": self.root / "control"}
        with mock.patch.object(subject, "ROOT", self.root), \
             mock.patch.object(subject, "load_context", return_value=context), \
             mock.patch.object(subject, "check_acceptance", return_value={}), \
             mock.patch.object(subject.model_runs, "_guard_output"), \
             mock.patch.object(subject.fitting, "fit_run", side_effect=AssertionError("no fitting")):
            with self.assertRaisesRegex(ValueError, "separate child"):
                subject.run_study(self.root / "outside")
        control = self.root / "control"
        control.mkdir()
        with self.assertRaisesRegex(ValueError, "overlaps"):
            subject.model_runs._guard_output(control / "nested", {"paths": {}, "prepared": self.root / "prepared"}, control)

    def _canonical_fixture(self):
        control = self.root / "control"
        output = self.root / "output"
        source = control / "canonical/seed1.json"
        expected = subject.study._sealed({"batch_hashes": ["a" * 64] * 1472,
            "final_data_generator_sha256": subject.engine.tensor_sha256(subject.make_data_generator(1).get_state())})
        atomic_json(source, expected)
        context = {"control_study": control, "prepared_manifest": {"identity": {"frozen": "inputs"}},
                   "partitions": {"train": object()}}
        cached = subject.study._sealed({"control_canonical_sha256": hash_file(source), "seed": 1,
            "prepared_identity": context["prepared_manifest"]["identity"],
            "batch_hashes": expected["batch_hashes"],
            "final_data_generator_sha256": expected["final_data_generator_sha256"], "fresh_replay_exact": True})
        return output, context, cached

    def test_cached_canonical_reuse_requires_identity_and_exact_sequence(self):
        output, context, cached = self._canonical_fixture()
        path = output / "canonical/seed1.json"
        atomic_json(path, cached)
        with mock.patch.object(subject, "epoch_batches", side_effect=AssertionError("cached replay must not run")):
            self.assertEqual(subject.canonical_inputs(output, context, 1), cached)
        for key, changed in (("seed", 2), ("prepared_identity", {"frozen": "changed"}),
                             ("batch_hashes", ["b" * 64] * 1472), ("fresh_replay_exact", False)):
            mutated = {k: copy.deepcopy(v) for k, v in cached.items() if k != "sha256"}
            mutated[key] = changed
            atomic_json(path, subject.study._sealed(mutated))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "resume evidence differs"):
                subject.canonical_inputs(output, context, 1)

    def test_fresh_canonical_replays_all_epochs_and_records_mismatch_before_fitting(self):
        output, context, expected = self._canonical_fixture()
        with mock.patch.object(subject, "epoch_batches", side_effect=lambda *a, **k: iter([{}] * 46)) as batches, \
             mock.patch.object(subject.engine, "batch_sha256", return_value="a" * 64), \
             mock.patch.object(subject.fitting, "fit_run", side_effect=AssertionError("no fitting")):
            actual = subject.canonical_inputs(output, context, 1)
        self.assertEqual(actual, expected)
        self.assertEqual(batches.call_count, 32)
        other = self.root / "mismatch"
        with mock.patch.object(subject, "epoch_batches", return_value=iter([{"diagnostic": "retained"}])), \
             mock.patch.object(subject.engine, "batch_sha256", return_value="b" * 64):
            with self.assertRaisesRegex(ValueError, "diagnostic retained"):
                subject.canonical_inputs(other, context, 1)
        self.assertTrue((other / "canonical/mismatch_seed1_step1.pt").is_file())
        self.assertFalse((other / "canonical/seed1.json").exists())

    def _control_fixture(self):
        control = self.root / "controls"
        backend = {"device": "cuda:0", "device_type": "cuda", "precision": "float32"}
        base = {"exploration_identity": {"original": "identity"}, "backend": backend}
        stage_map, models = {}, {}
        for variant in subject.VARIANTS:
            for seed in subject.SEEDS:
                relative = f"fits/lr_0p002/{variant}/seed{seed}"
                directory = control / relative
                atomic_json(directory / "manifest.json", {"variant": variant, "seed": seed})
                atomic_json(directory / "history.json", {"sampled_data_sha256": [str(seed) * 64] * 1472})
                stage_map[f"lr_0p002/{variant}/seed{seed}"] = {"path": relative, "manifest_sha256": hash_file(directory / "manifest.json")}
                models[directory] = {"variant": variant, "seed": seed, "max_lr": .002,
                    "epochs": 32, "completed_steps": 1472, "parameter_count": 417218,
                    "backend": backend, "qa_training_only": False}
        for seed in subject.SEEDS:
            atomic_json(control / f"canonical/seed{seed}.json", subject.study._sealed({"batch_hashes": [str(seed) * 64] * 1472}))
        old = subject.study._sealed({"kind": subject.exploration.KIND, "status": "complete",
                                    "identity": base["exploration_identity"], "fits": stage_map,
                                    "files": subject.study._files(control)})
        atomic_json(control / "manifest.json", old)
        control_hash = hash_file(control / "manifest.json")
        verification = self.root / "verification/verification.json"
        atomic_json(verification, subject.study._sealed({"status": "passed", "study_manifest_sha256": control_hash,
            "backend": backend, "all_saved_model_predictions_exact": True,
            "canonical_inputs_and_seed_initialization_exact": True, "files": {}}))
        return control, verification, base, models

    def _control_patches(self, control, verification, base, models):
        stack = ExitStack()
        stack.enter_context(mock.patch.object(subject.exploration, "load_context", return_value=base))
        stack.enter_context(mock.patch.object(subject, "CONTROL_SHA256", hash_file(control / "manifest.json")))
        stack.enter_context(mock.patch.object(subject, "VERIFICATION_SHA256", hash_file(verification)))
        stack.enter_context(mock.patch.object(subject, "sources", return_value={"source": "fixture"}))
        verify = stack.enter_context(mock.patch.object(subject.exploration_engine, "verify_run", side_effect=lambda path: models[Path(path)]))
        for module, name in ((subject.exploration_engine, "fit_run"), (subject.fitting, "fit_run"), (subject.engine, "fit_model")):
            stack.enter_context(mock.patch.object(module, name, side_effect=AssertionError("Control reuse must never fit")))
        return stack, verify

    def test_reuses_six_verified_controls_without_any_fitting_or_file_changes(self):
        control, verification, base, models = self._control_fixture()
        before = subject.study._files(control)
        stack, verify = self._control_patches(control, verification, base, models)
        with stack:
            context = subject.load_context(control_study=control, control_verification=verification)
        self.assertEqual(len(context["controls"]), 6)
        self.assertEqual(verify.call_count, 6)
        self.assertEqual(before, subject.study._files(control))
        self.assertEqual(context["readout_identity"]["control_manifest_sha256"], hash_file(control / "manifest.json"))

    def test_control_recipe_drift_is_rejected_before_reuse(self):
        control, verification, base, models = self._control_fixture()
        next(iter(models.values()))["max_lr"] = .004
        stack, _ = self._control_patches(control, verification, base, models)
        with stack, self.assertRaisesRegex(ValueError, "Control recipe"):
            subject.load_context(control_study=control, control_verification=verification)


if __name__ == "__main__":
    unittest.main()
