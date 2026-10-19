"""Independent M5 evidence checks; synthetic inputs only, without fitting."""
from __future__ import annotations

import copy
from contextlib import ExitStack
import importlib.util
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
SPEC = importlib.util.spec_from_file_location("m5_verification", ROOT / "scripts/verify_track1_att_fusion_m5.py")
verifier = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verifier)

from bp_monitor_att_fusion import readout_analysis as production
from bp_monitor_att_fusion.runtime import atomic_json, hash_file, hash_json


def fixture():
    rng = np.random.default_rng(521)
    targets = {"train": rng.normal(size=(3, 2)) + [120, 80],
               "validation": rng.normal(size=(7, 2)) + [120, 80]}
    predictions = {readout: {variant: {seed: {
        part: (truth + rng.normal(scale=2 + seed, size=(32, len(truth), 2))).astype(np.float32)
        for part, truth in targets.items()} for seed in range(3)} for variant in verifier.VARIANTS}
        for readout in verifier.READOUTS}
    return predictions, targets, ["c", "a", "a", "b", "c", "a", "c"]


def seal(value):
    return {**value, "sha256": hash_json(value)}


def save_arrays(bundle, arrays):
    for name, values in arrays.items():
        (bundle / name).parent.mkdir(parents=True, exist_ok=True)
        np.save(bundle / name, values)


class ReadoutVerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_independent_four_cells_two_policies_all_10000_row_expansions(self):
        predictions, targets, subjects = fixture()
        expected, arrays = verifier.independent_analysis(predictions, targets, subjects)
        actual, actual_arrays = production.analyze(predictions, targets, subjects)
        self.assertLessEqual(verifier.compare_nested(actual, expected), 1e-10)
        self.assertEqual(set(arrays), set(actual_arrays))
        self.assertEqual(len(arrays), 26)
        for name, reference in arrays.items():
            if name.startswith("ensembles/"):
                np.testing.assert_array_equal(actual_arrays[name], reference)
            else:
                self.assertEqual(reference.shape, (10000, 3))
                np.testing.assert_allclose(actual_arrays[name], reference, atol=1e-10, rtol=0)

    def test_interaction_is_signed_cell_errors_with_shared_draws_and_recording_weights(self):
        predictions, targets, subjects = fixture()
        for truth in targets.values():
            truth[:] = 0
        offsets = {("cls_plus_globals", verifier.VARIANTS[0]): 2.,
                   ("cls_plus_globals", verifier.VARIANTS[1]): 3.,
                   ("cls_only", verifier.VARIANTS[0]): 1.,
                   ("cls_only", verifier.VARIANTS[1]): 1.}
        for readout in verifier.READOUTS:
            for variant in verifier.VARIANTS:
                for seed in verifier.SEEDS:
                    for value in predictions[readout][variant][seed].values():
                        value[:] = offsets[readout, variant]
                    # Subject b has one recording, a and c each have three.
                    if (readout, variant) == ("cls_only", verifier.VARIANTS[1]):
                        predictions[readout][variant][seed]["validation"][:, 3] += 7
        result, arrays = verifier.independent_analysis(predictions, targets, subjects, draws=100)
        delta = result["contrasts"]["final"]
        self.assertEqual(delta["readout_global"]["difference"]["weighted_mae"], -1.)
        self.assertEqual(delta["readout_temporal"]["difference"]["weighted_mae"], -1.)
        self.assertEqual(delta["interaction"]["difference"]["weighted_mae"], 0.)
        draws = np.random.default_rng(20261012).integers(0, 3, (100, 3))
        expected = [-1 + 7 * np.sum(draw == 1) /
            (3 * np.sum(draw == 0) + np.sum(draw == 1) + 3 * np.sum(draw == 2)) for draw in draws]
        for policy in verifier.POLICIES:
            np.testing.assert_allclose(arrays[f"bootstrap/{policy}/interaction.npy"][:, 2], expected, atol=1e-15)
            np.testing.assert_allclose(arrays[f"bootstrap/{policy}/interaction.npy"],
                arrays[f"bootstrap/{policy}/readout_temporal.npy"] - arrays[f"bootstrap/{policy}/readout_global.npy"],
                atol=1e-15, rtol=0)

    def test_best_per_seed_is_earliest_and_differs_from_final_without_bootstrap_reselection(self):
        predictions, targets, subjects = fixture()
        for truth in targets.values():
            truth[:] = 0
        for readout in verifier.READOUTS:
            for variant in verifier.VARIANTS:
                for seed in verifier.SEEDS:
                    for value in predictions[readout][variant][seed].values():
                        value[:] = 9
                        value[seed + 1] = seed + 1
                        value[seed + 8] = seed + 1
        summary, arrays = verifier.independent_analysis(predictions, targets, subjects, draws=10)
        for readout in verifier.READOUTS:
            for variant in verifier.VARIANTS:
                result = summary["readouts"][readout]["variants"][variant]["ensemble"]
                self.assertEqual(result["best_validation_selected"]["epochs_by_seed"], {"0": 2, "1": 3, "2": 4})
                self.assertEqual(result["best_validation_selected"]["validation"]["weighted_mae"], 2.)
                self.assertEqual(result["final"]["validation"]["weighted_mae"], 9.)
                np.testing.assert_array_equal(arrays[f"ensembles/{readout}/{variant}/best_validation.npy"],
                                              np.full((7, 2), 2.))
        self.assertEqual(verifier.best_epoch([1e-9, 0.] + [0.] * 30), 1)
        self.assertEqual(verifier.best_epoch([np.nextafter(1e-9, np.inf), 0.] + [0.] * 30), 2)

    def test_invalid_cells_nonfinite_predictions_and_subjects_rejected(self):
        for mutation in ("missing_control", "seed", "nonfinite", "subjects"):
            predictions, targets, subjects = fixture()
            if mutation == "missing_control":
                predictions.pop("cls_plus_globals")
            elif mutation == "seed":
                predictions["cls_only"][verifier.VARIANTS[0]].pop(2)
            elif mutation == "nonfinite":
                predictions["cls_only"][verifier.VARIANTS[0]][0]["validation"][0, 0, 0] = np.nan
            else:
                subjects[0] = ""
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                verifier.independent_analysis(predictions, targets, subjects, draws=10)

    def test_initialization_proof_recreates_control_and_narrow_head_without_rng_mutation(self):
        from bp_monitor_att_fusion import engine
        from bp_monitor_att_fusion.models import AttFusionNet
        previous = torch.get_rng_state().clone()
        for seed in verifier.SEEDS:
            results = []
            for variant in verifier.VARIANTS:
                old, new, proof = verifier.initial_reference(variant, seed)
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(seed)
                    self.assertEqual(old, engine.state_dict_sha256(AttFusionNet(variant).state_dict()))
                self.assertTrue(torch.equal(previous, torch.get_rng_state()))
                self.assertEqual(proof["head_seed"], 30000 + seed)
                self.assertEqual(proof["fresh_control_state_sha256"], old)
                self.assertEqual(proof["fresh_control_shared_state_sha256"], proof["initial_shared_state_sha256"])
                self.assertTrue(proof["shared_initialization_matches_fresh_control"])
                self.assertNotEqual(old, new)
                results.append((old, new, proof))
            self.assertEqual(results[0], results[1])

    def test_control_reference_requires_exact_original_and_copied_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            original, bundle = base / "original", base / "study"
            original.mkdir()
            key = f"{verifier.VARIANTS[0]}/seed0"
            copied = bundle / "controls" / key
            copied.mkdir(parents=True)
            for name in ("manifest.json", "history.json", "predictions.npz", "final.pt", "best.pt", "latest.pt"):
                (original / name).write_bytes(name.encode())
            context = {"controls": {key: {"directory": original, "manifest_sha256": hash_file(original / "manifest.json"),
                "manifest": {"resources": {"attempt_count": 1}}}}}
            reference = {"readout": "cls_plus_globals", "variant": verifier.VARIANTS[0], "seed": 0,
                "source_directory": str(original), "manifest_sha256": hash_file(original / "manifest.json"),
                "copied_path": f"controls/{key}", "history_sha256": hash_file(original / "history.json"),
                "predictions_sha256": hash_file(original / "predictions.npz"),
                "checkpoints": {name: hash_file(original / name) for name in ("final.pt", "best.pt", "latest.pt")},
                "resources": {"attempt_count": 1}, "parameter_count": 417218}
            for name in ("history.json", "predictions.npz"):
                shutil.copy2(original / name, copied / name)
            atomic_json(copied / "reference.json", reference)
            self.assertEqual(verifier.control_reference(bundle, key, reference, context), original)
            wrong = copy.deepcopy(reference)
            wrong["parameter_count"] = 361794
            with self.assertRaisesRegex(ValueError, "reference differs"):
                verifier.control_reference(bundle, key, wrong, context)
            (copied / "predictions.npz").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "copies"):
                verifier.control_reference(bundle, key, reference, context)
            shutil.copy2(original / "predictions.npz", copied / "predictions.npz")
            (original / "best.pt").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "reference differs"):
                verifier.control_reference(bundle, key, reference, context)

    def test_canonical_requires_fresh_exact_replay_and_original_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            control, bundle = root / "control", root / "study"
            (control / "canonical").mkdir(parents=True)
            (bundle / "canonical").mkdir(parents=True)
            context = {"control_study": control, "prepared_manifest": {"identity": {"id": "fixed"}}}
            for seed in verifier.SEEDS:
                old = {"batch_hashes": [f"{seed + index:064x}" for index in range(1472)],
                       "final_data_generator_sha256": f"{seed:064x}"}
                atomic_json(control / "canonical" / f"seed{seed}.json", seal(old))
                record = {**old, "seed": seed, "prepared_identity": context["prepared_manifest"]["identity"],
                    "control_canonical_sha256": hash_file(control / "canonical" / f"seed{seed}.json"),
                    "fresh_replay_exact": True}
                atomic_json(bundle / "canonical" / f"seed{seed}.json", seal(record))
            self.assertEqual(set(verifier.canonical_inputs(bundle, context)), set(verifier.SEEDS))
            record["batch_hashes"][48] = "bad"
            atomic_json(bundle / "canonical" / "seed2.json", seal(record))
            with self.assertRaisesRegex(ValueError, "Canonical inputs"):
                verifier.canonical_inputs(bundle, context)

    def test_replay_uses_correct_final_and_per_seed_best_for_all_48_partitions(self):
        from bp_monitor_att_fusion import engine, exploration_engine, readout_engine
        predictions, _, _ = fixture()
        details = {f"{readout}/{variant}/seed{seed}": {
            "directory": f"/{readout}/{variant}/seed{seed}", "best_epoch": seed + 2}
            for readout in verifier.READOUTS for variant in verifier.VARIANTS for seed in verifier.SEEDS}
        context = {"backend": {"device": "cuda:0"}, "partitions": {"train": "train", "validation": "validation"},
                   "preprocessing": {"identity": "unchanged"}}
        def predict(model, part, target_state, *, device):
            self.assertEqual(device, "cuda:0")
            self.assertEqual(target_state, context["preprocessing"])
            readout, variant, tag, checkpoint = model.parts[-4:]
            seed = int(tag[4:])
            epoch = 31 if checkpoint == "final.pt" else seed + 1
            return predictions[readout][variant][seed][part][epoch].copy()
        with patch.object(exploration_engine, "load_checkpoint", side_effect=lambda path, **kwargs: path) as old_load, \
             patch.object(readout_engine, "load_checkpoint", side_effect=lambda path, **kwargs: path) as new_load, \
             patch.object(engine, "predict", side_effect=predict) as replay, patch("builtins.print"):
            result = verifier.replay_checkpoints(context, details, predictions)
            self.assertEqual(len(result), 12)
            self.assertEqual(old_load.call_count, 12)
            self.assertEqual(new_load.call_count, 12)
            self.assertEqual(replay.call_count, 48)
            replay.side_effect = lambda *args, **kwargs: predict(*args, **kwargs).astype(np.float64)
            with self.assertRaisesRegex(ValueError, "replay differs"):
                verifier.replay_checkpoints(context, details, predictions)

    def test_cuda_receipt_binds_both_variants_isolation_sources_and_artifacts(self):
        from bp_monitor_att_fusion import readout_study
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original, bundle, prepared = root / "preflight", root / "study", root / "prepared"
            for folder in (original, bundle, prepared):
                folder.mkdir()
            atomic_json(prepared / "manifest.json", {"prepared": "fixed"})
            (original / "checkpoint.bin").write_bytes(b"prerequisite evidence")
            context = {"backend": {"device": "cuda:0"}, "prepared": prepared,
                "preprocessing": {"state_sha256": "fixed"}, "readout_identity": {"sources": readout_study.sources()}}
            record = {"status": "passed", "scope": "training_only_cuda_prerequisite",
                "backend": context["backend"], "sources": readout_study.sources(),
                "control_manifest_sha256": readout_study.CONTROL_SHA256,
                "prepared_manifest_sha256": hash_file(prepared / "manifest.json"), "preprocessing_state_sha256": "fixed",
                "validation_subjects_used_for_fitting_or_monitoring": False, "qa_final_scores_not_development_results": True,
                "total_training_only_fits": 6, "total_optimizer_updates": 24,
                "script_sha256": hash_file(ROOT / "scripts/verify_track1_att_fusion_m5_cuda.py"),
                "checks": {variant: {"exact_epoch_boundary_resume": True, "monitoring_on_off_identical_training": True,
                    "final_and_best_saved_predictions_exact": True, "checkpoint_file_count_each": 3,
                    "shared_initialization_matches_M4": True, "parameter_count": 361794,
                    "completed_training_only_fits": 3, "optimizer_updates": 12,
                    "intentional_interruption_after_epoch": 1} for variant in verifier.VARIANTS},
                "files": {"checkpoint.bin": hash_file(original / "checkpoint.bin")}}
            def save(value):
                atomic_json(original / "verification.json", value)
                atomic_json(bundle / "cuda_acceptance.json", value)
            save(record)
            self.assertTrue(verifier.verify_acceptance(bundle, context, original / "verification.json")["identity_exact"])
            for mutation in ("sources", "control", "scope", "resume", "shared", "count", "prepared", "script"):
                changed = copy.deepcopy(record)
                if mutation == "sources":
                    changed["sources"] = {}
                elif mutation == "control":
                    changed["control_manifest_sha256"] = "bad"
                elif mutation == "scope":
                    changed["validation_subjects_used_for_fitting_or_monitoring"] = True
                elif mutation in ("resume", "shared"):
                    key = "exact_epoch_boundary_resume" if mutation == "resume" else "shared_initialization_matches_M4"
                    changed["checks"][verifier.VARIANTS[0]][key] = False
                elif mutation == "count":
                    changed["checks"][verifier.VARIANTS[0]]["parameter_count"] = 417218
                elif mutation == "prepared":
                    changed["prepared_manifest_sha256"] = "bad"
                else:
                    changed["script_sha256"] = "bad"
                save(changed)
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    verifier.verify_acceptance(bundle, context, original / "verification.json")
            save(record)
            (original / "checkpoint.bin").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                verifier.verify_acceptance(bundle, context, original / "verification.json")

    def test_wrapper_blocks_all_fitting_preserves_artifacts_and_refuses_completed_output(self):
        from bp_monitor_att_fusion import data, engine, exploration_engine, model_runs, preparation, readout_engine, readout_study
        predictions, targets, subjects = fixture()
        report, arrays = production.analyze(predictions, targets, subjects)
        identity = {"immutable": "fixture"}
        context = {"readout_identity": identity, "readout_config": {"preservation_before": "fixture.json"},
            "targets_by_partition": targets, "subjects": subjects, "backend": {"device": "cuda:0"}}
        def replay(*args):
            for module, name in ((engine, "fit_model"), (exploration_engine, "fit_run"), (exploration_engine, "_fit_impl"),
                (readout_engine, "fit_run"), (readout_engine, "_fit_impl"), (data, "fit_preprocessing"), (preparation, "fit_preprocessing")):
                with self.assertRaisesRegex(AssertionError, "cannot fit"):
                    getattr(module, name)()
            return {"mocked_replay": {"exact": True}}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle, output, control = root / "study", root / "audit", root / "control"
            bundle.mkdir()
            control.mkdir()
            atomic_json(control / "manifest.json", {"fixed": "control"})
            context["control_study"] = control
            save_arrays(bundle, arrays)
            atomic_json(bundle / "metrics.json", report)
            inventory = {str(path.relative_to(bundle)): hash_file(path) for path in bundle.rglob("*") if path.is_file()}
            atomic_json(bundle / "manifest.json", seal({"kind": "att_fusion_m5_readout_study", "status": "complete",
                "identity": identity, "files": inventory}))
            with ExitStack() as stack:
                stack.enter_context(patch.object(readout_study, "load_context", return_value=context))
                stack.enter_context(patch.object(model_runs, "_guard_output"))
                stack.enter_context(patch.object(verifier, "preservation", return_value={"unchanged": True}))
                stack.enter_context(patch.object(verifier, "verify_acceptance", return_value={"passed": True}))
                stack.enter_context(patch.object(verifier, "audit_artifacts", return_value=(predictions, {}, 0.)))
                stack.enter_context(patch.object(verifier, "verify_report_metadata"))  # Synthetic subjects are intentionally smaller.
                stack.enter_context(patch.object(verifier, "replay_checkpoints", side_effect=replay))
                result = verifier.verify(bundle, output)
                self.assertEqual(result["status"], "passed")
                self.assertFalse(result["training_performed"])
                self.assertFalse(result["preprocessing_fitted"])
                self.assertEqual(len(list((output / "bootstrap").rglob("*.npy"))), 10)
                with self.assertRaisesRegex(ValueError, "fresh"):
                    verifier.verify(bundle, output)
                context["readout_identity"] = {"immutable": "changed_source"}
                with self.assertRaisesRegex(ValueError, "identity changed"):
                    verifier.verify(bundle, root / "new_audit")
                self.assertFalse((root / "new_audit").exists())
            self.assertEqual(verifier.audit.verify_file_manifest(bundle, "att_fusion_m5_readout_study")["files"], inventory)


if __name__ == "__main__":
    unittest.main()
