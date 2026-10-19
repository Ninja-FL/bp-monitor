"""Incident-scoped recovery is file-only, preserves originals, and excludes one seed."""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
SPEC = importlib.util.spec_from_file_location("att_fusion_m4_recovery", ROOT / "scripts/recover_track1_att_fusion_m4.py")
recovery = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(recovery)
from bp_monitor_att_fusion import study
from bp_monitor_att_fusion.runtime import atomic_json, hash_file, hash_json, read_json


def diagnosis_fixture():
    histories = {}
    for variant in study.VARIANTS:
        for seed in study.SEEDS:
            hashes = [f"seed{seed}step{index}" for index in range(368)]
            if variant == "matched_global_v1" and seed == 0:
                hashes[290] = "anomalous"
            histories[f"{variant}/seed{seed}"] = {"initial_state_sha256": f"init{seed}",
                "final_data_generator_sha256": f"rng{seed}", "sampled_data_sha256": hashes}
    identity = {"backend": {"device_type": "cuda", "device": "cuda:0"}, "model_sources": {"model": "hash"}}
    failure = {"kind": "technical_pairing_guard_failure", "all_six_final_fits_complete": True,
        "validation_scores_computed": False, "study_manifest_created": False, "guard_weakened": False,
        "mismatch": {"seed": 0, "step": 291, "epoch": 7, "batch_in_epoch": 15,
                     "global_sha256": "anomalous", "temporal_sha256": "seed0step290"}}
    replay = {"status": "completed", "training_performed": False, "validation_metrics_computed": False,
        "backend": identity["backend"], "source": identity["model_sources"], "records": []}
    for repeat in range(3):
        replay["records"].append({"repeat": repeat,
            "hashes": histories["temporal_patch_v1/seed0"]["sampled_data_sha256"].copy(),
            "final_generator_sha256": "rng0", "cpu_cuda_transfer_differences": [],
            "mismatch_steps": {"matched_global_v1": [291], "temporal_patch_v1": []}})
    return failure, replay, identity, histories


class RecoveryTests(unittest.TestCase):
    def test_three_canonical_replays_establish_only_the_declared_technical_restart(self):
        failure, replay, identity, histories = diagnosis_fixture()
        recovery._diagnosis(failure, replay, identity, histories)
        for kind in ("extra_mismatch", "transfer", "missing_repeat", "scored", "backend"):
            f, r, i, h = copy.deepcopy((failure, replay, identity, histories))
            if kind == "extra_mismatch":
                h["matched_global_v1/seed1"]["sampled_data_sha256"][10] = "unexpected"
            elif kind == "transfer":
                r["records"][1]["cpu_cuda_transfer_differences"] = [291]
            elif kind == "missing_repeat":
                r["records"].pop()
            elif kind == "scored":
                f["validation_scores_computed"] = True
            else:
                r["backend"] = {"device_type": "cpu"}
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                recovery._diagnosis(f, r, i, h)

    def test_copy_exactly_five_seeds_preserves_all_original_files_without_fitting(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / "original", root / "recovered"
            source.mkdir()
            failure, replay, identity, _ = diagnosis_fixture()
            identity["study_sources"] = {"study": "hash"}
            for name in recovery.ROOT_METADATA:
                atomic_json(source / name, {"fixture": name})
            stages = {}
            for variant in study.VARIANTS:
                for seed in study.SEEDS:
                    model_path = Path("models") / variant / f"seed{seed}" / "attempt_0001"
                    prediction_path = Path("validation") / variant / f"seed{seed}" / "attempt_0001"
                    for path in (model_path, prediction_path):
                        (source / path).mkdir(parents=True)
                        (source / path / "fixture.txt").write_text(f"{variant} {seed} {path}")
                    stage = {"variant": variant, "seed": seed, "model_path": str(model_path),
                        "prediction_path": str(prediction_path), "model_manifest_sha256": "modelhash",
                        "prediction_receipt_sha256": "predictionhash"}
                    stage_path = study._stage_path(source, variant, seed)
                    stage_path.parent.mkdir(exist_ok=True)
                    atomic_json(stage_path, stage)
                    stages[f"{variant}/seed{seed}"] = stage
            original = study._files(source)
            failure["files"] = original
            failure_path, replay_path = root / "failure.json", root / "replay.json"
            atomic_json(failure_path, failure)
            atomic_json(replay_path, replay)
            with patch.object(recovery, "validate_source", return_value=(failure, replay, identity, stages)), \
                    patch.object(recovery.model_runs, "model_sources", return_value=identity["model_sources"]), \
                    patch.object(recovery.study, "study_sources", return_value=identity["study_sources"]), \
                    patch.object(recovery.model_runs, "fit_run", side_effect=AssertionError("recovery cannot fit")), \
                    patch.object(recovery.study.comparison, "analyze", side_effect=AssertionError("recovery cannot score")):
                receipt = recovery.prepare_recovery(source, output, failure=failure_path, replay=replay_path)
                with self.assertRaises(ValueError):
                    recovery.prepare_recovery(source, output, failure=failure_path, replay=replay_path)
            self.assertEqual(study._files(source), original)
            self.assertEqual(len(receipt["retained_stages"]), 5)
            self.assertEqual(receipt["planned_restart"]["additional_full_fits"], 1)
            self.assertEqual(receipt["planned_restart"]["seed"], 0)
            self.assertFalse(receipt["training_performed"])
            self.assertFalse(receipt["validation_scores_computed"])
            self.assertFalse((output / "models/matched_global_v1/seed0").exists())
            self.assertFalse(study._stage_path(output, "matched_global_v1", 0).exists())
            for name, digest in receipt["copied_files"].items():
                self.assertEqual(hash_file(output / name), original[name])
                self.assertEqual(digest, original[name])
            study._check_sealed(read_json(output / "recovery.json"))

    def test_modified_original_snapshot_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "checkpoint.pt").write_bytes(b"original")
            failure = {"files": study._files(root)}
            (root / "checkpoint.pt").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksums"):
                recovery._original_unchanged(root, failure)


if __name__ == "__main__":
    unittest.main()
