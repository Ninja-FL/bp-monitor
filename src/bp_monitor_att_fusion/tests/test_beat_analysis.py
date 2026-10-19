"""Independent numerical checks for frozen BS4 analysis; no model fitting."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bp_monitor_att_fusion import beat_analysis as a
from bp_monitor_att_fusion.runtime import hash_file, hash_json


def fixture(train_rows=3, validation_rows=4):
    targets = {"train": np.zeros((train_rows, 2)), "validation": np.zeros((validation_rows, 2))}
    predictions = {variant: {seed: {part: np.zeros((32, len(value), 2), dtype=np.float32)
                                   for part, value in targets.items()} for seed in range(3)} for variant in a.VARIANTS}
    return predictions, targets, [str(index // 2) for index in range(validation_rows)]


class BeatAnalysisTests(unittest.TestCase):
    def test_contract_policies_and_array_shapes(self):
        p, t, s = fixture()
        summary, arrays = a.analyze(p, t, s)
        json.dumps(summary, allow_nan=False)
        self.assertEqual(summary["counts"]["models"], 12)
        self.assertEqual(summary["checkpoint_policy"]["primary"], "fixed_final_epoch_32")
        self.assertFalse(summary["checkpoint_policy"]["ensemble_epoch_selected"])
        self.assertFalse(summary["selection"]["automatic_promotion"])
        self.assertEqual(len(arrays), 48)
        for path, value in arrays.items():
            self.assertEqual(value.dtype, np.float64)
            self.assertTrue(np.isfinite(value).all())
            if path.startswith("bootstrap/"):
                self.assertEqual(value.shape, (10000, 3))
        for policy in a.POLICIES:
            for name, value in summary["contrasts"][policy].items():
                formal = policy == "final" and name in a.PRIMARY_CONTRASTS
                self.assertEqual(value["classification"] is not None, formal)
                if formal:
                    self.assertEqual(value["classification"]["outcome"], "inconclusive")

    def test_ensemble_scores_mean_prediction_and_float64_precedes_mean(self):
        p, t, s = fixture()
        for seed, value in enumerate([2**24, 1, -(2**24)]):
            p[a.VARIANTS[1]][seed]["validation"][:] = value
        summary, arrays = a.analyze(p, t, s)
        result = summary["variants"][a.VARIANTS[1]]["ensemble"]["final"]["validation"]
        self.assertEqual(result["weighted_mae"], 1/3)
        np.testing.assert_array_equal(arrays[f"ensembles/{a.VARIANTS[1]}/validation.npy"], 1/3)
        self.assertGreater(summary["variants"][a.VARIANTS[1]]["per_seed"]["0"]["final"]["validation"]["weighted_mae"], 100)

    def test_independent_per_seed_best_applies_to_train_and_never_replaces_final(self):
        p, t, s = fixture()
        variant = a.VARIANTS[3]
        for seed, epoch in enumerate([2, 7, 11]):
            p[variant][seed]["validation"][:] = 10
            p[variant][seed]["train"][:] = 20
            p[variant][seed]["validation"][epoch-1] = seed+1
            p[variant][seed]["train"][epoch-1] = seed+5
            p[variant][seed]["train"][30] = 0
        summary, arrays = a.analyze(p, t, s)
        result = summary["variants"][variant]["ensemble"]
        self.assertEqual(result["best_validation_selected"]["epochs_by_seed"], {"0": 2, "1": 7, "2": 11})
        self.assertEqual(result["best_validation_selected"]["train"]["weighted_mae"], 6)
        self.assertEqual(result["best_validation_selected"]["validation"]["weighted_mae"], 2)
        self.assertEqual(result["final"]["validation"]["weighted_mae"], 10)
        np.testing.assert_array_equal(arrays[f"ensembles/{variant}/best_train.npy"], 6)
        self.assertEqual(summary["contrasts"]["final"]["timing_D_minus_C"]["classification"]["outcome"], "negative")

    def test_best_epoch_strict_tolerance_and_incumbent(self):
        self.assertEqual(a.best_epoch([{"weighted_mae": a.TOLERANCE}, {"weighted_mae": 0.}]), 1)
        self.assertEqual(a.best_epoch([{"weighted_mae": np.nextafter(a.TOLERANCE, np.inf)}, {"weighted_mae": 0.}]), 2)
        self.assertEqual(a.best_epoch([{"weighted_mae": 3e-9}, {"weighted_mae": 2.5e-9}, {"weighted_mae": 1e-9}]), 3)

    def test_classification_requires_every_promising_condition(self):
        difference = dict(zip(a.METRICS, [-1., -.5, -.8]))
        interval = {key: [-2., -.1] for key in a.METRICS}
        seeds = {str(seed): {"weighted_mae": -1. if seed < 2 else 1.} for seed in range(3)}
        self.assertEqual(a.classify(difference, interval, seeds)["outcome"], "promising")
        bad_target = dict(difference, dbp_mae=1.)
        self.assertEqual(a.classify(bad_target, interval, seeds)["outcome"], "inconclusive")
        seeds["1"]["weighted_mae"] = 0.
        self.assertEqual(a.classify(difference, interval, seeds)["outcome"], "inconclusive")
        interval["weighted_mae"] = [.01, .1]
        self.assertEqual(a.classify(difference, interval, seeds)["outcome"], "negative")
        interval["weighted_mae"] = [a.TOLERANCE, .1]
        self.assertEqual(a.classify(difference, interval, seeds)["outcome"], "inconclusive")

    def test_all_eight_bootstraps_equal_expanded_record_reference(self):
        p, t, _ = fixture(2, 7)
        rng = np.random.default_rng(212)
        t["validation"][:] = rng.normal(size=(7, 2)) + [120, 80]
        subjects = ["z", "a", "a", "b", "z", "a", "z"]
        selected = {policy: {} for policy in a.POLICIES}
        for variant in a.VARIANTS:
            final, best = [], []
            for seed in range(3):
                p[variant][seed]["validation"][:] = t["validation"] + rng.normal(size=(32, 7, 2))
                values = p[variant][seed]["validation"].astype(np.float64)
                mae = abs(values-t["validation"]).mean(axis=1)
                scores = .6*mae[:, 0]+.4*mae[:, 1]
                index = 0
                for candidate in range(1, 32):
                    if scores[index]-scores[candidate] > 1e-9:
                        index = candidate
                final.append(values[-1]); best.append(values[index])
            selected["final"][variant] = sum(final)/3
            selected["best_validation_selected"][variant] = sum(best)/3
        summary, arrays = a.analyze(p, t, subjects)
        groups = [np.flatnonzero(np.array(subjects) == name) for name in sorted(set(subjects))]
        draws = np.random.default_rng(20261012).integers(0, 3, (10000, 3))
        # Check all draws using independent expanded-record multiplicity rather
        # than the implementation's subject-sum/subject-count arithmetic.
        record_draws = [np.concatenate([groups[i] for i in draw]) for draw in draws]
        for policy in a.POLICIES:
            for name, (first, second) in a.CONTRASTS.items():
                expected = np.empty((10000, 3))
                for index, rows in enumerate(record_draws):
                    delta = (abs(selected[policy][first][rows]-t["validation"][rows]).mean(axis=0)
                             - abs(selected[policy][second][rows]-t["validation"][rows]).mean(axis=0))
                    expected[index] = [*delta, .6*delta[0]+.4*delta[1]]
                value = summary["contrasts"][policy][name]
                np.testing.assert_allclose(arrays[value["bootstrap_array"]], expected, rtol=0, atol=2e-14)
                interval = np.quantile(expected, [.025, .975], axis=0, method="linear")
                for col, key in enumerate(a.METRICS):
                    np.testing.assert_allclose(value["interval95"][key], interval[:, col], rtol=0, atol=2e-14)

    def test_grouped_bootstrap_retains_recording_weights(self):
        p, t, _ = fixture(2, 4)
        for seed in range(3):
            p[a.VARIANTS[1]][seed]["validation"][:] = [[9, 9], [0, 0], [0, 0], [0, 0]]
        summary, arrays = a.analyze(p, t, ["a", "b", "b", "b"])
        value = summary["contrasts"]["final"]["retention_B_minus_A"]
        self.assertEqual(value["difference"]["weighted_mae"], 2.25)
        self.assertEqual(set(np.round(arrays[value["bootstrap_array"]][:, 2], 6)), {0., 2.25, 9.})

    def test_inputs_are_not_mutated(self):
        p, t, s = fixture()
        old = copy.deepcopy((p, t))
        a.analyze(p, t, s)
        for variant in a.VARIANTS:
            for seed in range(3):
                for part in a.PARTITIONS:
                    np.testing.assert_array_equal(p[variant][seed][part], old[0][variant][seed][part])
        for part in a.PARTITIONS:
            np.testing.assert_array_equal(t[part], old[1][part])

    def test_rejects_incomplete_models_seeds_shapes_and_nonfinite(self):
        for mutation in (
            lambda p,t,s: p.pop(a.VARIANTS[0]),
            lambda p,t,s: p[a.VARIANTS[0]].pop(2),
            lambda p,t,s: p[a.VARIANTS[0]][0].update(validation=np.zeros((31,4,2))),
            lambda p,t,s: p[a.VARIANTS[0]][0]["validation"].fill(np.nan),
            lambda p,t,s: t.update(train=np.zeros((3,2),dtype=int)),
            lambda p,t,s: s.pop(),
            lambda p,t,s: s.__setitem__(0,""),
        ):
            p,t,s = fixture(); mutation(p,t,s)
            with self.assertRaises(ValueError):
                a.analyze(p,t,s)

    def test_rejects_boolean_seed_alias_and_integer_subjects(self):
        p,t,s = fixture()
        p[a.VARIANTS[0]][False] = p[a.VARIANTS[0]].pop(0)
        with self.assertRaises(ValueError): a.analyze(p,t,s)
        p,t,s = fixture()
        with self.assertRaises(ValueError): a.analyze(p,t,[0,0,1,1])

    def test_coverage_retains_full_short_missing_and_empty_group(self):
        p,t,s = fixture()
        for variant in a.VARIANTS:
            for seed in range(3): p[variant][seed]["validation"][:] = 2
        _,arrays = a.analyze(p,t,s)
        result = a.coverage_metrics(arrays,t,{"train":np.array([32,1,0]),"validation":np.array([99,32,0,0])})
        self.assertEqual([x["recordings"] for x in result["validation"].values()], [2,0,2])
        self.assertIsNone(result["validation"]["short_1_to_31"]["variants"][a.VARIANTS[0]]["final"])
        self.assertEqual(result["validation"]["unavailable_0"]["variants"][a.VARIANTS[0]]["final"]["weighted_mae"],2)
        with self.assertRaises(ValueError): a.coverage_metrics(arrays,t,{"train":np.array([32.,1.,0.]),"validation":np.array([1,2,3,4])})

    def test_report_checksum_guard_detects_corruption_and_extra_files(self):
        path = Path(__file__).resolve().parents[3] / "scripts/report_track1_att_fusion_bs4.py"
        spec = importlib.util.spec_from_file_location("bs4_report_test", path)
        report = importlib.util.module_from_spec(spec); spec.loader.exec_module(report)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/"payload").write_text("original")
            manifest = {"status":"complete","files":{"payload":hash_file(root/"payload")}}
            manifest["manifest_sha256"] = hash_json(manifest)
            (root/"manifest.json").write_text(json.dumps(manifest))
            self.assertEqual(report._sealed(root/"manifest.json"),manifest)
            report._verify_files(root,manifest,"manifest.json")
            (root/"extra").write_text("unbound")
            with self.assertRaises(ValueError): report._verify_files(root,manifest,"manifest.json")
            (root/"extra").unlink(); (root/"payload").write_text("corrupt")
            with self.assertRaises(ValueError): report._verify_files(root,manifest,"manifest.json")

    def test_report_separates_failure_diagnostics_and_accounts_discarded_updates(self):
        path = Path(__file__).resolve().parents[3] / "scripts/report_track1_att_fusion_bs4.py"
        spec = importlib.util.spec_from_file_location("bs4_report_resource_test", path)
        report = importlib.util.module_from_spec(spec); spec.loader.exec_module(report)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fits, histories = {}, {}
            for variant in a.VARIANTS:
                for seed in a.SEEDS:
                    key = f"{variant}/seed{seed}"
                    directory = root/"fits"/key
                    directory.mkdir(parents=True)
                    for name in ("best.pt", "final.pt", "latest.pt"):
                        (directory/name).write_bytes(b"checkpoint")
                    (directory/"attempts.json").write_text(json.dumps([{"attempt":1,"status":"complete"}]))
                    fits[key] = {"resources":{},"parameter_count":a.PARAMETER_COUNTS[variant]}
                    histories[key] = {"steps":[{}]*1472,"epochs":[{"epoch":i+1,"optimizer_steps":46} for i in range(32)]}
            failed_key = f"{a.VARIANTS[2]}/seed0"
            directory = root/"fits"/failed_key
            diagnostic = directory/"mismatch_attempt1_step304.pt"
            diagnostic.write_bytes(b"retained diagnostic")
            (directory/"attempts.json").write_text(json.dumps([
                {"attempt":1,"status":"interrupted","last_committed_epoch":6,
                 "error":"ValueError: Canonical sampled training input mismatch at step 304; batch and RNG saved"},
                {"attempt":2,"status":"complete"}]))
            resources = report._resources(root,fits,histories)
            self.assertEqual(resources["checkpoint_count"],36)
            self.assertEqual(resources["checkpoint_bytes"],36*len(b"checkpoint"))
            self.assertEqual(resources["diagnostic_count"],1)
            self.assertEqual(resources["diagnostic_bytes"],len(b"retained diagnostic"))
            self.assertEqual(resources["diagnostics"][0]["sha256"],hash_file(diagnostic))
            self.assertEqual(resources["identified_discarded_successful_updates"],27)
            self.assertEqual(resources["total_successful_updates_lower_bound"],17691)
            self.assertEqual(resources["interruptions_unknown_discarded_updates"],0)
            unexpected = directory/"epoch7.pt"; unexpected.write_bytes(b"not permitted")
            with self.assertRaisesRegex(ValueError,"Unexpected retained"):
                report._resources(root,fits,histories)
            unexpected.unlink(); diagnostic.unlink()
            with self.assertRaisesRegex(ValueError,"diagnostic evidence is missing"):
                report._resources(root,fits,histories)

    def test_report_recovery_lineage_verifies_original_archived_bytes(self):
        path = Path(__file__).resolve().parents[3] / "scripts/report_track1_att_fusion_bs4.py"
        spec = importlib.util.spec_from_file_location("bs4_report_lineage_test", path)
        report = importlib.util.module_from_spec(spec); spec.loader.exec_module(report)
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary); study=base/"study"; archive=base/"archive"
            (study/"attempts").mkdir(parents=True); archive.mkdir()
            def save(path,payload):
                value=dict(payload); value["sha256"]=hash_json(value)
                path.write_text(json.dumps(value)); return hash_file(path)
            (archive/"old.pt").write_bytes(b"original recovery checkpoint")
            incident_path=study/"incident.json"
            incident_hash=save(incident_path,{"files":{"old.pt":hash_file(archive/"old.pt")}})
            archive_hash=save(archive/"manifest.json",{"kind":"att_fusion_bs4_incident_archive","status":"preserved",
                "study":str(study),"incident_sha256":incident_hash,"files":{"old.pt":hash_file(archive/"old.pt")}})
            audit=base/"audit.json";audit.write_text("{}")
            review=base/"review.json"
            review_hash=save(review,{"action":"resume_bs4","reviewed":True,"study_path":str(study),
                "incident_sha256":incident_hash,"incident_archive":{"path":str(archive),"manifest_sha256":archive_hash},
                "audit":{"path":str(audit),"sha256":hash_file(audit)},"discarded_successful_updates":27,
                "sources_and_tolerances_unchanged":True,"reason":"Verified exact epoch-boundary recovery", "decision":"test"})
            save(study/"attempts/attempt_0002_started.json",{"attempt":2,"resume":True,
                "review":{"path":str(review),"sha256":review_hash,"incident_path":str(incident_path),"incident_sha256":incident_hash}})
            lineage=report._recovery_lineage(study)
            self.assertEqual(len(lineage),1)
            self.assertEqual(lineage[0]["discarded_successful_updates"],27)
            self.assertEqual(lineage[0]["archived_files"],1)
            self.assertEqual(lineage[0]["review"]["sha256"],review_hash)
            (archive/"old.pt").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError,"Artifact checksum differs"):
                report._recovery_lineage(study)

    def test_report_artifact_restoration_binds_damaged_and_original_bytes(self):
        path = Path(__file__).resolve().parents[3] / "scripts/report_track1_att_fusion_bs4.py"
        spec = importlib.util.spec_from_file_location("bs4_report_repair_test", path)
        report = importlib.util.module_from_spec(spec); spec.loader.exec_module(report)
        with tempfile.TemporaryDirectory() as temporary:
            base=Path(temporary); study=base/"study"; damaged=base/"damaged"
            study.mkdir();damaged.mkdir()
            def save(path,payload):
                value=dict(payload);value["sha256"]=hash_json(value)
                path.write_text(json.dumps(value));return hash_file(path)
            relative="latest.pt"
            (study/relative).write_bytes(b"e")
            (damaged/relative).write_bytes(b"%")
            good_hash=hash_file(study/relative);bad_hash=hash_file(damaged/relative)
            incident=study/"incident.json"
            incident_hash=save(incident,{"files":{relative:bad_hash}})
            archive_hash=save(damaged/"manifest.json",{"kind":"att_fusion_bs4_incident_archive","status":"preserved",
                "study":str(study),"incident_sha256":incident_hash,"files":{relative:bad_hash}})
            backups=[]
            for name in ("source","supporting"):
                directory=base/name;directory.mkdir();(directory/relative).write_bytes(b"e")
                digest=save(directory/"manifest.json",{"files":{relative:good_hash}})
                backups.append({"path":str(directory/relative),"sha256":good_hash,
                    "archive_manifest":{"path":str(directory/"manifest.json"),"sha256":digest}})
            value={"kind":"att_fusion_bs4_exact_artifact_restoration","status":"exact_bytes_restored",
                "optimizer_updates":0,"discarded_updates":0,"root_cause_resolved":False,
                "all_other_bound_files_unchanged":True,"study_path":str(study),
                "original_incident":{"path":str(incident),"sha256":incident_hash},
                "damaged_archive":{"path":str(damaged),"manifest_sha256":archive_hash},
                "restored_file":relative,"expected_sha256":good_hash,"damaged_sha256":bad_hash,
                "source_backup":backups[0],"supporting_backup":backups[1],"bytes":1,
                "byte_differences":[{"offset":0,"expected_byte":101,"observed_byte":37,"xor":64,"changed_bits":1}],
                "zip_bad_member_before":"archive/data.pkl","zip_bad_member_after":None}
            receipt=base/"repair.json";digest=save(receipt,value)
            result=report._artifact_repair(study,{"path":str(receipt),"sha256":digest})
            self.assertEqual(result["optimizer_updates"],0)
            self.assertEqual(result["byte_differences"],value["byte_differences"])
            self.assertEqual(result["expected_sha256"],good_hash)
            value["byte_differences"][0]["offset"]=1
            digest=save(receipt,value)
            with self.assertRaisesRegex(ValueError,"byte-difference evidence differs"):
                report._artifact_repair(study,{"path":str(receipt),"sha256":digest})
            value["optimizer_updates"]=1;digest=save(receipt,value)
            with self.assertRaisesRegex(ValueError,"scope differs"):
                report._artifact_repair(study,{"path":str(receipt),"sha256":digest})

    def test_report_rejected_archive_copy_never_becomes_valid_model_evidence(self):
        path = Path(__file__).resolve().parents[3] / "scripts/report_track1_att_fusion_bs4.py"
        spec = importlib.util.spec_from_file_location("bs4_report_copy_test", path)
        report = importlib.util.module_from_spec(spec); spec.loader.exec_module(report)
        with tempfile.TemporaryDirectory() as temporary:
            base=Path(temporary);study=base/"study";partial=base/"partial"
            study.mkdir();partial.mkdir();relative="latest.pt"
            (study/relative).write_bytes(b"e");(partial/relative).write_bytes(b"%")
            def save(path,payload):
                value=dict(payload);value["sha256"]=hash_json(value)
                path.write_text(json.dumps(value));return hash_file(path)
            expected=hash_file(study/relative);observed=hash_file(partial/relative)
            incident=study/"incident.json";incident_hash=save(incident,{"files":{relative:expected}})
            value={"kind":"att_fusion_bs4_archive_copy_rejection","status":"rejected","optimizer_updates":0,
                "root_cause_resolved":False,"source_unchanged_and_matches_fit_manifest":True,
                "source_incident":{"path":str(incident),"sha256":incident_hash},"partial_archive_path":str(partial),
                "files":{relative:observed},"relative_file":relative,"source_file":str(study/relative),
                "expected_sha256":expected,"observed_copy_sha256":observed,"bytes":1,"different_bytes":1,
                "first_differences":[{"offset":0,"expected_byte":101,"observed_byte":37,"xor":64}],
                "copy_zip_first_bad_crc_member":"archive/data.pkl"}
            receipt=base/"rejection.json";digest=save(receipt,value)
            result=report._archive_copy_rejection(study,{"path":str(receipt),"sha256":digest})
            self.assertEqual(result["status"],"rejected")
            self.assertEqual(result["optimizer_updates"],0)
            self.assertEqual(result["partial_archive_bytes"],1)
            (partial/"unbound.pt").write_bytes(b"unbound")
            with self.assertRaisesRegex(ValueError,"partial archive inventory differs"):
                report._archive_copy_rejection(study,{"path":str(receipt),"sha256":digest})
            (partial/"unbound.pt").unlink();(study/relative).write_bytes(b"changed source")
            with self.assertRaisesRegex(ValueError,"source/copy binding differs"):
                report._archive_copy_rejection(study,{"path":str(receipt),"sha256":digest})


if __name__ == "__main__":
    unittest.main()
