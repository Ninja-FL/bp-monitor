"""Independent failure checks and a relocated, end-to-end snapshot inference fixture."""
import csv
import json
from pathlib import Path

import numpy as np
import sys
import tempfile
import unittest
from scipy.io import savemat

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bp_monitor.experiments import baseline_validation as verifier
from bp_monitor.experiments.provenance import file_hash


def partition():
    subjects = ["0001", "0002", "0003"]
    validation = sorted(np.random.default_rng(42).permutation(subjects)[:1].tolist())
    train = [subject for subject in subjects if subject not in validation]
    manifest = {"seed": 42, "validation_subject_count": 1, "train_subjects": train,
                "validation_subjects": validation,
                "train_ids": [f"subject_{s}_{i}" for s in train for i in (1, 2)],
                "validation_ids": [f"subject_{s}_{i}" for s in validation for i in (1, 2)]}
    splits = {"seed": 42, "train": train, "val": validation, "test": []}
    config = {"seed": 42, "val_fraction": 1 / 3, "train_subjects": 2, "val_subjects": 1,
              "train_records": 4, "val_records": 2}
    return manifest, splits, config


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)














def make_raw_fixture(tmp_path):
    manifest, splits, config = partition()
    root = tmp_path / "raw"
    (root / "train").mkdir(parents=True)
    for index, subject in enumerate(sorted(splits["train"] + splits["val"])):
        savemat(root / "train" / f"{subject}.mat", {"sbpdbp": np.array([[100, 65], [110, 75], [120, 80]]) + index})
    return root, manifest, splits, config










def make_saved_run(tmp_path):
    import torch
    raw_fixture = make_raw_fixture(tmp_path)
    raw, manifest, splits, config = raw_fixture
    run = tmp_path / "moved_run"
    source = run / "source"
    source.mkdir(parents=True)
    (source / "Data_Loader.py").write_text('''from pathlib import Path
import numpy as np
import torch
from scipy.io import loadmat
from torch.utils.data import Dataset
class MISSION1BP_Dataset(Dataset):
    def __init__(self, folder, with_target):
        self.index = [(str(p), i) for p in sorted(Path(folder).glob("*.mat")) for i in (1, 2)]
    def __len__(self):
        return len(self.index)
    def __getitem__(self, index):
        path, i = self.index[index]
        cuff = loadmat(path)["sbpdbp"]
        labels = torch.tensor(((cuff[i-1] + cuff[i])/2)[::-1].copy(), dtype=torch.float32)
        return labels, labels, torch.zeros(4), torch.zeros(2), f"subject_{Path(path).stem}_{i}", ""
''')
    (source / "Baseline.py").write_text('''import torch
from Data_Loader import MISSION1BP_Dataset
class BiLSTM_BP(torch.nn.Module):
    def __init__(self, in_channels, demo_dim):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor([0.25, 0.5]))
        self.register_buffer("bp_mean", torch.zeros(2))
        self.register_buffer("bp_std", torch.ones(2))
    def forward(self, signals, demos):
        return signals, signals + self.bias
''')
    (source / "run_track1_baseline.py").write_text("# Original source fixture\n")
    targets, _ = verifier.load_raw_targets(raw, manifest)
    mean, deviation = verifier.training_scales(targets, manifest)
    config.update(data_root="/old/unavailable/raw", run_dir="/old/unavailable/run", epochs=2,
                  batch_size=2, parameters=2, bp_mean=mean.tolist(), bp_std=deviation.tolist(),
                  target_order=["DBP", "SBP"], normalization="training-subject targets only",
                  source_sha256={p.name: file_hash(p) for p in source.glob("*.py")})
    pred_rows = [{"ID": rid, "True_SBP": targets[rid][0], "True_DBP": targets[rid][1],
                  "Predicted_SBP": targets[rid][0] + 0.5, "Predicted_DBP": targets[rid][1] + 0.25}
                 for rid in manifest["validation_ids"]]
    write_csv(run / "best_val_predictions.csv", pred_rows)
    history = []
    for epoch in (1, 2):
        row = {"epoch": epoch, "train_records": 4, "val_records": 2}
        for phase in ("train", "val"):
            row.update({f"{phase}_{key}": value for key, value in
                        {"loss": 0.1, "sbp_mae": epoch * 0.5, "dbp_mae": epoch * 0.25, "weighted_mae": epoch * 0.4}.items()})
        history.append(row)
    write_csv(run / "epochs.csv", history)
    summary = {"status": "completed", "epochs_completed": 2, "best_epoch": 1, "best_val_weighted_mae": 0.4,
               "train_records": 4, "val_records": 2, "last_epoch": history[-1]}
    for name, data in (("config", config), ("summary", summary), ("splits", splits), ("split_manifest", manifest)):
        (run / f"{name}.json").write_text(json.dumps(data))
    split_file = tmp_path / "split.json"
    split_file.write_text(json.dumps(manifest))
    with verifier.source_modules(source) as (baseline, _):
        model = baseline.BiLSTM_BP(17, 4)
        model.bp_mean.copy_(torch.tensor(mean))
        model.bp_std.copy_(torch.tensor(deviation))
        for name, row in zip(("best.pt", "last.pt"), history):
            torch.save({"model_state_dict": model.state_dict(), "epoch": row["epoch"], "config": config,
                        "metrics": row, "output_order": ["DBP", "SBP"]}, run / name)
    return run, raw, split_file


class BaselineValidationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.tmp_path = Path(self.temporary.name)

    def test_seeded_partition_and_duplicate_record_failure(self):
        manifest, splits, config = partition()
        verifier.verify_split(manifest, splits, config)
        manifest["validation_ids"][1] = manifest["validation_ids"][0]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            verifier.verify_split(manifest, splits, config)


    def test_subject_leakage_is_rejected(self):
        manifest, splits, config = partition()
        manifest["validation_subjects"] = [manifest["train_subjects"][0]]
        with self.assertRaisesRegex(ValueError, "leakage"):
            verifier.verify_split(manifest, splits, config)


    def test_wrong_seed_split_is_rejected(self):
        manifest, splits, config = partition()
        manifest["validation_subjects"], manifest["train_subjects"] = ["0001"], ["0002", "0003"]
        splits.update(train=manifest["train_subjects"], val=manifest["validation_subjects"])
        with self.assertRaisesRegex(ValueError, "Seeded"):
            verifier.verify_split(manifest, splits, config)


    def test_weighted_mae_and_nonfinite_rejection(self):
        result = verifier.score([[100, 70], [120, 80]], [[110, 72], [120, 84]])
        assert result == {"records": 2, "sbp_mae": 5, "dbp_mae": 3, "weighted_mae": 4.2}
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            verifier.score([[100, 70]], [[np.nan, 70]])


    def test_training_scales_exclude_validation_and_constant_fallback(self):
        manifest, _, _ = partition()
        targets = {rid: [110, 80] for rid in manifest["train_ids"]}
        targets.update({rid: [999, -999] for rid in manifest["validation_ids"]})
        mean, scale = verifier.training_scales(targets, manifest)
        np.testing.assert_array_equal(mean, [80, 110])
        np.testing.assert_array_equal(scale, [1, 1])


    def test_relocation_precedes_stale_absolute_paths(self):
        tmp_path = self.tmp_path
        explicit, local = tmp_path / "relocated", tmp_path / "checkout"
        (explicit / "train").mkdir(parents=True)
        default = local / "data/bhi-2026-data-challenge-competition-track1"
        (default / "train").mkdir(parents=True)
        config = {"data_root": "/old/machine/unavailable"}
        assert verifier.resolve_data_root(config, explicit, local) == explicit
        assert verifier.resolve_data_root(config, None, local) == default
        with self.assertRaises(FileNotFoundError):
            verifier.resolve_data_root(config, tmp_path / "bad", local)


    def test_raw_cuff_average_and_inventory(self):
        raw_fixture = make_raw_fixture(self.tmp_path)
        root, manifest, _, _ = raw_fixture
        targets, hashes = verifier.load_raw_targets(root, manifest)
        np.testing.assert_array_equal(targets["subject_0001_1"], [105, 70])
        assert len(hashes) == 3
        savemat(root / "train" / "9999.mat", {"sbpdbp": [[100, 60], [120, 70]]})
        with self.assertRaisesRegex(ValueError, "subject inventory"):
            verifier.load_raw_targets(root, manifest)


    def test_invalid_cuff_shape(self):
        raw_fixture = make_raw_fixture(self.tmp_path)
        root, manifest, _, _ = raw_fixture
        savemat(root / "train" / "0001.mat", {"sbpdbp": np.ones((2, 3))})
        with self.assertRaisesRegex(ValueError, "cuff shape"):
            verifier.load_raw_targets(root, manifest)


    def test_saved_truth_mismatch_is_rejected(self):
        manifest = {"validation_ids": ["subject_0001_1"]}
        rows = [{"ID": "subject_0001_1", "True_SBP": "100", "True_DBP": "80", "Predicted_SBP": "100", "Predicted_DBP": "80"}]
        with self.assertRaisesRegex(ValueError, "Saved labels"):
            verifier.verify_saved_predictions(rows, manifest, {"subject_0001_1": [101, 80]}, {})


    def test_history_incomplete_or_bad_weighted_score(self):
        config = {"epochs": 1, "train_records": 4, "val_records": 2}
        row = {"epoch": "1", "train_records": "4", "val_records": "2"}
        for phase in ("train", "val"):
            row.update({f"{phase}_{key}": "1.0" for key in ("loss", *verifier.METRICS)})
        summary = {"status": "completed", "epochs_completed": 1, "train_records": 4, "val_records": 2,
                   "best_epoch": 1, "best_val_weighted_mae": 1}
        assert verifier.verify_history([row], config, summary)[0] is row
        with self.assertRaisesRegex(ValueError, "incomplete"):
            verifier.verify_history([], config, summary)
        row["val_weighted_mae"] = "2.0"
        with self.assertRaisesRegex(ValueError, "Epoch weighted"):
            verifier.verify_history([row], config, summary)


    def test_full_verification_relocated_snapshot_no_cache_no_writes(self):
        tmp_path = self.tmp_path
        saved_run = make_saved_run(self.tmp_path)
        run, raw, split = saved_run
        before = {str(path.relative_to(run)): file_hash(path) for path in run.rglob("*") if path.is_file()}
        out = tmp_path / "verification"
        result = verifier.evaluate(run, out, split, data_root=raw, device="cpu")
        assert result["status"] == "complete"
        assert result["maximum_prediction_difference_mmHg"] == 0
        assert result["saved_csv"]["weighted_mae"] == 0.4
        after = {str(path.relative_to(run)): file_hash(path) for path in run.rglob("*") if path.is_file()}
        assert before == after
        assert "/old/unavailable" not in (out / "report.md").read_text()
        with self.assertRaises(FileExistsError):
            verifier.evaluate(run, out, split, data_root=raw, device="cpu")


    def test_corrupt_source_refused_and_failure_recorded(self):
        tmp_path = self.tmp_path
        saved_run = make_saved_run(self.tmp_path)
        run, raw, split = saved_run
        with (run / "source/Baseline.py").open("a") as stream:
            stream.write("\n# changed source\n")
        out = tmp_path / "rejected"
        with self.assertRaisesRegex(ValueError, "snapshot hash"):
            verifier.evaluate(run, out, split, data_root=raw, device="cpu")
        assert json.loads((out / "status.json").read_text())["status"] == "failed"


    def test_refuses_output_inside_historical_run(self):
        saved_run = make_saved_run(self.tmp_path)
        run, raw, split = saved_run
        with self.assertRaisesRegex(ValueError, "outside the historical"):
            verifier.evaluate(run, run / "verification", split, data_root=raw, device="cpu")



if __name__ == "__main__":
    unittest.main()
