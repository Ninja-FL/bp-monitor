#!/usr/bin/env python3
"""Training-only CUDA prerequisite for monitored and recoverable M5 CLS-only fits."""
from pathlib import Path
import argparse
import json
import sys
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from bp_monitor_att_fusion import engine, model_runs
from bp_monitor_att_fusion import readout_study as exploration, readout_engine as fitting
from bp_monitor_att_fusion.runtime import atomic_json, hash_file, read_json
from bp_monitor_att_fusion.sampling import make_data_generator, epoch_batches


def verify(output, prepared=exploration.DEFAULT_PREPARED, device="cuda:0"):
    output = Path(output).resolve()
    model_runs._fresh(output)
    context = exploration.load_context(prepared, device=device)
    model_runs._guard_output(output, context)
    output.mkdir(parents=True, exist_ok=True)
    source = exploration.sources()
    train = model_runs._subset(context["partitions"]["train"], range(128))
    monitor = model_runs._subset(context["partitions"]["train"], range(32))
    target = context["targets_by_partition"]["train"]
    targets = {"train": target[:128].copy(), "validation": target[:32].copy()}
    generator = make_data_generator(0)
    canonical = [engine.batch_sha256(batch) for _ in range(2)
                 for batch in epoch_batches(train, generator=generator, batch_size=64, device="cpu")]
    scientific_step_keys = ("step", "epoch", "rows", "weighted_loss_standardized",
        "augmented_training_weighted_mae_mmhg", "learning_rate_used", "learning_rate_next",
        "beta1_used", "gradient_norm_before_clip", "all_gradients_finite", "sampled_data_sha256")
    checks = {}
    for variant in exploration.VARIANTS:
        arguments = dict(train=train, validation=monitor, targets=targets,
            target_state=context["preprocessing"], variant=variant, seed=0, max_lr=0.002,
            backend=context["backend"], identity={"scope": "training_only_cuda_acceptance",
                "source": source, "preprocessing_sha256": context["preprocessing"]["state_sha256"]},
            expected_batch_hashes=canonical, qa=True, epochs=2)
        baseline = output / variant / "uninterrupted"
        resumed = output / variant / "interrupted_then_resumed"
        unmonitored = output / variant / "without_monitoring"
        a = fitting.fit_run(baseline, **arguments)
        try:
            fitting.fit_run(resumed, qa_stop_after_epoch=1, **arguments)
        except fitting.QAEpochStop:
            pass
        else:
            raise AssertionError("QA did not stop after its first committed epoch")
        b = fitting.fit_run(resumed, resume=True, **arguments)
        def no_inference(model, partitions, target_state, *, device, generator):
            return {name: np.zeros((len(part.ids), 2), dtype=np.float32) for name, part in partitions.items()}
        with mock.patch.object(fitting, "monitored_predictions", no_inference):
            c = fitting.fit_run(unmonitored, **arguments)
        assert a["final_state_sha256"] == b["final_state_sha256"] == c["final_state_sha256"]
        assert a["best_state_sha256"] == b["best_state_sha256"]
        assert a["best_epoch"] == b["best_epoch"]
        histories = [read_json(path / "history.json") for path in (baseline, resumed, unmonitored)]
        reference = [{k: step[k] for k in scientific_step_keys} for step in histories[0]["steps"]]
        assert all([{k: step[k] for k in scientific_step_keys} for step in history["steps"]] == reference for history in histories[1:])
        with np.load(baseline / "predictions.npz") as saved, np.load(resumed / "predictions.npz") as replay:
            assert all(np.array_equal(saved[name], replay[name]) for name in ("train", "validation"))
            predictions = {name: saved[name].copy() for name in ("train", "validation")}
        for selection, epoch in (("final", 2), ("best", a["best_epoch"])):
            model = fitting.load_checkpoint(baseline / f"{selection}.pt", device=device)
            for name, partition in (("train", train), ("validation", monitor)):
                actual = engine.predict(model, partition, context["preprocessing"], device=device)
                assert np.array_equal(actual, predictions[name][epoch - 1])
        for path in (baseline, resumed, unmonitored):
            assert sorted(p.name for p in path.glob("*.pt")) == ["best.pt", "final.pt", "latest.pt"]
            fitting.verify_run(path, identity=arguments["identity"])
        old_history = context["controls"][f"{variant}/seed0"]["history"]
        assert a["initialization"]["fresh_control_state_sha256"] == old_history["initial_state_sha256"]
        assert a["initialization"]["shared_initialization_matches_fresh_control"] is True
        assert a["parameter_count"] == 361794
        checks[variant] = {"exact_epoch_boundary_resume": True,
            "monitoring_on_off_identical_training": True, "final_and_best_saved_predictions_exact": True,
            "checkpoint_file_count_each": 3, "shared_initialization_matches_M4": True, "parameter_count": 361794,
            "completed_training_only_fits": 3, "optimizer_updates": 12,
            "intentional_interruption_after_epoch": 1}
    assert exploration.sources() == source
    result = {"schema_version": 1, "status": "passed", "scope": "training_only_cuda_prerequisite",
        "backend": context["backend"], "sources": source,
        "control_manifest_sha256": exploration.CONTROL_SHA256,
        "prepared_manifest_sha256": hash_file(Path(prepared) / "manifest.json"),
        "preprocessing_state_sha256": context["preprocessing"]["state_sha256"],
        "validation_subjects_used_for_fitting_or_monitoring": False,
        "qa_final_scores_not_development_results": True,
        "total_training_only_fits": 6, "total_optimizer_updates": 24,
        "checks": checks, "script_sha256": hash_file(Path(__file__)),
        "files": exploration.study._files(output)}
    atomic_json(output / "verification.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, default=exploration.DEFAULT_PREPARED)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    result = verify(args.output, args.prepared, args.device)
    print(json.dumps({"status": result["status"], "output": str(args.output)}, indent=2))
