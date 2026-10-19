"""Fail-closed, two-load acceptance for individual-beat cache records.

The caller independently reloads official, checksum-verified source signals.
This guard verifies the data accepted by one cache build; it does not claim to
repair or identify the underlying intermittent corruption observed in BS1/BS2.
There is no retry, majority vote, averaging or selection between extractions.
"""
from __future__ import annotations

import copy

import numpy as np

from bp_monitor_hybrid.runtime import hash_json, plain
from .beat_extraction import array_digest, evidence_hashes, extract_recording, validate_parent

GUARD_POLICY = "two_independent_official_loads_exact_replay_v1"
_STORED = {"windows": "waveforms", "centers": "r_samples", "source_order": "source_order",
           "candidate_centers": "candidate_r_samples", "quality_scores": "quality_scores",
           "quality_pass": "quality_mask", "effective_mask": "effective_mask", "timestamps": "timestamps"}


def validate_guard_proof(proof, stored_arrays, evidence=None):
    """Validate a saved record's dual-replay proof against its serialized arrays.

    ``evidence`` optionally supplies the record's separately saved unquantized
    evidence digest map (or actual evidence arrays). This validates a completed
    record; it never converts a quarantined cache into an accepted cache.
    """
    required = {"status", "policy", "pass_count", "call_count", "raw_arrays_exact_before",
                "raw_arrays_unchanged", "raw_digests", "raw_before_hashes", "raw_after_hashes",
                "raw_after_each_call_hashes", "evidence_hashes", "output_hashes", "stored_array_hashes",
                "parent_scalar_differences", "missing_reason", "underlying_runtime_cause_resolved"}
    def require(condition, message):
        if not condition:
            raise ValueError(f"Invalid guarded extraction proof: {message}")
    require(isinstance(proof, dict) and set(proof) == required, "fields")
    require(proof["status"] == "passed" and proof["policy"] == GUARD_POLICY, "status/policy")
    require(type(proof["pass_count"]) is int and proof["pass_count"] == 2
            and type(proof["call_count"]) is int and proof["call_count"] == 2, "two exact passes")
    require(proof["raw_arrays_exact_before"] is True and proof["raw_arrays_unchanged"] is True, "raw invariants")
    require(proof["underlying_runtime_cause_resolved"] is False, "unresolved runtime limitation")
    for field in ("raw_before_hashes", "raw_after_hashes", "raw_digests", "evidence_hashes", "output_hashes",
                  "raw_after_each_call_hashes"):
        require(isinstance(proof[field], dict) and set(proof[field]) == {"a", "b"}, field)
    before = proof["raw_before_hashes"]
    require(bool(before["a"]) and before["a"] == before["b"], "independent raw agreement")
    for call in ("a", "b"):
        require(proof["raw_after_each_call_hashes"][call] == before, f"raw immutability after {call}")
    require(proof["raw_after_hashes"] == before, "final raw immutability")
    require(proof["raw_digests"] == {name: hash_json(value) for name, value in before.items()}, "raw digests")
    for field in ("evidence_hashes", "output_hashes"):
        require(proof[field]["a"] == proof[field]["b"], field + " agreement")
    for values in (before["a"], proof["evidence_hashes"]["a"], proof["output_hashes"]["a"], proof["stored_array_hashes"]):
        require(isinstance(values, dict), "hash map")
        require(all(isinstance(key, str) and isinstance(value, str) and len(value) == 64
                    and all(character in "0123456789abcdef" for character in value) for key, value in values.items()), "hash encoding")
    require(set(stored_arrays) == set(_STORED), "stored array inventory")
    require(proof["stored_array_hashes"] == _hashes(stored_arrays), "serialized array hashes")
    require(all(proof["output_hashes"]["a"].get(key) == value
                for key, value in proof["stored_array_hashes"].items()), "stored/output identity")
    require(all(proof["output_hashes"]["a"].get(f"evidence__{key}") == value
                for key, value in proof["evidence_hashes"]["a"].items()), "unquantized/output identity")
    if evidence is not None:
        hashes = evidence if all(isinstance(value, str) for value in evidence.values()) else _hashes(evidence)
        require(hashes == proof["evidence_hashes"]["a"], "external evidence identity")
    require(isinstance(proof["parent_scalar_differences"], list), "parent scalar evidence")
    for difference in proof["parent_scalar_differences"]:
        require(difference["finite_pair"] is True
                and np.isfinite([difference["actual"], difference["expected"], difference["absolute_difference"]]).all()
                and difference["absolute_difference"] == abs(difference["actual"] - difference["expected"])
                and difference["absolute_difference"] <= 1e-12 + 1e-10 * abs(difference["expected"]), "parent scalar bounds")
    require(proof["missing_reason"] is None or isinstance(proof["missing_reason"], str), "missing reason")
    return True


class GuardedExtractionError(ValueError):
    """Both available original traces, suitable for checksum-sealed incident files."""

    def __init__(self, message, evidence, details):
        super().__init__(message)
        self.evidence = evidence
        self.details = details

    def __reduce__(self):
        return type(self), (str(self), self.evidence, self.details)


def _raw_snapshot(signal_map):
    return {key: np.asarray(value).copy() for key, value in sorted(signal_map.items())}


def _hashes(arrays):
    return {key: array_digest(value) for key, value in sorted(arrays.items())}


def _stored_arrays(result):
    return {key: np.asarray(getattr(result, name)).copy() for key, name in _STORED.items()}


def _output_arrays(result):
    arrays = _stored_arrays(result)
    arrays.update({f"template__{key}": value.copy() for key, value in result.templates.items()})
    arrays.update({f"evidence__{key}": value.copy() for key, value in result.evidence.items()})
    # Scalar feature NaNs are semantically missing; normalize their payload so
    # matching missingness also has a stable proof hash.
    arrays.update({f"feature__{key}": np.asarray(np.nan if np.isnan(value) else value).copy()
                   for key, value in result.features.items()})
    arrays.update(reference=np.asarray(result.reference),
                  failure_reason=np.asarray(result.failure_reason or ""),
                  quality_fallback=np.asarray(result.quality_fallback))
    return arrays


def _equal_arrays(left, right):
    result = {}
    for key in sorted(set(left) | set(right)):
        if key not in left or key not in right:
            result[key] = False
            continue
        a, b = np.asarray(left[key]), np.asarray(right[key])
        same = a.dtype == b.dtype and a.shape == b.shape
        if same:
            same = array_digest(a) == array_digest(b)
        result[key] = bool(same)
    return result


def _parent_check(result, parent_row, parent_templates):
    if result.failure_reason and result.failure_reason.startswith("extraction_failure:"):
        if parent_row.get("failed") != 1:
            raise ValueError("New extraction failure differs from the historical parent")
        if result.features or result.templates or len(result.waveforms):
            raise ValueError("Failed extraction unexpectedly carries successful outputs")
        return []
    if parent_row.get("failed") == 1:
        raise ValueError("Extraction success differs from the historical parent failure")
    return validate_parent(result, parent_row, parent_templates)


def guarded_extract(extract, signal_map_a, signal_map_b, parent_row, parent_templates):
    """Accept only two independently loaded, exact, immutable extractions.

    A preflight raw mismatch stops before either extraction. Otherwise exactly
    two calls are made, retaining both successful results or exception details;
    no third attempt is permitted. On failure ``error.evidence`` is a flat
    NumPy dictionary and ``error.details`` is JSON-compatible. The caller must
    persist these before propagating the failure and must not auto-retry it.
    """
    before = {"a": _raw_snapshot(signal_map_a), "b": _raw_snapshot(signal_map_b)}
    before_hashes = {name: _hashes(value) for name, value in before.items()}
    evidence = {f"raw_{name}_before__{key}": value for name, values in before.items() for key, value in values.items()}
    details = {"policy": GUARD_POLICY, "accepted": False, "call_count": 0,
               "raw_before_hashes": before_hashes, "call_errors": {}, "parent_errors": {}}
    same_raw = before_hashes["a"] == before_hashes["b"]
    shared = [key for key in set(signal_map_a) & set(signal_map_b)
              if np.shares_memory(np.asarray(signal_map_a[key]), np.asarray(signal_map_b[key]))]
    details.update(raw_arrays_exact_before=same_raw, shared_raw_channels=sorted(shared))
    if not same_raw or shared:
        raise GuardedExtractionError("Independent raw-input preflight failed", evidence, details)

    outputs, all_output_arrays, parent_differences = {}, {}, {}
    for name, signal_map in (("a", signal_map_a), ("b", signal_map_b)):
        details["call_count"] += 1
        try:
            outputs[name] = copy.deepcopy(extract_recording(extract, signal_map))
            all_output_arrays[name] = _output_arrays(outputs[name])
            evidence.update({f"output_{name}__{key}": value for key, value in all_output_arrays[name].items()})
        except Exception as error:
            details["call_errors"][name] = {"type": type(error).__name__, "message": str(error)}
        # Capture both maps after each call, so cross-input mutations cannot be
        # hidden by the second execution restoring a value.
        after_call = {"a": _raw_snapshot(signal_map_a), "b": _raw_snapshot(signal_map_b)}
        details[f"raw_after_call_{name}_hashes"] = {key: _hashes(value) for key, value in after_call.items()}
        evidence.update({f"raw_{key}_after_call_{name}__{channel}": value
                         for key, values in after_call.items() for channel, value in values.items()})

    immutable = all(details[f"raw_after_call_{call}_hashes"][name] == before_hashes[name]
                    for call in ("a", "b") for name in ("a", "b"))
    details["raw_arrays_unchanged"] = immutable
    comparison = _equal_arrays(all_output_arrays.get("a", {}), all_output_arrays.get("b", {}))
    details["output_array_comparison"] = comparison
    for name, result in outputs.items():
        try:
            parent_differences[name] = _parent_check(result, parent_row, parent_templates)
        except Exception as error:
            details["parent_errors"][name] = {"type": type(error).__name__, "message": str(error),
                                               "differences": plain(getattr(error, "differences", []))}
    details["parent_scalar_differences"] = plain(parent_differences)
    if (not immutable or len(outputs) != 2 or details["call_errors"] or details["parent_errors"]
            or not comparison or not all(comparison.values())):
        raise GuardedExtractionError("Two-load guarded extraction failed; no output accepted", evidence, details)

    proof = {"status": "passed", "policy": GUARD_POLICY, "pass_count": 2, "call_count": 2,
             "raw_arrays_exact_before": True, "raw_arrays_unchanged": True,
             "raw_digests": {name: hash_json(values) for name, values in before_hashes.items()},
             "raw_before_hashes": before_hashes,
             "raw_after_hashes": details["raw_after_call_b_hashes"],
             "raw_after_each_call_hashes": {name: details[f"raw_after_call_{name}_hashes"] for name in ("a", "b")},
             "evidence_hashes": {name: evidence_hashes(result) for name, result in outputs.items()},
             "output_hashes": {name: _hashes(value) for name, value in all_output_arrays.items()},
             "stored_array_hashes": _hashes(_stored_arrays(outputs["a"])),
             "parent_scalar_differences": plain(parent_differences["a"]),
             "missing_reason": outputs["a"].failure_reason,
             "underlying_runtime_cause_resolved": False}
    return outputs["a"], proof
