"""Persist and replay BS2 input preparation without fitting any BP model."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path

import numpy as np
import torch

from .data import fit_preprocessing, transform_partition
from .beat_cache import _context, load_beat_cache
from .beat_data import (epoch_beat_batches, make_beat_generator, prepare_beat_partition,
                        sample_beat_batch)
from .sampling import make_data_generator
from .beat_runtime import (DEFAULT_CONFIG, atomic_json, hash_file, hash_json, identity_base,
                           installed_packages, output_lock, read_json, seal_manifest,
                           separate_output, verified_manifest)

KIND = "att_fusion_bs2_prepared_inputs"


def array_hash(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    value = np.asarray(value)
    return hash_json({"shape":list(value.shape),"dtype":value.dtype.str,
                      "bytes":hashlib.sha256(value.tobytes(order="C")).hexdigest()})


def _batch_hash(batch):
    return hash_json({key:array_hash(value) if isinstance(value,torch.Tensor) else value
                      for key,value in batch.items()})


def _partition_record(partition):
    return {"ids_sha256":hash_json(list(partition.ids)),"rows":len(partition.ids),
            "subjects":len(set(partition.subjects)),
            "context":{key:array_hash(value) for key,value in partition.context.arrays.items()},
            "pools":hash_json([{key:array_hash(getattr(partition,key)[i])
                                for key in ("waveforms","centers","timestamps","cache_indices")}
                               for i in range(len(partition.ids))]),
            "normalization_sha256":hash_json(partition.normalization),
            "availability_sha256":array_hash(partition.availability),
            "metadata_sha256":hash_json(partition.metadata),
            "coverage":{"unavailable":sum(len(w)==0 for w in partition.waveforms),
                        "partial":sum(0<len(w)<32 for w in partition.waveforms),
                        "full":sum(len(w)>=32 for w in partition.waveforms)}}


def _sampling_record(partition, seed):
    context_generator = make_data_generator(seed)
    beat_generator = make_beat_generator(seed)
    digest = hashlib.sha256()
    ids, batches, last = [],0,0
    for batch in epoch_beat_batches(partition,context_generator=context_generator,beat_generator=beat_generator):
        digest.update(_batch_hash(batch).encode())
        ids.extend(batch["ids"])
        batches += 1
        last = len(batch["ids"])
    if len(ids) != len(partition.ids) or set(ids) != set(partition.ids):
        raise ValueError("Beat epoch omitted or duplicated records")
    return {"seed":seed,"rows":len(ids),"batches":batches,"last_batch":last,
            "batch_sha256":digest.hexdigest(),"context_rng":array_hash(context_generator.get_state()),
            "beat_rng":array_hash(beat_generator.get_state())}


def _verification(partitions):
    record = {"status":"passed","training_performed":False,"test_prepared":False,
              "partitions":{name:_partition_record(part) for name,part in partitions.items()}}
    inference = {}
    for name,part in partitions.items():
        hashes = []
        for view in range(5):
            digest = hashlib.sha256()
            for start in range(0,len(part.ids),128):
                batch = sample_beat_batch(part,range(start,min(start+128,len(part.ids))),training=False,view=view)
                digest.update(_batch_hash(batch).encode())
            hashes.append(digest.hexdigest())
        inference[name] = hashes
    record["five_view_inference_batch_hashes"] = inference
    first = [_sampling_record(partitions["train"],seed) for seed in (0,1,2)]
    replay = [_sampling_record(partitions["train"],seed) for seed in (0,1,2)]
    if first != replay:
        raise ValueError("Input-only epoch replay differs")
    record["sampling"] = first
    record["exact_sampling_replay"] = True
    return record


def _load_inputs(beat_cache, config_path, data_root, parent_cache, split_path, diagnostic_only=False):
    checked = _context(config_path,data_root=data_root,parent_cache=parent_cache,split_path=split_path)
    config,paths,inputs,_ = checked
    cache_manifest,records = load_beat_cache(beat_cache,config_path=config_path,data_root=data_root,
                            parent_cache=parent_cache,split_path=split_path,_checked_context=checked,diagnostic_only=diagnostic_only)
    if cache_manifest["pilot_subjects"]:
        raise ValueError("Pilot inventory cannot prepare the full development cohort")
    expected = set(inputs._frame.iloc[inputs._indices["train"]]["ID"]) | set(inputs._frame.iloc[inputs._indices["validation"]]["ID"])
    if set(records) != expected:
        raise ValueError("Full beat cache does not match the frozen development IDs")
    identity = {**identity_base(),"kind":KIND,"inputs":inputs.identity,"diagnostic_only":diagnostic_only,
                "beat_cache_fingerprint":cache_manifest["fingerprint"],
                "beat_cache_manifest_sha256":hash_file(Path(beat_cache)/"manifest.json")}
    return config,paths,inputs,records,identity


def _partitions(inputs, records, state):
    return {name:prepare_beat_partition(transform_partition(inputs,name,state),records)
            for name in ("train","validation")}


def _normalization_record(partitions):
    return {name:{rid:part.normalization[i] for i,rid in enumerate(part.ids)}
            for name,part in partitions.items()}


def prepare(output, *, beat_cache, config_path=DEFAULT_CONFIG, data_root=None,
            parent_cache=None, split_path=None, resume=False, diagnostic_only=False):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        if not resume:
            raise ValueError("Preparation output exists; choose a fresh directory")
        return load_prepared(output,beat_cache=beat_cache,config_path=config_path,data_root=data_root,
                             parent_cache=parent_cache,split_path=split_path,diagnostic_only=diagnostic_only)[0]
    config,paths,inputs,records,identity = _load_inputs(beat_cache,config_path,data_root,parent_cache,split_path,diagnostic_only)
    separate_output(output,[*paths.values(),beat_cache])
    with output_lock(output):
        if output.exists() and any(output.iterdir()):
            raise ValueError("Preparation output exists")
        output.mkdir(parents=True,exist_ok=True)
        state = fit_preprocessing(inputs)
        atomic_json(output/"preprocessing.json",state)
        state = read_json(output/"preprocessing.json")
        partitions = _partitions(inputs,records,state)
        verification = _verification(partitions)
        atomic_json(output/"verification.json",verification)
        atomic_json(output/"normalization.json",_normalization_record(partitions))
        frozen = read_json(paths["split_manifest"])
        atomic_json(output/"split.json",{key:frozen[key] for key in
                     ("train_ids","train_subjects","validation_ids","validation_subjects")})
        atomic_json(output/"locations.json",{**{k:str(v) for k,v in paths.items()},"beat_cache":str(Path(beat_cache).resolve())})
        atomic_json(output/"config.json",config)
        atomic_json(output/"environment.json",installed_packages())
        files = [p.name for p in output.iterdir() if p.is_file()]
        return seal_manifest(output,{"schema_version":1,"kind":KIND,"status":"complete",
                 "created_utc":datetime.now(timezone.utc).isoformat(),"identity":identity,
                 "training_performed":False,"diagnostic_only":diagnostic_only,
                 "production_accepted":not diagnostic_only},files)


def load_prepared(bundle, *, beat_cache=None, config_path=DEFAULT_CONFIG, data_root=None,
                  parent_cache=None, split_path=None, diagnostic_only=False):
    """Apply saved training statistics; replay all inputs without fitting."""
    bundle = Path(bundle).resolve()
    manifest = verified_manifest(bundle,kind=KIND)
    if manifest.get("diagnostic_only") != diagnostic_only or manifest.get("production_accepted") != (not diagnostic_only):
        raise ValueError("Diagnostic prepared inputs cannot enter the production input path")
    locations = read_json(bundle/"locations.json")
    beat_cache = beat_cache or locations["beat_cache"]
    data_root = data_root or locations["data_root"]
    parent_cache = parent_cache or locations["parent_cache"]
    split_path = split_path or locations["split_manifest"]
    _,_,inputs,records,identity = _load_inputs(beat_cache,config_path,data_root,parent_cache,split_path,diagnostic_only)
    if identity != manifest["identity"]:
        raise ValueError("Prepared beat bundle provenance differs")
    state = read_json(bundle/"preprocessing.json")
    partitions = _partitions(inputs,records,state)
    verification = _verification(partitions)
    if verification != read_json(bundle/"verification.json"):
        raise ValueError("Saved beat input replay differs")
    if _normalization_record(partitions) != read_json(bundle/"normalization.json"):
        raise ValueError("Per-record full-pool normalization replay differs")
    frozen = read_json(split_path)
    if read_json(bundle/"split.json") != {key:frozen[key] for key in
                   ("train_ids","train_subjects","validation_ids","validation_subjects")}:
        raise ValueError("Prepared frozen assignments differ")
    return manifest,state,partitions,verification


def verify(bundle,output,**options):
    output,bundle = Path(output).resolve(),Path(bundle).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Verification output exists")
    locations = read_json(bundle/"locations.json")
    separate_output(output,[bundle,*locations.values(),*[value for key,value in options.items()
                             if key in ("data_root","parent_cache","split_path","beat_cache") and value is not None]])
    manifest,state,_,verification = load_prepared(bundle,**options)
    with output_lock(output):
        if output.exists() and any(output.iterdir()):
            raise ValueError("Verification output exists")
        output.mkdir(parents=True,exist_ok=True)
        receipt = {"status":"input_checks_passed_acceptance_open" if options.get("diagnostic_only") else "passed",
                   "diagnostic_only":manifest["diagnostic_only"],"production_accepted":manifest["production_accepted"],
                   "bundle_manifest_sha256":hash_file(bundle/"manifest.json"),
                   "identity":manifest["identity"],"preprocessing_state_sha256":state["state_sha256"],
                   "replay_exact":True,"training_performed":False,"verification":verification}
        atomic_json(output/"verification.json",receipt)
        return receipt
