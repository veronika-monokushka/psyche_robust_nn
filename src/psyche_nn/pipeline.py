"""Full phase-1 grid, test-top-k sources, then independent full phase-2 grids."""
from contextlib import contextmanager
import fcntl
import importlib.metadata
import logging
import math
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import torch

from .artifacts import completed, digest, read_json, sha256, write_frame, write_json
from .config import HIDDEN
from .data import feature_columns, get_splits, load_data, phase2_frame, split_frames
from .plots import parameter_curves
from .training import fit_stage
from .reporting import write_test_ranking, write_metrics
from .retention import retain_phase1, retain_phase2_group, write_retention_summary

LOG = logging.getLogger("psyche_nn")


def beta_name(beta):
    return "none" if beta is None else format(beta, ".12g").replace(".", "p").replace("-", "m").replace("+", "")


@contextmanager
def output_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root/".lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError(f"Another process is using {root}") from e
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def stage_path(root, layers, loss, beta, phase):
    return root/f"layers_{layers}"/loss/f"beta_{beta_name(beta)}"/f"phase_{phase}"


def _signature(config):
    source_files = sorted(Path(__file__).parent.glob("*.py"))+[Path(__file__).with_name("features.json")]
    versions = {k: importlib.metadata.version(k) for k in ["torch", "numpy", "pandas", "pyarrow", "scikit-learn"]}
    return {"config": config, "dataset_sha256": sha256(config["data_path"]),
            "source_sha256": {p.name: sha256(p) for p in source_files},
            "python": platform.python_version(), "versions": versions,
            "mode": "smoke_test" if config.get("smoke_test") else "full_data"}


def run(config, phase="1"):
    if phase not in {"1", "2", "all"}:
        raise ValueError("phase must be 1, 2, or all")
    root = Path(config["output_dir"])
    with output_lock(root):
        handler = logging.FileHandler(root/"run.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        root_logger = logging.getLogger()
        root_logger.addHandler(handler)
        context = {"started": False}
        try:
            return _run(config, root, context, phase)
        except BaseException as e:
            if context["started"]:
                write_json(root/"run_status.json", {"status": "interrupted" if isinstance(e, KeyboardInterrupt) else "failed", "error": str(e), "time": time.time()})
            if isinstance(e, KeyboardInterrupt):
                LOG.warning("Interrupted: completed stages preserved; unfinished stage restarts from epoch 1")
            else:
                LOG.exception("Run failed; completed stages preserved")
            raise
        finally:
            handler.flush()
            handler.close()
            root_logger.removeHandler(handler)


def _run(config, root, context, phase):
    signature = _signature(config)
    signature["fingerprint"] = digest(signature)
    manifest_path = root/"manifest.json"
    if manifest_path.exists():
        if read_json(manifest_path) != signature:
            raise ValueError("Config, data, source code, or library versions changed. Use a new output_dir to avoid mixing experiments.")
    else:
        write_json(manifest_path, signature)
    context["started"] = True
    write_json(root/"config.resolved.json", config)
    write_json(root/"run_status.json", {"status": "running", "time": time.time()})
    LOG.info("RUN mode=%s n_features=%s seed=%s", signature["mode"], config["n_features"], config["seed"])
    requested = (1, 2) if phase == "all" else (int(phase),)
    for number in requested:
        if config["training"][f"phase_{number}"]["device"] == "cuda" and not torch.cuda.is_available():
            raise ValueError(f"CUDA requested for phase_{number} but unavailable")
    data = load_data(config["data_path"], config.get("smoke_test"), config["seed"])
    splits = get_splits(data, root, config["seed"], config.get("smoke_test"))
    reference = data.loc[data.ref_label].copy()
    frames1 = split_frames(reference, splits)
    intermediate_rows = data.loc[~data.ref_label].copy()
    summary = {"feature_counts": {"phase_1": len(feature_columns(config["n_features"], 1)),
                                   "phase_2": len(feature_columns(config["n_features"], 2))},
               "feature_selection_policy": "union of all five author seeds" if config["n_features"] == 35 else "all candidate columns",
               "mode": signature["mode"], "monthly_rows": len(data), "reference_rows": len(reference),
               "participants": int(data.user_id.nunique()),
               "splits": {k: {"participants": len(splits[k]), "reference_rows": len(f),
                               "phase1_class_counts": f.phq9_cat_end.value_counts().sort_index().to_dict(),
                               "phase2_positive_count": int((f.phq9_cat_end > f.phq9_cat_start).sum())} for k, f in frames1.items()}}
    write_json(root/"data_summary.json", summary)
    LOG.info("DATA %s", summary)
    p1cols, p2cols = feature_columns(config["n_features"], 1), feature_columns(config["n_features"], 2)
    if phase in {"1", "all"}:
        phase1 = _run_phase1(config, root, frames1, intermediate_rows, p1cols)
    else:
        phase1 = _collect_phase1(config, root)
    retain_phase1(root, phase1, select_top_phase1(phase1, config.get("top_k", 3)), frames1, intermediate_rows)
    sources = _select_sources(root, phase1, config.get("top_k", 3))
    existing_phase2 = read_json(root/"phase_2_results.json") if (root/"phase_2_results.json").exists() else []
    if phase in {"2", "all"}:
        phase2 = _run_phase2(config, root, data, splits, p2cols, sources, phase1)
        status = "complete"
    else:
        phase2 = existing_phase2
        status = "phase_1_complete"
    results = phase1+phase2
    _export(root, results)
    write_json(root/"run_status.json", {"status": status, "requested_phase": phase,
               "phase_1_models": len(phase1), "phase_2_models": len(phase2),
               "sources": len(sources), "stages_in_summary": len(results), "time": time.time()})
    LOG.info("RUN COMPLETE requested_phase=%s phase_1_models=%d phase_2_models=%d output=%s",
             phase, len(phase1), len(phase2), root)
    return results


def _record(root, path, layers, result, **extra):
    return {**result, "layers": layers, "stage": str(path.relative_to(root)), **extra}


def _export(root, results):
    write_json(root/"results.json", results)
    write_metrics(root, results)
    write_test_ranking(root, results)
    write_retention_summary(root, results)
    from .comparison import write_comparison
    write_comparison(root, results)


def _run_phase1(config, root, frames, intermediate, columns):
    results = []
    for layers in config["architectures"]["phase_1"]:
        for loss, betas in config["grid"].items():
            candidates = []
            for beta in betas:
                path = stage_path(root, layers, loss, beta, 1)
                result = fit_stage(path, frames, columns, 1, HIDDEN[config["n_features"]][layers][1],
                                   loss, beta, config, intermediate)
                results.append(_record(root, path, layers, result))
                candidates.append((beta, result))
                write_json(root/"phase_1_results.json", results)
            parameter_curves(root/"phase_1_parameters"/f"layers_{layers}", loss, candidates, phase=1, layers=layers)
    # Phase 2 never starts before this full product is complete.
    write_json(root/"phase_1_status.json", {"status": "complete", "models": len(results)})
    return results


def _collect_phase1(config, root):
    results = []
    for layers in config["architectures"]["phase_1"]:
        for loss, betas in config["grid"].items():
            for beta in betas:
                path = stage_path(root, layers, loss, beta, 1)
                if not completed(path):
                    raise ValueError("Phase 1 is incomplete or damaged. Run with --phase 1 before --phase 2")
                results.append(_record(root, path, layers, read_json(path/"result.json")))
    return results


def select_top_phase1(results, count=3):
    if type(count) is not int or count < 1:
        raise ValueError("top_k must be a positive integer")
    valid = [r for r in results if r["metrics"]["test"].get("kappa") is not None
             and math.isfinite(r["metrics"]["test"]["kappa"])]
    if not valid:
        raise ValueError("No finite phase-1 test kappa available for top-k selection")
    # Ties retain configured order: layers, losses, then beta grid order.
    return sorted(valid, key=lambda r: r["metrics"]["test"]["kappa"], reverse=True)[:count]


def _select_sources(root, results, count=3):
    sources = []
    for rank, result in enumerate(select_top_phase1(results, count), 1):
        path = root/result["stage"]
        sources.append({**result, "source_id": f"source_{rank:02d}", "source_rank": rank,
                        "selected_by": "phase_1.test.kappa", "selection_uses_test": True,
                        "checkpoint_sha256": sha256(path/"best.pt"),
                        "intermediate_predictions_sha256": sha256(path/"intermediate_predictions.parquet")})
    output = root/"top3_phase1.json"
    if output.exists() and (root/"phase_2_results.json").exists() and read_json(output) != sources:
        raise ValueError("Phase-1 sources changed after phase 2 began; use a new output_dir")
    write_json(output, sources)
    return sources


def _run_phase2(config, root, data, splits, columns, sources, phase1):
    results = []
    for source in sources:
        source_root = root/"phase_2"/source["source_id"]
        path1 = root/source["stage"]
        predicted = pd.read_parquet(path1/"intermediate_predictions.parquet")
        observed = data.loc[data.ref_label, ["user_id", "user_mth", "phq9_cat_end"]].rename(columns={"phq9_cat_end": "predicted_class"})
        for k in range(5):
            observed[f"probability_{k}"] = np.nan
        donor = pd.concat([predicted.drop(columns=["y_true"], errors="ignore"), observed])
        f2 = phase2_frame(data, donor)
        input_path = source_root/"phase_2_inputs.parquet"
        write_frame(input_path, f2[["user_id", "user_mth", "target", *columns]])
        frames = split_frames(f2, splits)
        provenance = {"source_id": source["source_id"], "source_rank": source["source_rank"],
                      "source_phase1_stage": source["stage"],
                      "source_checkpoint_sha256": source["checkpoint_sha256"],
                      "source_intermediate_predictions_sha256": source["intermediate_predictions_sha256"],
                      "source_selected_by": "phase_1.test.kappa", "selection_uses_test": True,
                      "parameter_researched_again": True,
                      "phase1_training_prediction_policy": "author-style in-sample participants; not out-of-fold",
                      "phase2_inputs_path": str(input_path.relative_to(root)),
                      "phase2_inputs_sha256": sha256(input_path)}
        for layers in config["architectures"]["phase_2"]:
            for loss, betas in config["grid"].items():
                candidates = []
                group_results = []
                for beta in betas:
                    path = stage_path(source_root, layers, loss, beta, 2)
                    metadata = path/"input_provenance.json"
                    if completed(path) and metadata.exists() and read_json(metadata) != provenance:
                        raise ValueError("Phase-2 input provenance changed; use a new output_dir")
                    result = fit_stage(path, frames, columns, 2, HIDDEN[config["n_features"]][layers][2], loss, beta, config)
                    write_json(metadata, provenance)
                    state = read_json(path/"status.json")
                    state["artifacts"]["input_provenance.json"] = sha256(metadata)
                    write_json(path/"status.json", state)
                    results.append(_record(root, path, layers, result,
                                          source_id=source["source_id"], source_rank=source["source_rank"],
                                          source_phase1_stage=source["stage"],
                                          source_phase1_layers=source["layers"], source_phase1_loss=source["loss"],
                                          source_phase1_beta=source["beta"],
                                          source_phase1_test_kappa=source["metrics"]["test"]["kappa"],
                                          selection_uses_test=True))
                    group_results.append(results[-1])
                    candidates.append((beta, result))
                    write_json(root/"phase_2_results.json", results)
                    write_json(root/"results.json", phase1+results)
                retain_phase2_group(root, group_results, frames)
                parameter_curves(source_root/"parameters"/f"layers_{layers}", loss, candidates, phase=2, layers=layers)
    return results
