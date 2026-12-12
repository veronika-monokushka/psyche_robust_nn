"""One-layer phase-1 selection -> other three stages, with shared immutable splits."""
from contextlib import contextmanager
import fcntl
import importlib.metadata
import logging
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import torch

from .artifacts import atomic_write, digest, read_json, sha256, write_frame, write_json
from .config import HIDDEN
from .data import feature_columns, get_splits, load_data, phase2_frame, split_frames
from .plots import learning_curves, parameter_curves
from .training import fit_stage
from .reporting import write_test_ranking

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


def run(config):
    root = Path(config["output_dir"])
    with output_lock(root):
        handler = logging.FileHandler(root/"run.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        root_logger = logging.getLogger()
        root_logger.addHandler(handler)
        context = {"started": False}
        try:
            return _run(config, root, context)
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


def _run(config, root, context):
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
    for phase, settings in config["training"].items():
        if settings["device"] == "cuda" and not torch.cuda.is_available():
            raise ValueError(f"CUDA requested for {phase} but unavailable")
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
    selections = {}
    results = []
    # Test metrics are never an input to parameter selection or epoch selection.
    for loss_name, betas in config["grid"].items():
        candidates = []
        for beta in betas:
            path = stage_path(root, 1, loss_name, beta, 1)
            r = fit_stage(path, frames1, p1cols, 1, HIDDEN[config["n_features"]][1][1], loss_name, beta, config, intermediate_rows)
            learning_curves(path)
            candidates.append((beta, r))
        # Stable tie: first value in configured grid wins.
        chosen_beta, chosen_result = max(candidates, key=lambda x: x[1]["best_validation_metric"])
        selections[loss_name] = {"beta": chosen_beta, "selected_by": "layers_1.phase_1.validation.kappa",
                                 "validation_kappa": chosen_result["best_validation_metric"],
                                 "source_stage": str(stage_path(root, 1, loss_name, chosen_beta, 1).relative_to(root))}
        write_json(root/"selected_parameters.json", selections)
        parameter_curves(root, loss_name, candidates)
        for layers in [1, 2]:
            path1 = stage_path(root, layers, loss_name, chosen_beta, 1)
            r1 = fit_stage(path1, frames1, p1cols, 1, HIDDEN[config["n_features"]][layers][1], loss_name, chosen_beta, config, intermediate_rows)
            if layers == 2:
                learning_curves(path1)
            # Use this architecture's own saved predictions, never the other network's.
            predicted = pd.read_parquet(path1/"intermediate_predictions.parquet")
            # In unusual data with a reference at an intermediate month, author code
            # keeps its observed category and has no generated probabilities there.
            observed = data.loc[data.ref_label, ["user_id", "user_mth", "phq9_cat_end"]].rename(columns={"phq9_cat_end": "predicted_class"})
            for k in range(5):
                observed[f"probability_{k}"] = np.nan
            donor = pd.concat([predicted.drop(columns=["y_true"], errors="ignore"), observed])
            f2 = phase2_frame(data, donor)
            input_path = path1.parent/"phase_2_inputs.parquet"
            write_frame(input_path, f2[["user_id", "user_mth", "target", *p2cols]])
            path2 = stage_path(root, layers, loss_name, chosen_beta, 2)
            r2 = fit_stage(path2, split_frames(f2, splits), p2cols, 2, HIDDEN[config["n_features"]][layers][2], loss_name, chosen_beta, config)
            learning_curves(path2)
            provenance = {"source_phase1_stage": str(path1.relative_to(root)), "source_checkpoint_sha256": sha256(path1/"best.pt"),
                          "source_intermediate_predictions_sha256": sha256(path1/"intermediate_predictions.parquet"),
                          "selected_beta_source": selections[loss_name]["source_stage"],
                          "parameter_researched_again": False,
                          "phase1_training_prediction_policy": "author-style in-sample participants; not out-of-fold",
                          "phase2_inputs_sha256": sha256(input_path)}
            write_json(path2/"input_provenance.json", provenance)
            for phase, r in [(1, r1), (2, r2)]:
                results.append({"layers": layers, "phase": phase, "loss": loss_name, "beta": chosen_beta,
                                "stage": str(stage_path(root, layers, loss_name, chosen_beta, phase).relative_to(root)), **r})
            write_json(root/"results.json", results)
    flat = []
    for result in results:
        for split, metrics in result["metrics"].items():
            flat.append({"layers": result["layers"], "phase": result["phase"], "loss": result["loss"], "beta": result["beta"],
                         "split": split, "best_epoch": result["best_epoch"],
                         **{k: v for k, v in metrics.items() if not isinstance(v, list)}})
    atomic_write(root/"metrics.csv", lambda p: pd.DataFrame(flat).to_csv(p, index=False))
    write_test_ranking(root, results)
    write_json(root/"run_status.json", {"status": "complete", "stages_in_summary": len(results), "time": time.time()})
    LOG.info("RUN COMPLETE output=%s", root)
    return results
