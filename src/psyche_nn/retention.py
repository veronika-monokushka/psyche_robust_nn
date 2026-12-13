"""Keep full artifacts for validation winners and the three phase-1 source models."""
from pathlib import Path

from .artifacts import completed, complete_artifacts, read_json, sha256, write_json

DETAIL_FILES = ("best.pt", "history.json", "history.csv",
                "preprocessor.json", "class_weights.json", "predictions_train.parquet",
                "predictions_validation.parquet", "predictions_test.parquet",
                "intermediate_predictions.parquet")
FULL_FILES = ("result.json", "best.pt", "history.json", "learning_curves.png",
              "predictions_train.parquet", "predictions_validation.parquet", "predictions_test.parquet")
REDUNDANT_FILES = ("history.csv", "preprocessor.json", "class_weights.json")


def validation_winners(results):
    groups = {}
    for result in results:
        key = (result["phase"], result.get("source_id"), result["layers"], result["loss"])
        metric = "kappa" if result["phase"] == 1 else "auprc"
        current = groups.get(key)
        # Ties retain the first beta in configured order.
        if current is None or result["metrics"]["validation"][metric] > current["metrics"]["validation"][metric]:
            groups[key] = result
    return list(groups.values())


def _seal(path, names, retention, reasons):
    status = read_json(path/"status.json")
    names = list(names)
    if (path/"input_provenance.json").exists():
        names.append("input_provenance.json")
    status.update(retention=retention, retention_reasons=list(reasons),
                  artifacts=complete_artifacts(path, names))
    write_json(path/"status.json", status)


def compact_stage(path):
    path = Path(path)
    if not completed(path):
        raise ValueError(f"Cannot compact incomplete or damaged stage: {path}")
    # First commit the summary-only contract. An interruption during deletion
    # leaves extra files, never a false missing-checkpoint/retraining condition.
    # Render before discarding the history; keep the curve for every candidate.
    if not (path/"learning_curves.png").exists() and (path/"history.json").exists():
        from .plots import learning_curves
        learning_curves(path)
    names = ["result.json"]
    if (path/"learning_curves.png").exists():
        names.append("learning_curves.png")
    _seal(path, names, "summary_only", [])
    for name in DETAIL_FILES:
        (path/name).unlink(missing_ok=True)


def retain_stage(path, frames, reasons):
    from .plots import learning_curves
    from .training import load_predictor, predict_tensor, prediction_frame
    from .artifacts import write_frame

    path = Path(path)
    if not completed(path):
        raise ValueError(f"Cannot retain incomplete or damaged stage: {path}")
    if not (path/"best.pt").exists() or not (path/"history.json").exists():
        raise ValueError(f"Detailed artifacts were already discarded and cannot be restored without training: {path}")
    missing = [name for name in FULL_FILES if not (path/name).exists()]
    if any(name.startswith("predictions_") for name in missing):
        model, prep, metadata = load_predictor(path/"best.pt")
        phase = metadata["phase"]
        target = "phq9_cat_end" if phase == 1 else "target"
        batch = metadata["config"]["training"][f"phase_{phase}"]["batch_size"]
        for split, frame in frames.items():
            output = path/f"predictions_{split}.parquet"
            if not output.exists():
                probabilities = predict_tensor(model, prep.transform(frame), batch, "cpu")
                write_frame(output, prediction_frame(frame, probabilities, phase, target))
    if not (path/"learning_curves.png").exists():
        learning_curves(path)
    names = list(FULL_FILES)
    if "phase_1_source" in reasons and (path/"intermediate_predictions.parquet").exists():
        names.append("intermediate_predictions.parquet")
    _seal(path, names, "retained", reasons)
    for name in REDUNDANT_FILES:
        (path/name).unlink(missing_ok=True)
    if "phase_1_source" not in reasons:
        (path/"intermediate_predictions.parquet").unlink(missing_ok=True)


def ensure_intermediate_predictions(path, frame):
    from .training import load_predictor, predict_tensor, prediction_frame
    from .artifacts import write_frame

    path = Path(path)
    filename = "intermediate_predictions.parquet"
    status = read_json(path/"status.json")
    if not ((path/filename).exists() and status["artifacts"].get(filename) == sha256(path/filename)):
        model, prep, metadata = load_predictor(path/"best.pt")
        batch = metadata["config"]["training"]["phase_1"]["batch_size"]
        probabilities = predict_tensor(model, prep.transform(frame), batch, "cpu")
        write_frame(path/filename, prediction_frame(frame, probabilities, 1))
    status["artifacts"][filename] = sha256(path/filename)
    write_json(path/"status.json", status)


def retain_phase1(root, results, sources, frames, intermediate):
    root = Path(root)
    winners = {r["stage"] for r in validation_winners(results)}
    source_stages = {r["stage"] for r in sources}
    # Materialize all required keepers before deleting any candidate.
    for result in results:
        stage = result["stage"]
        reasons = (["validation_winner"] if stage in winners else []) + (["phase_1_source"] if stage in source_stages else [])
        if reasons:
            retain_stage(root/stage, frames, reasons)
            if stage in source_stages:
                ensure_intermediate_predictions(root/stage, intermediate)
    for result in results:
        if result["stage"] not in winners | source_stages:
            compact_stage(root/result["stage"])


def retain_phase2_group(root, results, frames):
    root = Path(root)
    winner = validation_winners(results)
    if len(winner) != 1:
        raise ValueError("Expected one phase-2 source/architecture/loss group")
    keep = winner[0]["stage"]
    retain_stage(root/keep, frames, ["validation_winner"])
    for result in results:
        if result["stage"] != keep:
            compact_stage(root/result["stage"])


def write_retention_summary(root, results):
    root = Path(root)
    retained, compact = [], []
    for result in results:
        state = read_json(root/result["stage"]/"status.json")
        item = {"stage": result["stage"], "phase": result["phase"], "layers": result["layers"],
                "loss": result["loss"], "beta": result["beta"], "source_id": result.get("source_id"),
                "retention": state.get("retention", "pending"),
                "reasons": state.get("retention_reasons", [])}
        (retained if item["retention"] == "retained" else compact).append(item)
    write_json(root/"retained_models.json", retained)
    write_json(root/"retention_summary.json", {
        "policy": "validation winner per phase/source/architecture/loss plus phase-1 test-top-k sources",
        "total_models": len(results), "retained_models": len(retained),
        "summary_only_models": sum(r["retention"] == "summary_only" for r in compact),
        "pending_models": sum(r["retention"] == "pending" for r in compact),
        "intermediate_prediction_models": sum("phase_1_source" in r["reasons"] for r in retained)})
