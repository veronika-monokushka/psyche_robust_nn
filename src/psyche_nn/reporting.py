"""Test rankings of all configurations and their source models; no model fitting."""
from pathlib import Path

import pandas as pd

from .artifacts import atomic_write, read_json


def write_test_ranking(root, results=None):
    root = Path(root)
    if results is None:
        results = read_json(root/"results.json")
    if not results:
        raise ValueError("No model results available")
    rows = []
    combinations = set()
    for result in results:
        phase = result["phase"]
        combination = (phase, result.get("source_id"), result["layers"], result["loss"], result["beta"])
        if phase not in (1, 2) or combination in combinations:
            raise ValueError(f"Invalid or duplicate model combination: {combination}")
        combinations.add(combination)
        metrics = result["metrics"]["test"]
        primary = "kappa" if phase == 1 else "auprc"
        row = {"phase": phase, "layers": result["layers"], "loss": result["loss"],
               "beta": result["beta"], "best_epoch": result["best_epoch"],
               "epoch_selected_by": "validation", "primary_metric": primary,
               "test_score": metrics[primary], "stage": result["stage"],
               "model_path": str(Path(result["stage"])/"best.pt") if (root/result["stage"]/"best.pt").exists() else "",
               "details_retained": (root/result["stage"]/"best.pt").exists()}
        row.update({k: result[k] for k in result if k.startswith("source_") or k == "selection_uses_test"})
        row.update({f"test_{k}": v for k, v in metrics.items() if not isinstance(v, list)})
        for k, value in enumerate(metrics.get("recall_per_class", [])):
            row[f"test_recall_class_{k}"] = value
        rows.append(row)
    table = pd.DataFrame(rows).sort_values(["phase", "test_score"], ascending=[True, False], kind="stable")
    table.insert(0, "rank_in_phase", table.groupby("phase").cumcount()+1)
    if "source_id" in table.columns:
        table["rank_in_source"] = table.groupby(["phase", "source_id"]).cumcount()+1
    output = root/"best_models_test.csv"
    atomic_write(output, lambda p: table.to_csv(p, index=False))
    return output


def write_metrics(root, results):
    rows = []
    for result in results:
        for split, metrics in result["metrics"].items():
            row = {k: result[k] for k in ["phase", "layers", "loss", "beta", "best_epoch", "stage"]}
            row.update({k: result[k] for k in result if k.startswith("source_") or k == "selection_uses_test"})
            rows.append({**row, "split": split,
                         **{k: v for k, v in metrics.items() if not isinstance(v, list)}})
    atomic_write(Path(root)/"metrics.csv", lambda p: pd.DataFrame(rows).to_csv(p, index=False))
