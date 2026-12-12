"""Test-set ranking of the saved validation-selected models; no model fitting."""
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
        combination = (phase, result["layers"], result["loss"])
        if phase not in (1, 2) or combination in combinations:
            raise ValueError(f"Invalid or duplicate model combination: {combination}")
        combinations.add(combination)
        metrics = result["metrics"]["test"]
        primary = "kappa" if phase == 1 else "auprc"
        row = {"phase": phase, "layers": result["layers"], "loss": result["loss"],
               "beta": result["beta"], "best_epoch": result["best_epoch"],
               "epoch_selected_by": "validation", "primary_metric": primary,
               "test_score": metrics[primary], "model_path": str(Path(result["stage"])/"best.pt")}
        row.update({f"test_{k}": v for k, v in metrics.items() if not isinstance(v, list)})
        for k, value in enumerate(metrics.get("recall_per_class", [])):
            row[f"test_recall_class_{k}"] = value
        rows.append(row)
    table = pd.DataFrame(rows).sort_values(["phase", "test_score"], ascending=[True, False], kind="stable")
    table.insert(0, "rank_in_phase", table.groupby("phase").cumcount()+1)
    output = root/"best_models_test.csv"
    atomic_write(output, lambda p: table.to_csv(p, index=False))
    return output
