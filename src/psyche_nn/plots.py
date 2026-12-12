"""Export learning curves and validation-only parameter curves; no test-based tuning."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .artifacts import atomic_write, read_json


def learning_curves(stage):
    stage = Path(stage)
    result = read_json(stage/"result.json")
    history = read_json(stage/"history.json")
    primary = result["primary_metric"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = [r["epoch"] for r in history]
    axes[0].plot(x, [r["train_loss"] for r in history], label="train")
    axes[0].plot(x, [r["validation_loss"] for r in history], label="validation")
    axes[0].set_ylabel("loss")
    axes[0].legend()
    axes[1].plot(x, [r["validation"][primary] for r in history], label=f"validation {primary}")
    axes[1].axvline(result["best_epoch"], linestyle="--", color="gray", label="selected epoch")
    axes[1].legend()
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=.3)
    fig.suptitle(f"{result['loss']}, beta={result['beta']}, phase={result['phase']}")
    fig.tight_layout()
    atomic_write(stage/"learning_curves.png", lambda p: fig.savefig(p, format="png", dpi=140))
    plt.close(fig)


def parameter_curves(root, name, candidates, phase=1, layers=1):
    root = Path(root)
    rows = [{"beta": beta, **{k: v for k, v in result["metrics"]["validation"].items() if not isinstance(v, list)}}
            for beta, result in candidates]
    atomic_write(root/f"{name}_parameters.csv", lambda p: pd.DataFrame(rows).to_csv(p, index=False))
    if len(candidates) < 2:
        return  # A constant has no parameter-dependence curve.
    rows.sort(key=lambda r: r["beta"])
    keys = (["kappa", "balanced_accuracy", "macro_f1", "weighted_f1", "adjacent_accuracy"] if phase == 1
            else ["auprc", "roc_auc", "sensitivity", "specificity", "binary_f1"])
    fig, ax = plt.subplots(figsize=(8, 5))
    for key in keys:
        ax.plot([r["beta"] for r in rows], [r[key] for r in rows], marker="o", label=key)
    ax.set(xlabel="loss parameter beta", ylabel="validation metric", title=f"{layers} hidden layer(s), phase {phase}: {name}")
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    atomic_write(root/f"{name}_parameters.png", lambda p: fig.savefig(p, format="png", dpi=140))
    plt.close(fig)
