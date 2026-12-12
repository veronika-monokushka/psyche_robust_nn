"""Unweighted assessment metrics, with author trapezoidal AUPRC."""
import warnings

import numpy as np
from sklearn.metrics import (
    accuracy_score, auc, cohen_kappa_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score,
)


def calculate(y, probabilities, phase):
    y = np.asarray(y, dtype=int)
    probabilities = np.asarray(probabilities)
    pred = probabilities.argmax(axis=1) if phase == 1 else (probabilities >= .5).astype(int)
    labels = list(range(5)) if phase == 1 else [0, 1]
    cm = confusion_matrix(y, pred, labels=labels)
    support = cm.sum(axis=1)
    recalls = np.divide(cm.diagonal(), support, out=np.zeros(len(labels), dtype=float), where=support != 0)
    result = {"accuracy": float(accuracy_score(y, pred)),
              "balanced_accuracy": float(recalls[support > 0].mean()),
              "confusion_matrix": cm.tolist(), "support_per_class": support.tolist()}
    if phase == 1:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            kappa = cohen_kappa_score(y, pred, labels=labels, weights="quadratic")
        result.update(kappa=float(kappa) if np.isfinite(kappa) else None,
                      macro_f1=float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
                      weighted_f1=float(f1_score(y, pred, labels=labels, average="weighted", zero_division=0)),
                      adjacent_accuracy=float((np.abs(y-pred) <= 1).mean()),
                      recall_per_class=recalls.tolist())
    else:
        precision, recall, thresholds = precision_recall_curve(y, probabilities)
        tn, fp, fn, tp = cm.ravel()
        result.update(auprc=float(auc(recall, precision)),
                      roc_auc=float(roc_auc_score(y, probabilities)) if len(np.unique(y)) == 2 else None,
                      precision=float(precision_score(y, pred, zero_division=0)),
                      sensitivity=float(recall_score(y, pred, zero_division=0)),
                      specificity=float(tn/(tn+fp)) if tn+fp else None,
                      binary_f1=float(f1_score(y, pred, zero_division=0)), threshold=.5)
    return result
