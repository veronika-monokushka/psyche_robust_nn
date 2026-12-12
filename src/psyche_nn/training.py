"""Training, best-epoch checkpoints, prediction cache, and stage-level restart."""
import json
import logging
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import torch

from .artifacts import atomic_write, completed, complete_artifacts, read_json, write_frame, write_json
from .data import Preprocessor
from .losses import class_weights, loss_value
from .metrics import calculate
from .model import MLP, seed_everything

LOG = logging.getLogger("psyche_nn")


def predict_tensor(model, array, batch_size, device):
    model.eval()
    chunks = []
    with torch.inference_mode():
        for i in range(0, len(array), batch_size):
            x = torch.from_numpy(array[i:i+batch_size]).to(device)
            chunks.append(model.probabilities(x).cpu().numpy())
    if not chunks:
        return np.empty((0, 5), dtype=np.float32) if model.phase == 1 else np.empty(0, dtype=np.float32)
    return np.concatenate(chunks)


def load_predictor(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = MLP(checkpoint["input_dim"], checkpoint["hidden"], checkpoint["phase"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, Preprocessor(checkpoint["preprocessor"]), checkpoint


def prediction_frame(frame, probabilities, phase, target=None):
    out = pd.DataFrame(index=frame.index)
    for c in ["user_id", "user_mth"]:
        if c in frame:
            out[c] = frame[c]
    if target is not None:
        out["y_true"] = frame[target].astype(int)
    if phase == 1:
        out["predicted_class"] = probabilities.argmax(axis=1)
        for k in range(5):
            out[f"probability_{k}"] = probabilities[:, k]
    else:
        out["predicted_class"] = (probabilities >= .5).astype(int)
        out["probability_0"] = 1-probabilities
        out["probability_1"] = probabilities
    return out


def _eval_loss(model, x, y, weights, phase, loss_name, beta, batch_size, device):
    model.eval()
    total = 0.
    with torch.inference_mode():
        for i in range(0, len(x), batch_size):
            bx = torch.from_numpy(x[i:i+batch_size]).to(device)
            by = torch.from_numpy(y[i:i+batch_size]).to(device)
            total += float(loss_value(model(bx), by, weights, phase, loss_name, beta).cpu())*len(bx)
    return total/len(x)


def fit_stage(path, frames, columns, phase, hidden, loss_name, beta, config, intermediate_frame=None):
    path = Path(path)
    if completed(path):
        LOG.info("SKIP completed %s", path)
        return read_json(path/"result.json")
    attempt = 1
    if path.exists():
        try:
            attempt = int(read_json(path/"status.json").get("attempt", 0))+1
        except (OSError, ValueError):
            pass
        # A partial model is never continued from its last epoch.
        LOG.info("RESTART from epoch 1: %s", path)
        shutil.rmtree(path)
    path.mkdir(parents=True)
    status = {"status": "running", "attempt": attempt, "phase": phase, "loss": loss_name,
              "beta": beta, "hidden": hidden, "epoch": 0, "started_at": time.time()}
    write_json(path/"status.json", status)
    LOG.info("START %s phase=%s loss=%s beta=%s hidden=%s attempt=%s", path, phase, loss_name, beta, hidden, attempt)
    try:
        result = _fit_stage(path, frames, columns, phase, hidden, loss_name, beta, config, intermediate_frame, status)
        return result
    except BaseException as e:
        status.update(status="interrupted" if isinstance(e, KeyboardInterrupt) else "failed", error=str(e))
        write_json(path/"status.json", status)
        raise


def _fit_stage(path, frames, columns, phase, hidden, loss_name, beta, config, intermediate_frame, status):
    seed = config["seed"]
    settings = config["training"][f"phase_{phase}"]
    torch.set_num_threads(settings["num_threads"])
    device = settings["device"]
    seed_everything(seed)
    target = "phq9_cat_end" if phase == 1 else "target"
    train, val = frames["train"], frames["validation"]
    if train.empty or val.empty or frames["test"].empty:
        raise ValueError("Train, validation and test must all contain reference rows")
    if phase == 2 and any(f[target].nunique() != 2 for f in frames.values()):
        raise ValueError("Each phase-2 split must have both labels; enlarge smoke_test if necessary")
    prep = Preprocessor.fit(train, columns)
    write_json(path/"preprocessor.json", prep.state)
    xtrain, xval = prep.transform(train), prep.transform(val)
    ytrain = train[target].to_numpy(dtype=np.int64, copy=True)
    yval = val[target].to_numpy(dtype=np.int64, copy=True)
    cw = class_weights(ytrain, phase)
    write_json(path/"class_weights.json", {"counts": np.bincount(ytrain, minlength=len(cw)).tolist(), "weights": cw.tolist(), "fit_split": "train"})
    weights = torch.tensor(cw, device=device)
    model = MLP(xtrain.shape[1], hidden, phase).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    primary = "kappa" if phase == 1 else "auprc"
    best, best_epoch, stale = -float("inf"), 0, 0
    history = []
    batch_size = settings["batch_size"]
    started = time.monotonic()
    for epoch in range(1, settings["max_epochs"]+1):
        model.train()
        order = np.random.permutation(len(xtrain))
        total_loss = 0.
        for i in range(0, len(order), batch_size):
            ids = order[i:i+batch_size]
            bx = torch.from_numpy(xtrain[ids]).to(device)
            by = torch.from_numpy(ytrain[ids]).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_value(model(bx), by, weights, phase, loss_name, beta)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError("Nonfinite gradient")
            optimizer.step()
            total_loss += float(loss.detach().cpu())*len(ids)
        probabilities = predict_tensor(model, xval, batch_size, device)
        metrics = calculate(yval, probabilities, phase)
        score = metrics[primary]
        if score is None or not np.isfinite(score):
            raise ValueError(f"Validation {primary} undefined; enlarge the validation sample")
        improved = score > best
        if improved:
            best, best_epoch, stale = score, epoch, 0
            checkpoint = {"state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                          "input_dim": xtrain.shape[1], "hidden": hidden, "phase": phase,
                          "loss": loss_name, "beta": beta, "best_epoch": epoch,
                          "primary_metric": primary, "best_validation_metric": score,
                          "seed": seed, "preprocessor": prep.state,
                          "class_labels": list(range(5)) if phase == 1 else [0, 1], "class_weights": cw.tolist(),
                          "config": config}
            atomic_write(path/"best.pt", lambda p: torch.save(checkpoint, p))
        else:
            stale += 1
        row = {"epoch": epoch, "train_loss": total_loss/len(xtrain),
               "validation_loss": _eval_loss(model, xval, yval, weights, phase, loss_name, beta, batch_size, device),
               "validation": metrics, "is_best": improved}
        history.append(row)
        write_json(path/"history.json", history)
        status.update(epoch=epoch, best_epoch=best_epoch, best_validation_metric=best)
        write_json(path/"status.json", status)
        LOG.info("EPOCH %s epoch=%d train_loss=%.8f validation_loss=%.8f validation=%s%s",
                 path.name, epoch, row["train_loss"], row["validation_loss"], json.dumps(metrics), " BEST" if improved else "")
        if stale >= settings["patience"]:
            LOG.info("EARLY STOP %s epoch=%d best_epoch=%d", path, epoch, best_epoch)
            break
    # No final-epoch refit: load the actual validation-best weights from disk.
    model, prep, checkpoint = load_predictor(path/"best.pt", device)
    metrics_by_split = {}
    artifacts = ["best.pt", "history.json", "preprocessor.json", "class_weights.json"]
    for name, frame in frames.items():
        p = predict_tensor(model, prep.transform(frame), batch_size, device)
        metrics_by_split[name] = calculate(frame[target].to_numpy(), p, phase)
        filename = f"predictions_{name}.parquet"
        write_frame(path/filename, prediction_frame(frame, p, phase, target))
        artifacts.append(filename)
    if phase == 1 and intermediate_frame is not None:
        p = predict_tensor(model, prep.transform(intermediate_frame), batch_size, device)
        write_frame(path/"intermediate_predictions.parquet", prediction_frame(intermediate_frame, p, 1))
        artifacts.append("intermediate_predictions.parquet")
    flat = [{"epoch": r["epoch"], "train_loss": r["train_loss"], "validation_loss": r["validation_loss"],
             **{k: v for k, v in r["validation"].items() if not isinstance(v, list)}} for r in history]
    atomic_write(path/"history.csv", lambda p: pd.DataFrame(flat).to_csv(p, index=False))
    result = {"phase": phase, "loss": loss_name, "beta": beta, "hidden": hidden, "seed": seed,
              "requested_input_dim": len(columns), "input_dim": len(prep.state["columns"]),
              "dropped_columns": prep.state["dropped_columns"], "best_epoch": checkpoint["best_epoch"],
              "primary_metric": primary, "best_validation_metric": checkpoint["best_validation_metric"],
              "epochs_completed": len(history), "attempt": status["attempt"],
              "metrics": metrics_by_split, "training": dict(settings), "training_seconds": time.monotonic()-started}
    write_json(path/"result.json", result)
    artifacts += ["result.json", "history.csv"]
    status.update(status="complete", completed_at=time.time(), artifacts=complete_artifacts(path, artifacts))
    write_json(path/"status.json", status)
    LOG.info("COMPLETE %s best_epoch=%d validation_%s=%.6f", path, best_epoch, primary, best)
    return result
