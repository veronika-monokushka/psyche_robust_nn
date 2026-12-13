"""Strict experiment configuration and supported architecture selection."""
from decimal import Decimal
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOSS_NAMES = {"ce", "log_cosh", "charbonnier", "cauchy", "welsch", "andrews"}
DEFAULT_TRAINING = {
    "batch_size": 32, "max_epochs": 300, "patience": 20,
    "learning_rate": 0.001, "weight_decay": 0.0, "device": "cpu", "num_threads": 1,
}
HIDDEN = {
    35: {1: {1: [16], 2: [8]}, 2: {1: [16, 8], 2: [8, 4]}},
    80: {1: {1: [64], 2: [32]}, 2: {1: [64, 32], 2: [32, 16]}},
}


def positive_int(x, name):
    if type(x) is not int or x < 1:
        raise ValueError(f"{name} must be a positive integer")


def parameters(name, spec):
    if name not in LOSS_NAMES:
        raise ValueError(f"Unknown loss: {name}")
    if name in {"ce", "log_cosh"}:
        if spec is not None:
            raise ValueError(f"{name} has no parameter; use null")
        return [None]
    if not isinstance(spec, dict):
        raise ValueError(f"{name}: expected {{value}} or {{min,max,step}}")
    if set(spec) == {"value"}:
        result = [float(spec["value"])]
    elif set(spec) in ({"min", "max"}, {"min", "max", "step"}):
        a, b = Decimal(str(spec["min"])), Decimal(str(spec["max"]))
        step = Decimal(str(spec.get("step", 0.1)))
        if not all(x.is_finite() for x in [a, b, step]) or step <= 0 or a > b:
            raise ValueError(f"{name}: invalid finite parameter range")
        if (b-a) % step != 0:
            raise ValueError(f"{name}: max must lie on the inclusive grid starting at min")
        n = int((b-a) / step) + 1
        if n > 10000:
            raise ValueError("Parameter grid exceeds 10000 values")
        result = [float(a+i*step) for i in range(n)]
    else:
        raise ValueError(f"{name}: unsupported parameter specification")
    if not all(math.isfinite(x) and x > 0 for x in result):
        raise ValueError(f"{name}: beta must be finite and positive")
    return result


def load_config(path):
    path = Path(path).resolve()
    raw = json.loads(path.read_text())
    allowed = {"data_path", "output_dir", "n_features", "seed", "training", "losses", "smoke_test", "top_k", "loss_names", "architectures"}
    if not isinstance(raw, dict) or set(raw)-allowed:
        raise ValueError(f"Unknown configuration keys: {set(raw)-allowed}")
    mode = raw.get("n_features", 35)
    if type(mode) is not int or mode not in {35, 80}:
        raise ValueError("n_features must be exactly 35 (union of five seeds) or 80")
    architectures_raw = raw.get("architectures", {})
    # Accept legacy shared lists, but always resolve to independent phase lists.
    if isinstance(architectures_raw, list):
        architectures_raw = {phase: architectures_raw for phase in ("phase_1", "phase_2")}
    if (not isinstance(architectures_raw, dict)
            or set(architectures_raw)-{"phase_1", "phase_2"}):
        raise ValueError("architectures must contain phase_1 and/or phase_2 lists")
    architectures = {}
    for phase in ("phase_1", "phase_2"):
        values = architectures_raw.get(phase, [1, 2])
        if (not isinstance(values, list) or not values
                or any(type(n) is not int or n not in (1, 2) for n in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"architectures.{phase} must be [1], [2], [1, 2], or [2, 1]")
        architectures[phase] = list(values)
    top_k = raw.get("top_k", 3)
    positive_int(top_k, "top_k")
    seed = raw.get("seed", 9845)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    training_raw = raw.get("training", {})
    if not isinstance(training_raw, dict) or set(training_raw)-{"phase_1", "phase_2"}:
        raise ValueError("training must contain phase_1 and/or phase_2 settings")
    training = {}
    for phase in ("phase_1", "phase_2"):
        overrides = training_raw.get(phase, {})
        if not isinstance(overrides, dict):
            raise ValueError(f"training.{phase} must be an object")
        settings = DEFAULT_TRAINING | overrides
        if set(settings)-set(DEFAULT_TRAINING):
            raise ValueError(f"Unknown settings keys: {set(settings)-set(DEFAULT_TRAINING)}")
        for key in ["batch_size", "max_epochs", "patience", "num_threads"]:
            positive_int(settings[key], key)
        for key in ["learning_rate", "weight_decay"]:
            v = float(settings[key])
            if not math.isfinite(v) or v < 0 or (key == "learning_rate" and v == 0):
                raise ValueError(f"Invalid {key}")
            settings[key] = v
        if settings["device"] not in {"cpu", "cuda"}:
            raise ValueError("device must be cpu or cuda")
        training[phase] = settings
    losses = raw.get("losses", {})
    if not isinstance(losses, dict) or not losses:
        raise ValueError("At least one loss is required")
    all_grids = {name: parameters(name, spec) for name, spec in losses.items()}
    loss_names = raw.get("loss_names", list(losses))
    if (not isinstance(loss_names, list) or not loss_names
            or any(not isinstance(name, str) or name not in LOSS_NAMES for name in loss_names)):
        raise ValueError("loss_names must be a nonempty list using only: " + ", ".join(sorted(LOSS_NAMES)))
    if len(set(loss_names)) != len(loss_names):
        raise ValueError("loss_names must not contain duplicates")
    missing = [name for name in loss_names if name not in losses]
    if missing:
        raise ValueError("Missing parameter specifications in losses for: " + ", ".join(missing))
    grid = {name: all_grids[name] for name in loss_names}
    cfg = {"data_path": str((ROOT / raw.get("data_path", "data/anon_processed_df_parquet")).resolve()),
           "output_dir": str((ROOT / raw.get("output_dir", "outputs/default_28")).resolve()),
           "n_features": mode, "architectures": architectures, "seed": seed, "top_k": top_k, "training": training, "loss_names": loss_names, "losses": losses, "grid": grid}
    if "smoke_test" in raw:
        smoke = raw["smoke_test"]
        if not isinstance(smoke, dict) or set(smoke) != {"max_participants", "test_participants", "validation_participants"}:
            raise ValueError("smoke_test needs max_participants, test_participants, validation_participants")
        for k, v in smoke.items():
            positive_int(v, f"smoke_test.{k}")
        if smoke["test_participants"] + smoke["validation_participants"] >= smoke["max_participants"]:
            raise ValueError("Smoke test must leave training participants")
        cfg["smoke_test"] = smoke
    return cfg
