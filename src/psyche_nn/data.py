"""Adapted from author quarter filtering and phase-2 month joins (see vendor)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.utils import shuffle

from .artifacts import read_json, write_json

CATALOG = json.loads(Path(__file__).with_name("features.json").read_text())


def feature_columns(mode, phase):
    return list(CATALOG[str(mode)][str(phase)])


def load_data(path, smoke=None, seed=9845):
    d = pd.read_parquet(path)
    if not d.index.is_unique:
        raise ValueError("Dataset row IDs must be unique")
    d.index = d.index.astype(str)
    d.index.name = "row_id"
    try:
        d["user_id"] = [x.rsplit("_", 1)[0] for x in d.index]
        d["user_mth"] = [int(x.rsplit("_", 1)[1]) for x in d.index]
    except (ValueError, IndexError) as e:
        raise ValueError("Expected participant_month row IDs") from e
    if d.duplicated(["user_id", "user_mth"]).any():
        raise ValueError("Duplicate participant/month")
    d["ref_label"] = d.phq9_cat_end.notna()
    d["user_qtr"] = (d.user_mth-1)//3
    valid = set(zip(d.loc[d.ref_label, "user_id"], d.loc[d.ref_label, "user_qtr"]))
    d = d[[key in valid for key in zip(d.user_id, d.user_qtr)]].copy()
    if smoke:
        users = shuffle(d.user_id.unique().tolist(), random_state=seed)[:smoke["max_participants"]]
        d = d[d.user_id.isin(users)].copy()
    ref = d.loc[d.ref_label]
    if ref.phq9_cat_start.isna().any():
        raise ValueError("A labelled quarter is missing baseline category")
    if not ref.phq9_cat_end.isin(range(5)).all() or not ref.phq9_cat_start.isin(range(5)).all():
        raise ValueError("PHQ categories must be integers 0..4")
    return d


def get_splits(data, output, seed, smoke=None):
    """Author shuffle order and last 800 test users; extra validation shuffle of train."""
    ids = shuffle(data.user_id.unique().tolist(), random_state=seed)
    n_test = smoke["test_participants"] if smoke else 800
    n_val = smoke["validation_participants"] if smoke else 647
    if len(ids) <= n_test+n_val:
        raise ValueError("Not enough participants; use explicit smoke_test for tiny checks")
    remaining = shuffle(ids[:-n_test], random_state=seed)
    splits = {"train": list(remaining[n_val:]), "validation": list(remaining[:n_val]), "test": list(ids[-n_test:])}
    sets = [set(v) for v in splits.values()]
    assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    path = Path(output)/"splits.json"
    payload = {"seed": seed, "participants": splits}
    if path.exists():
        if read_json(path) != payload:
            raise ValueError("Existing participant splits differ; use a new output directory")
    else:
        write_json(path, payload)
    return splits


def split_frames(frame, splits):
    return {name: frame.loc[frame.user_id.isin(ids)].copy() for name, ids in splits.items()}


def phase2_frame(data, intermediate):
    """No target substitution: original quarter labels remain untouched.

    Join on (participant, month), not positional arrays. Absent intermediate months
    remain NaN for the train-fitted phase-2 imputer. Fully vectorized author logic.
    """
    ref = data.loc[data.ref_label].copy()
    ref["cat_m0"] = ref.phq9_cat_start
    indexed = intermediate.set_index(["user_id", "user_mth"])
    if not indexed.index.is_unique:
        raise ValueError("Duplicate intermediate participant/month")
    for m in [1, 2]:
        keys = pd.MultiIndex.from_arrays([ref.user_id, ref.user_mth-3+m], names=["user_id", "user_mth"])
        matched = indexed.reindex(keys)
        ref[f"cat_m{m}"] = matched["predicted_class"].to_numpy(dtype=float)
        for k in range(5):
            ref[f"proba_cat_{k}_m{m}"] = matched[f"probability_{k}"].to_numpy(dtype=float)
    ref["target"] = (ref.phq9_cat_end > ref.phq9_cat_start).astype(int)
    return ref


class Preprocessor:
    """Drop train-empty columns, median imputation, train StandardScaler for nonbinary."""
    def __init__(self, state):
        self.state = state

    @classmethod
    def fit(cls, frame, columns):
        from sklearn.preprocessing import StandardScaler
        x = frame[columns].astype(float)
        if np.isinf(x.to_numpy()).any():
            raise ValueError("Infinite feature value; no silent replacement")
        kept = [c for c in columns if x[c].notna().any()]
        if not kept:
            raise ValueError("All input columns are empty in train")
        binary = [c for c in kept if set(x[c].dropna().unique()) <= {0., 1.}]
        numeric = [c for c in kept if c not in binary]
        medians = x[kept].median().to_dict()
        filled = x[kept].fillna(medians)
        means, scales = {}, {}
        if numeric:
            scaler = StandardScaler().fit(filled[numeric])
            means = dict(zip(numeric, scaler.mean_.tolist()))
            scales = dict(zip(numeric, scaler.scale_.tolist()))
        return cls({"requested_columns": columns, "columns": kept,
                    "dropped_columns": [c for c in columns if c not in kept],
                    "binary_columns": binary, "numeric_columns": numeric,
                    "medians": medians, "scaler_mean": means, "scaler_scale": scales,
                    "fit_row_count": len(frame), "fit_row_ids": frame.index.tolist(),
                    "fit_participant_ids": sorted(frame.user_id.unique().tolist())})

    def transform(self, frame):
        s = self.state
        x = frame[s["columns"]].astype(float).fillna(s["medians"])
        for c in s["numeric_columns"]:
            x[c] = (x[c]-s["scaler_mean"][c])/s["scaler_scale"][c]
        # Pandas/Arrow may expose read-only buffers; torch.from_numpy expects writable data.
        result = x.to_numpy(dtype=np.float32, copy=True)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite values after preprocessing")
        return result
