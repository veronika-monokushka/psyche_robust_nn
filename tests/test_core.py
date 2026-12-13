import json
import math

import numpy as np
import pandas as pd
import pytest
import torch
from torch.nn import functional as F

from psyche_nn.config import load_config, parameters
from psyche_nn.data import Preprocessor, feature_columns, phase2_frame
from psyche_nn.losses import loss_value, residual_loss
from psyche_nn.metrics import calculate


def test_author_loss_forms_and_weighted_batch_reduction():
    logits = torch.tensor([[.2, -.3, 1., .4, -.1], [1., .2, -.4, -.3, .1]], dtype=torch.double, requires_grad=True)
    y = torch.tensor([2, 0])
    weights = torch.tensor([2., 1., 4., 1., 1.], dtype=torch.double)
    r = logits.softmax(1)-F.one_hot(y, 5)
    for name in ["charbonnier", "cauchy", "welsch", "andrews", "log_cosh"]:
        beta = None if name == "log_cosh" else 2.45
        v = r.detach().numpy()
        if name == "charbonnier": expected = np.sqrt(1+(v/beta)**2)
        elif name == "cauchy": expected = np.log1p(.5*(v/beta)**2)
        elif name == "welsch": expected = 1-np.exp(-.5*(v/beta)**2)
        elif name == "andrews": expected = np.where(np.abs(v)<np.pi*beta, beta*(1-np.cos(v/beta)), 2*beta)
        else: expected = np.log(np.cosh(v))
        expected = (expected.sum(1)*np.array([4., 2.])).sum()/2
        actual = loss_value(logits, y, weights, 1, name, beta)
        assert actual.item() == pytest.approx(expected)
        # Numerical gradient check differentiates through softmax and weight/reduction.
        assert torch.autograd.gradcheck(lambda z: loss_value(z, y, weights, 1, name, beta), (logits,))
    ce = loss_value(logits, y, weights, 1, "ce")
    expected_ce = -(logits.log_softmax(1)[range(2), y]*weights[y]).sum()/2
    assert ce.item() == pytest.approx(expected_ce.item())
    assert ce.item() != pytest.approx(F.cross_entropy(logits, y, weight=weights).item())
    binary = torch.tensor([[.2], [-.3]], dtype=torch.double, requires_grad=True)
    bw = torch.tensor([.6, 2.], dtype=torch.double)
    for name in ["ce", "log_cosh", "charbonnier", "cauchy", "welsch", "andrews"]:
        beta = 1.3 if name not in {"ce", "log_cosh"} else None
        assert torch.autograd.gradcheck(lambda z: loss_value(z, torch.tensor([0, 1]), bw, 2, name, beta), (binary,))


def test_preprocessing_train_only_drop_empty_and_binary_unchanged():
    train = pd.DataFrame({"user_id": ["a", "b", "c"], "x": [1., 3., np.nan],
                          "b": [0., 1., 1.], "empty": [np.nan]*3}, index=["a_3", "b_3", "c_3"])
    prep = Preprocessor.fit(train, ["x", "b", "empty"])
    assert prep.state["medians"]["x"] == 2.
    assert prep.state["scaler_mean"]["x"] == 2.
    assert prep.state["dropped_columns"] == ["empty"]
    val = pd.DataFrame({"x": [1000., np.nan], "b": [0., 1.], "empty": [5., 6.]})
    result = prep.transform(val)
    assert result.shape == (2, 2)
    assert result[:, 1].tolist() == [0., 1.]
    assert result[1, 0] == 0.
    assert result[0, 0] > 100


def test_month_join_keeps_target_and_absent_months_missing():
    d = pd.DataFrame({"user_id": ["a", "b"], "user_mth": [3, 3], "ref_label": [True, True],
                      "phq9_cat_start": [1., 2.], "phq9_cat_end": [2., 1.]}, index=["a_3", "b_3"])
    donor = pd.DataFrame({"user_id": ["a"], "user_mth": [2], "predicted_class": [4],
                          **{f"probability_{k}": [float(k == 4)] for k in range(5)}})
    p2 = phase2_frame(d, donor)
    assert p2.target.tolist() == [1, 0]
    assert p2.cat_m0.tolist() == [1., 2.]
    assert p2.loc["a_3", "cat_m2"] == 4
    assert p2.cat_m1.isna().all() and pd.isna(p2.loc["b_3", "cat_m2"])
    assert p2.phq9_cat_end.equals(d.phq9_cat_end)


def test_metrics_use_trapezoid_auprc_and_fixed_threshold():
    from sklearn.metrics import auc, average_precision_score, precision_recall_curve
    y = np.array([0, 1, 0, 1])
    p = np.array([.1, .2, .5, .8])
    result = calculate(y, p, 2)
    precision, recall, _ = precision_recall_curve(y, p)
    assert result["auprc"] == pytest.approx(auc(recall, precision))
    assert result["auprc"] != pytest.approx(average_precision_score(y, p))
    assert result["confusion_matrix"] == [[1, 1], [1, 1]]


def test_config_has_exact_feature_modes_and_parameterless_losses(tmp_path):
    for mode in [35, 80]:
        p = tmp_path/f"{mode}.json"
        p.write_text(json.dumps({"n_features": mode, "losses": {"ce": None}}))
        assert load_config(p)["n_features"] == mode
    p.write_text(json.dumps({"n_features": 13, "losses": {"ce": None}}))
    with pytest.raises(ValueError): load_config(p)
    p.write_text(json.dumps({"n_features": 35, "layers": 1, "losses": {"ce": None}}))
    with pytest.raises(ValueError): load_config(p)
    assert parameters("cauchy", {"min": 2.4, "max": 2.6, "step": .1}) == [2.4, 2.5, 2.6]
    with pytest.raises(ValueError): parameters("cauchy", {"min": .1, "max": .25, "step": .1})
    with pytest.raises(ValueError): parameters("ce", {"value": 1})
    assert [len(feature_columns(m, p)) for m in [35, 80] for p in [1, 2]] == [35, 23, 80, 83]


def test_full_data_counts_and_author_test_participants(tmp_path):
    from psyche_nn.config import ROOT
    from psyche_nn.data import load_data, get_splits
    d = load_data(ROOT/"data/anon_processed_df_parquet")
    assert len(d) == 29539
    assert d.ref_label.sum() == 10866
    assert d.user_id.nunique() == 4036
    splits = get_splits(d, tmp_path, 9845)
    assert {k: len(v) for k, v in splits.items()} == {"train": 2589, "validation": 647, "test": 800}
    # Independent numpy permutation reproduces sklearn's original RandomState shuffle.
    users = d.user_id.unique().tolist()
    order = np.random.RandomState(9845).permutation(len(users))
    assert splits["test"] == [users[i] for i in order[-800:]]
    assert int((d.loc[d.ref_label, "phq9_cat_end"] > d.loc[d.ref_label, "phq9_cat_start"]).sum()) == 2252


def test_early_stopping_restores_first_best_epoch(tmp_path):
    from psyche_nn.config import DEFAULT_TRAINING
    from psyche_nn.training import fit_stage, load_predictor
    # Tiny learning rate keeps validation predictions fixed: a controlled real
    # training run must stop on the tie, rather than continue until max_epochs.
    frames = {}
    for split in ["train", "validation", "test"]:
        frames[split] = pd.DataFrame({"user_id": [f"{split}{i}" for i in range(10)],
                                      "x": np.arange(10)/10,
                                      "phq9_cat_end": np.tile(np.arange(5), 2)},
                                     index=[f"{split}{i}_3" for i in range(10)])
    cfg = {"seed": 9845, "training": {"phase_1": DEFAULT_TRAINING | {"max_epochs": 6, "patience": 1, "learning_rate": 1e-12}}}
    result = fit_stage(tmp_path/"phase_1", frames, ["x"], 1, [4], "ce", None, cfg)
    assert result["best_epoch"] == 1
    assert result["epochs_completed"] == 2
    _, _, checkpoint = load_predictor(tmp_path/"phase_1/best.pt")
    assert checkpoint["best_epoch"] == 1


def test_training_settings_are_validated_independently_for_each_phase(tmp_path):
    from psyche_nn.config import DEFAULT_TRAINING
    p = tmp_path/"config.json"
    raw = {"losses": {"ce": None}, "training": {
        "phase_1": {"batch_size": 7, "learning_rate": .02},
        "phase_2": {"max_epochs": 11, "num_threads": 2}}}
    p.write_text(json.dumps(raw))
    cfg = load_config(p)
    assert cfg["training"]["phase_1"] == DEFAULT_TRAINING | raw["training"]["phase_1"]
    assert cfg["training"]["phase_2"] == DEFAULT_TRAINING | raw["training"]["phase_2"]
    for invalid in [{"batch_size": 32}, {"phase_3": {}}, {"phase_2": None},
                    {"phase_2": {"batch_size": 0}}, {"phase_1": {"device": "other"}},
                    {"phase_2": {"unknown": 1}}]:
        raw["training"] = invalid
        p.write_text(json.dumps(raw))
        with pytest.raises(ValueError):
            load_config(p)


def test_each_stage_uses_its_phase_optimizer_batches_epochs_and_threads(tmp_path, monkeypatch):
    import torch
    from psyche_nn import training
    from psyche_nn.config import DEFAULT_TRAINING
    frames = {split: pd.DataFrame({"user_id": [f"{split}{i}" for i in range(10)],
                                   "x": np.arange(10)/10, "phq9_cat_end": np.tile(np.arange(5), 2),
                                   "target": np.tile([0, 1], 5)},
                                  index=[f"{split}{i}_3" for i in range(10)])
              for split in ["train", "validation", "test"]}
    settings = {
        "phase_1": DEFAULT_TRAINING | {"batch_size": 3, "max_epochs": 1, "patience": 5,
                                        "learning_rate": .002, "weight_decay": .1, "num_threads": 1},
        "phase_2": DEFAULT_TRAINING | {"batch_size": 7, "max_epochs": 2, "patience": 6,
                                        "learning_rate": .004, "weight_decay": .2, "num_threads": 2}}
    cfg = {"seed": 9845, "training": settings}
    actual_adam, actual_loss, actual_threads = torch.optim.Adam, training.loss_value, torch.set_num_threads
    optimizers, batches, threads = [], [], []

    def adam(*args, **kwargs):
        optimizers.append(kwargs)
        return actual_adam(*args, **kwargs)

    def loss(logits, *args, **kwargs):
        if logits.requires_grad:
            batches.append(len(logits))
        return actual_loss(logits, *args, **kwargs)

    def set_threads(n):
        threads.append(n)
        actual_threads(n)

    monkeypatch.setattr(torch.optim, "Adam", adam)
    monkeypatch.setattr(training, "loss_value", loss)
    monkeypatch.setattr(torch, "set_num_threads", set_threads)
    try:
        for phase in (1, 2):
            start = len(batches)
            result = training.fit_stage(tmp_path/f"phase_{phase}", frames, ["x"], phase, [4], "ce", None, cfg)
            expected = settings[f"phase_{phase}"]
            assert result["training"] == expected
            assert result["epochs_completed"] == expected["max_epochs"]
            assert optimizers[-1] == {"lr": expected["learning_rate"], "weight_decay": expected["weight_decay"]}
            assert threads[-1] == expected["num_threads"]
            assert batches[start:] == ([3, 3, 3, 1] if phase == 1 else [7, 3, 7, 3])
    finally:
        actual_threads(1)


def test_union_of_author_five_seed_lists_and_all_configs():
    import ast
    from pathlib import Path
    from psyche_nn.config import ROOT, LOSS_NAMES
    tree = ast.parse((ROOT/"vendor/PSYCHE-D/combined_pipeline.py").read_text())
    for phase in (1, 2):
        name = f"SELECTED_COLS_{phase}"
        node = next(n for n in tree.body if isinstance(n, ast.Assign)
                    and isinstance(n.targets[0], ast.Name) and n.targets[0].id == name)
        seeds = ast.literal_eval(node.value)
        assert set(seeds) == {2732, 9845, 3264, 4859, 9225}
        expected = list(dict.fromkeys(c for cols in seeds.values() for c in cols))
        assert feature_columns(35, phase) == expected
        assert len(expected) == (35 if phase == 1 else 23)
    for path in (ROOT/"configs").glob("*.json"):
        load_config(path)
    for filename, mode in [("grid_35.json", 35), ("grid_80.json", 80)]:
        cfg = load_config(ROOT/"configs"/filename)
        assert cfg["n_features"] == mode
        assert set(cfg["losses"]) == LOSS_NAMES
        assert all(t["max_epochs"] == 500 for t in cfg["training"].values())
        ranges = {"charbonnier": (1.8, 4.3, 26), "cauchy": (2.6, 6.2, 37),
                  "welsch": (1.3, 4.2, 30), "andrews": (3.7, 6., 24)}
        for loss, (low, high, n) in ranges.items():
            assert (cfg["grid"][loss][0], cfg["grid"][loss][-1], len(cfg["grid"][loss])) == (low, high, n)


def test_andrews_cutoff_values_and_gradients():
    beta = .2
    r = torch.tensor([-1., -math.pi*beta, -.1, 0., .1, math.pi*beta, 1.],
                     dtype=torch.double, requires_grad=True)
    value = residual_loss(r, "andrews", beta)
    expected = np.where(np.abs(r.detach().numpy()) < math.pi*beta,
                        beta*(1-np.cos(r.detach().numpy()/beta)), 2*beta)
    np.testing.assert_allclose(value.detach().numpy(), expected, atol=1e-14)
    grad, = torch.autograd.grad(value.sum(), r)
    expected_grad = np.where(np.abs(r.detach().numpy()) < math.pi*beta,
                             np.sin(r.detach().numpy()/beta), 0.)
    np.testing.assert_allclose(grad.numpy(), expected_grad, atol=1e-14)
    assert torch.autograd.gradcheck(lambda z: residual_loss(z, "andrews", beta), (r,))



def test_top_three_phase1_selection_uses_test_kappa_and_stable_ties():
    from psyche_nn.pipeline import select_top_phase1
    rows = [{"name": str(i), "metrics": {"test": {"kappa": value}, "validation": {"kappa": 1-value}}}
            for i, value in enumerate([.1, .6, .2, .5, .6])]
    assert [r["name"] for r in select_top_phase1(rows)] == ["1", "4", "3"]
    assert len(select_top_phase1(rows[:2])) == 2
    with pytest.raises(ValueError, match="finite"):
        select_top_phase1([{"metrics": {"test": {"kappa": None}}}])


def test_top_k_config_validation_and_selection(tmp_path):
    import json
    from psyche_nn.config import load_config
    from psyche_nn.pipeline import select_top_phase1
    path = tmp_path/"config.json"
    raw = {"losses": {"ce": None}}
    path.write_text(json.dumps(raw))
    assert load_config(path)["top_k"] == 3
    rows = [{"metrics": {"test": {"kappa": value}}} for value in [.4, .6, .5]]
    for value in (1, 2, 5):
        raw["top_k"] = value
        path.write_text(json.dumps(raw))
        assert load_config(path)["top_k"] == value
        assert len(select_top_phase1(rows, value)) == min(value, 3)
    for value in (0, -1, True, 1.5, "3", None):
        raw["top_k"] = value
        path.write_text(json.dumps(raw))
        with pytest.raises(ValueError):
            load_config(path)


def test_loss_names_selection_order_and_validation(tmp_path):
    import json
    from psyche_nn.config import load_config
    path = tmp_path/"config.json"
    raw = {"losses": {"ce": None, "log_cosh": None, "cauchy": {"value": 2}}}
    path.write_text(json.dumps(raw))
    assert list(load_config(path)["grid"]) == ["ce", "log_cosh", "cauchy"]
    raw["loss_names"] = ["cauchy", "ce"]
    path.write_text(json.dumps(raw))
    cfg = load_config(path)
    assert list(cfg["grid"]) == ["cauchy", "ce"]
    assert cfg["loss_names"] == ["cauchy", "ce"]
    for value in ([], ["ce", "ce"], ["unknown"], "ce", [1], [None], ["welsch"]):
        raw["loss_names"] = value
        path.write_text(json.dumps(raw))
        with pytest.raises(ValueError):
            load_config(path)


def test_architecture_selection_validation(tmp_path):
    import json
    from psyche_nn.config import load_config
    path = tmp_path/"config.json"
    raw = {"losses": {"ce": None}}
    path.write_text(json.dumps(raw))
    assert load_config(path)["architectures"] == {"phase_1": [1, 2], "phase_2": [1, 2]}
    for value in ([1], [2], [1, 2], [2, 1]):
        raw["architectures"] = value
        path.write_text(json.dumps(raw))
        assert load_config(path)["architectures"] == {"phase_1": value, "phase_2": value}
    for value in ([], [0], [3], [True], [1.0], [1, 1], "1", None):
        raw["architectures"] = value
        path.write_text(json.dumps(raw))
        with pytest.raises(ValueError):
            load_config(path)


def test_independent_architecture_lists(tmp_path):
    import json
    from psyche_nn.config import load_config
    path = tmp_path/"config.json"
    raw = {"losses": {"ce": None}, "architectures": {"phase_1": [1], "phase_2": [2, 1]}}
    path.write_text(json.dumps(raw))
    assert load_config(path)["architectures"] == raw["architectures"]
    raw["architectures"] = {"phase_1": [1]}
    path.write_text(json.dumps(raw))
    assert load_config(path)["architectures"]["phase_2"] == [1, 2]
    for value in ({"phase_3": [1]}, {"phase_1": []}, {"phase_2": [1, 1]}, {"phase_2": [True]}):
        raw["architectures"] = value
        path.write_text(json.dumps(raw))
        with pytest.raises(ValueError):
            load_config(path)
