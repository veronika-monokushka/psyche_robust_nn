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
    for name in ["charbonnier", "cauchy", "welsch", "log_cosh"]:
        beta = None if name == "log_cosh" else 2.45
        v = r.detach().numpy()
        if name == "charbonnier": expected = np.sqrt(1+(v/beta)**2)
        elif name == "cauchy": expected = np.log1p(.5*(v/beta)**2)
        elif name == "welsch": expected = 1-np.exp(-.5*(v/beta)**2)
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
    for name in ["ce", "log_cosh", "charbonnier", "cauchy", "welsch"]:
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
    for mode in [28, 80]:
        p = tmp_path/f"{mode}.json"
        p.write_text(json.dumps({"n_features": mode, "losses": {"ce": None}}))
        assert load_config(p)["n_features"] == mode
    p.write_text(json.dumps({"n_features": 13, "losses": {"ce": None}}))
    with pytest.raises(ValueError): load_config(p)
    p.write_text(json.dumps({"n_features": 28, "layers": 1, "losses": {"ce": None}}))
    with pytest.raises(ValueError): load_config(p)
    assert parameters("cauchy", {"min": 2.4, "max": 2.6, "step": .1}) == [2.4, 2.5, 2.6]
    with pytest.raises(ValueError): parameters("cauchy", {"min": .1, "max": .25, "step": .1})
    with pytest.raises(ValueError): parameters("ce", {"value": 1})
    assert [len(feature_columns(m, p)) for m in [28, 80] for p in [1, 2]] == [28, 13, 80, 83]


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
    cfg = {"seed": 9845, "training": DEFAULT_TRAINING | {"max_epochs": 6, "patience": 1, "learning_rate": 1e-12}}
    result = fit_stage(tmp_path/"phase_1", frames, ["x"], 1, [4], "ce", None, cfg)
    assert result["best_epoch"] == 1
    assert result["epochs_completed"] == 2
    _, _, checkpoint = load_predictor(tmp_path/"phase_1/best.pt")
    assert checkpoint["best_epoch"] == 1
