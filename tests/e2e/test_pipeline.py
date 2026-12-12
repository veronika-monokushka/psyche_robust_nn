"""Three requested real-data smoke scenarios, plus interruption/restart coverage."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import auc, cohen_kappa_score, precision_recall_curve

from psyche_nn.artifacts import completed, read_json, sha256
from psyche_nn.config import HIDDEN, ROOT
from psyche_nn.data import feature_columns
from psyche_nn.training import load_predictor, predict_tensor


def make_config(tmp_path, mode, losses, max_epochs=2, patience=2):
    config = {"data_path": str(ROOT/"data/anon_processed_df_parquet"), "output_dir": str(tmp_path/"output"),
              "n_features": mode, "seed": 9845,
              "training": {phase: {"batch_size": 32, "max_epochs": max_epochs, "patience": patience,
                                    "learning_rate": .001, "num_threads": 1}
                           for phase in ("phase_1", "phase_2")},
              "losses": losses,
              "smoke_test": {"max_participants": 128, "test_participants": 24, "validation_participants": 20}}
    path = tmp_path/"config.json"
    path.write_text(json.dumps(config))
    return path, Path(config["output_dir"])


def execute(path):
    p = subprocess.run([sys.executable, "-m", "psyche_nn", "run", "--config", str(path)], cwd=ROOT, capture_output=True, text=True, timeout=180)
    assert p.returncode == 0, p.stdout+"\n"+p.stderr
    return p


def verify_output(root, mode, loss_count):
    assert read_json(root/"run_status.json")["status"] == "complete"
    split = read_json(root/"splits.json")["participants"]
    a, b, c = map(set, [split["train"], split["validation"], split["test"]])
    assert [len(a), len(b), len(c)] == [84, 20, 24]
    assert not (a&b or a&c or b&c)
    selected = read_json(root/"selected_parameters.json")
    results = read_json(root/"results.json")
    assert len(results) == 4*loss_count
    for r in results:
        stage = root/r["stage"]
        assert completed(stage)
        assert r["beta"] == selected[r["loss"]]["beta"]
        assert r["hidden"] == HIDDEN[mode][r["layers"]][r["phase"]]
        assert r["requested_input_dim"] == len(feature_columns(mode, r["phase"]))
        prep = read_json(stage/"preprocessor.json")
        assert set(prep["fit_participant_ids"]) == a
        assert r["input_dim"] == len(prep["columns"])
        history = read_json(stage/"history.json")
        key = "kappa" if r["phase"] == 1 else "auprc"
        best = max(history, key=lambda x: x["validation"][key])
        assert r["best_epoch"] == best["epoch"]
        assert r["best_validation_metric"] == best["validation"][key]
        model, pp, ckpt = load_predictor(stage/"best.pt")
        assert ckpt["best_epoch"] == r["best_epoch"]
        for name, ids in split.items():
            pred = pd.read_parquet(stage/f"predictions_{name}.parquet")
            assert set(pred.user_id) <= set(ids)
            assert pred.index.is_unique and pred.notna().all().all()
            if r["phase"] == 1:
                ps = pred[[f"probability_{k}" for k in range(5)]].to_numpy()
                assert np.allclose(ps.sum(1), 1.)
                expected = cohen_kappa_score(pred.y_true, pred.predicted_class, weights="quadratic", labels=list(range(5)))
                assert r["metrics"][name]["kappa"] == pytest.approx(expected)
                assert len(r["metrics"][name]["recall_per_class"]) == 5
            else:
                assert np.array_equal(pred.predicted_class, pred.probability_1 >= .5)
                precision, recall, _ = precision_recall_curve(pred.y_true, pred.probability_1)
                assert r["metrics"][name]["auprc"] == pytest.approx(auc(recall, precision))
        if r["phase"] == 2:
            provenance = read_json(stage/"input_provenance.json")
            own_phase1 = root/provenance["source_phase1_stage"]
            assert f"layers_{r['layers']}" in own_phase1.parts
            assert provenance["source_checkpoint_sha256"] == sha256(own_phase1/"best.pt")
            assert provenance["parameter_researched_again"] is False
            inputs = pd.read_parquet(stage.parent/"phase_2_inputs.parquet")
            own = pd.read_parquet(own_phase1/"intermediate_predictions.parquet").set_index(["user_id", "user_mth"])
            for idx, row in inputs.head(25).iterrows():
                source_key = (row.user_id, int(row.user_mth)-1)
                if "cat_m2" in inputs and source_key in own.index:
                    assert row.cat_m2 == own.loc[source_key, "predicted_class"]
                    if "proba_cat_0_m2" in inputs:
                        assert row.proba_cat_0_m2 == pytest.approx(own.loc[source_key, "probability_0"])
            replay = predict_tensor(model, pp.transform(inputs), 32, "cpu")
            saved = pd.concat([pd.read_parquet(stage/f"predictions_{name}.parquet") for name in split]).reindex(inputs.index)
            assert np.allclose(replay, saved.probability_1.to_numpy())
        assert (stage/"learning_curves.png").stat().st_size > 100
    log = (root/"run.log").read_text()
    assert "INFO EPOCH " not in log and "EARLY STOP" not in log
    assert log.count("INFO START ") == len(list(root.rglob("best.pt")))
    assert log.count("INFO COMPLETE ") == len(list(root.rglob("best.pt")))
    assert (root/"metrics.csv").is_file()
    ranking = pd.read_csv(root/"best_models_test.csv")
    assert len(ranking) == 4*loss_count
    for phase in (1, 2):
        group = ranking.loc[ranking.phase == phase]
        assert group.test_score.is_monotonic_decreasing
        assert group.rank_in_phase.tolist() == list(range(1, len(group)+1))
    return results


def test_35_one_parameter_two_losses_and_completed_resume(tmp_path):
    path, root = make_config(tmp_path, 35, {"cauchy": {"value": 2.85}, "welsch": {"value": 1.3}})
    execute(path)
    verify_output(root, 35, 2)
    checkpoints = {str(p): (sha256(p), p.stat().st_mtime_ns) for p in root.rglob("best.pt")}
    assert len(checkpoints) == 8
    execute(path)
    assert checkpoints == {str(p): (sha256(p), p.stat().st_mtime_ns) for p in root.rglob("best.pt")}
    assert all(read_json(p)["attempt"] == 1 for p in root.rglob("status.json"))
    assert "SKIP completed" not in (root/"run.log").read_text()
    # A config mismatch must not overwrite the valid completed run's status.
    previous_status = (root/"run_status.json").read_bytes()
    bad = json.loads(path.read_text())
    bad["training"]["phase_2"]["learning_rate"] = .002
    path.write_text(json.dumps(bad))
    p = subprocess.run([sys.executable, "-m", "psyche_nn", "run", "--config", str(path)], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert p.returncode == 1 and "Use a new output_dir" in p.stderr
    assert (root/"run_status.json").read_bytes() == previous_status


def test_80_two_parameters_two_losses_transferred_without_search(tmp_path):
    path, root = make_config(tmp_path, 80, {"charbonnier": {"min": .5, "max": .6, "step": .1}, "andrews": {"min": .5, "max": .6, "step": .1}})
    process = execute(path)
    assert "INFO EPOCH " not in process.stderr and "EARLY STOP" not in process.stderr
    assert process.stderr.count("INFO START ") == 10
    assert process.stderr.count("INFO COMPLETE ") == 10
    verify_output(root, 80, 2)
    # 4 one-layer P1 candidates + 2 one-layer P2 + 2 two-layer P1 + 2 two-layer P2.
    assert len(list(root.rglob("best.pt"))) == 10
    for loss in ["charbonnier", "andrews"]:
        assert len(list((root/"layers_2"/loss).glob("beta_*"))) == 1
        assert (root/f"{loss}_parameters.png").stat().st_size > 100
        assert len(pd.read_csv(root/f"{loss}_parameters.csv")) == 2


def test_parameterless_loss_both_architectures_and_predict_cli(tmp_path):
    path, root = make_config(tmp_path, 35, {"ce": None})
    config = json.loads(path.read_text())
    config["training"]["phase_1"].update(max_epochs=1, batch_size=17, learning_rate=.002)
    config["training"]["phase_2"].update(max_epochs=3, patience=3, batch_size=43,
                                         learning_rate=.0005, weight_decay=.01, num_threads=2)
    path.write_text(json.dumps(config))
    execute(path)
    results = verify_output(root, 35, 1)
    assert len(list(root.rglob("best.pt"))) == 4
    for result in results:
        settings = config["training"][f"phase_{result['phase']}"]
        assert result["epochs_completed"] == settings["max_epochs"]
        assert all(result["training"][key] == value for key, value in settings.items())
    assert read_json(root/"selected_parameters.json")["ce"]["beta"] is None
    assert not (root/"ce_parameters.png").exists()
    stage = root/next(r["stage"] for r in results if r["layers"] == 2 and r["phase"] == 2)
    p = subprocess.run([sys.executable, "-m", "psyche_nn", "predict", "--model", str(stage/"best.pt"),
                        "--data", str(stage.parent/"phase_2_inputs.parquet"), "--output", str(tmp_path/"replay.parquet")],
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    replay = pd.read_parquet(tmp_path/"replay.parquet")
    assert replay.probability_1.between(0, 1).all()


def test_sigterm_keeps_completed_stages_and_restarts_partial_from_epoch_one(tmp_path):
    path, root = make_config(tmp_path, 35, {"ce": None}, max_epochs=80, patience=80)
    logpath = tmp_path/"process.log"
    interrupted = None
    with logpath.open("w") as log:
        process = subprocess.Popen([sys.executable, "-m", "psyche_nn", "run", "--config", str(path)], cwd=ROOT, stdout=log, stderr=log)
        try:
            deadline = time.monotonic()+120
            while time.monotonic() < deadline:
                states = []
                for p in root.rglob("status.json"):
                    try: states.append((p, read_json(p)))
                    except (OSError, ValueError): pass
                done = [p for p, s in states if s["status"] == "complete"]
                active = [p for p, s in states if s["status"] == "running" and s.get("epoch", 0) >= 1]
                if done and active:
                    interrupted = active[0]
                    preserved = {str(p.parent/"best.pt"): sha256(p.parent/"best.pt") for p in done}
                    process.send_signal(signal.SIGTERM)
                    break
                if process.poll() is not None: break
                time.sleep(.02)
            assert interrupted is not None, logpath.read_text()
            assert process.wait(timeout=30) == 130
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    assert read_json(root/"run_status.json")["status"] == "interrupted"
    assert read_json(interrupted)["status"] == "interrupted"
    execute(path)
    assert read_json(interrupted)["attempt"] == 2
    history = read_json(interrupted.parent/"history.json")
    assert history[0]["epoch"] == 1
    assert all(sha256(Path(p)) == checksum for p, checksum in preserved.items())
    assert read_json(root/"run_status.json")["status"] == "complete"


def test_union_all_six_losses_produce_24_selected_models(tmp_path):
    losses = {"ce": None, "log_cosh": None,
              "charbonnier": {"value": 2.45}, "cauchy": {"value": 2.85},
              "welsch": {"value": 1.3}, "andrews": {"value": 4.85}}
    path, root = make_config(tmp_path, 35, losses, max_epochs=1, patience=1)
    process = execute(path)
    results = verify_output(root, 35, 6)
    assert len(results) == 24
    assert "INFO EPOCH " not in process.stderr
    assert process.stderr.count("INFO START ") == 24
    assert process.stderr.count("INFO COMPLETE ") == 24
    assert read_json(root/"data_summary.json")["feature_counts"] == {"phase_1": 35, "phase_2": 23}
    for result in results:
        assert result["requested_input_dim"] == (35 if result["phase"] == 1 else 23)
