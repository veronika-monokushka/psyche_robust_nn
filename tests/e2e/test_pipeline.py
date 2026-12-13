"""Real-data staged full products, provenance, independent splits, and safe resume."""
import json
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
from psyche_nn.config import HIDDEN, ROOT, load_config
from psyche_nn.data import feature_columns
from psyche_nn.training import load_predictor, predict_tensor


def make_config(tmp_path, mode, losses, max_epochs=2, patience=2):
    cfg = {"data_path": str(ROOT/"data/anon_processed_df_parquet"), "output_dir": str(tmp_path/"output"),
           "n_features": mode, "seed": 9845,
           "training": {phase: {"batch_size": 32, "max_epochs": max_epochs, "patience": patience,
                                "learning_rate": .001, "num_threads": 1}
                        for phase in ("phase_1", "phase_2")},
           "losses": losses,
           "smoke_test": {"max_participants": 128, "test_participants": 24, "validation_participants": 20}}
    path = tmp_path/"config.json"
    path.write_text(json.dumps(cfg))
    return path, Path(cfg["output_dir"])


def execute(path, phase="all", expected=0):
    args = [sys.executable, "-m", "psyche_nn", "run", "--config", str(path)]
    if phase is not None:
        args += ["--phase", phase]
    proc = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=240)
    assert proc.returncode == expected, proc.stdout+"\n"+proc.stderr
    return proc


def verify_output(path, root, phase2=True):
    cfg = load_config(path)
    count1 = len(cfg["architectures"]["phase_1"])*sum(len(v) for v in cfg["grid"].values())
    count_sources = min(cfg["top_k"], count1)
    count2 = count_sources*len(cfg["architectures"]["phase_2"])*sum(len(v) for v in cfg["grid"].values()) if phase2 else 0
    assert read_json(root/"run_status.json")["status"] == ("complete" if phase2 else "phase_1_complete")
    split = read_json(root/"splits.json")["participants"]
    a, b, c = map(set, [split["train"], split["validation"], split["test"]])
    assert [len(a), len(b), len(c)] == [84, 20, 24]
    assert not (a&b or a&c or b&c)
    results = read_json(root/"results.json")
    first = [r for r in results if r["phase"] == 1]
    second = [r for r in results if r["phase"] == 2]
    assert len(first) == count1 and len(second) == count2
    sources = read_json(root/"top3_phase1.json")
    assert [s["stage"] for s in sources] == [r["stage"] for r in sorted(first, key=lambda r: r["metrics"]["test"]["kappa"], reverse=True)[:cfg["top_k"]]]
    assert all(s["selected_by"] == "phase_1.test.kappa" and s["selection_uses_test"] for s in sources)
    groups = {}
    for r in results:
        key = (r["phase"], r.get("source_id"), r["layers"], r["loss"])
        metric = "kappa" if r["phase"] == 1 else "auprc"
        if key not in groups or r["metrics"]["validation"][metric] > groups[key]["metrics"]["validation"][metric]:
            groups[key] = r
    keep = {r["stage"] for r in groups.values()} | {r["stage"] for r in sources}
    for r in results:
        stage = root/r["stage"]
        assert completed(stage)
        assert r["beta"] in cfg["grid"][r["loss"]]
        assert r["hidden"] == HIDDEN[cfg["n_features"]][r["layers"]][r["phase"]]
        assert r["requested_input_dim"] == len(feature_columns(cfg["n_features"], r["phase"]))
        state = read_json(stage/"status.json")
        assert not (stage/"preprocessor.json").exists()
        assert not (stage/"class_weights.json").exists()
        assert not (stage/"history.csv").exists()
        if r["stage"] not in keep:
            assert state["retention"] == "summary_only"
            assert set(p.name for p in stage.iterdir()) <= {"result.json", "status.json", "input_provenance.json", "learning_curves.png"}
            assert all(split in r["metrics"] for split in ("train", "validation", "test"))
            continue
        assert state["retention"] == "retained"
        history = read_json(stage/"history.json")
        primary = "kappa" if r["phase"] == 1 else "auprc"
        best = max(history, key=lambda x: x["validation"][primary])
        assert r["best_epoch"] == best["epoch"]
        assert r["best_validation_metric"] == best["validation"][primary]
        model, pp, checkpoint = load_predictor(stage/"best.pt")
        assert checkpoint["best_epoch"] == r["best_epoch"]
        assert set(pp.state["fit_participant_ids"]) == a
        for name, ids in split.items():
            pred = pd.read_parquet(stage/f"predictions_{name}.parquet")
            assert set(pred.user_id) <= set(ids)
            assert pred.index.is_unique and pred.notna().all().all()
            if r["phase"] == 1:
                probabilities = pred[[f"probability_{k}" for k in range(5)]].to_numpy()
                assert np.allclose(probabilities.sum(1), 1.)
                kappa = cohen_kappa_score(pred.y_true, pred.predicted_class, weights="quadratic", labels=list(range(5)))
                assert r["metrics"][name]["kappa"] == pytest.approx(kappa)
            else:
                assert np.array_equal(pred.predicted_class, pred.probability_1 >= .5)
                precision, recall, _ = precision_recall_curve(pred.y_true, pred.probability_1)
                assert r["metrics"][name]["auprc"] == pytest.approx(auc(recall, precision))
        if r["phase"] == 2:
            provenance = read_json(stage/"input_provenance.json")
            source = next(s for s in sources if s["source_id"] == r["source_id"])
            assert provenance["source_phase1_stage"] == source["stage"]
            assert provenance["source_checkpoint_sha256"] == sha256(root/source["stage"]/"best.pt")
            assert provenance["source_intermediate_predictions_sha256"] == sha256(root/source["stage"]/"intermediate_predictions.parquet")
            assert provenance["parameter_researched_again"] is True
            assert r["source_phase1_layers"] == source["layers"]
            inputs = pd.read_parquet(root/provenance["phase2_inputs_path"])
            assert provenance["phase2_inputs_sha256"] == sha256(root/provenance["phase2_inputs_path"])
            own = pd.read_parquet(root/source["stage"]/"intermediate_predictions.parquet").set_index(["user_id", "user_mth"])
            for _, row in inputs.head(25).iterrows():
                source_key = (row.user_id, int(row.user_mth)-1)
                if "cat_m2" in inputs and source_key in own.index:
                    assert row.cat_m2 == own.loc[source_key, "predicted_class"]
                    if "proba_cat_0_m2" in inputs:
                        assert row.proba_cat_0_m2 == pytest.approx(own.loc[source_key, "probability_0"])
            replay = predict_tensor(model, pp.transform(inputs), 32, "cpu")
            saved = pd.concat([pd.read_parquet(stage/f"predictions_{name}.parquet") for name in split]).reindex(inputs.index)
            assert np.allclose(replay, saved.probability_1.to_numpy())
        assert (stage/"learning_curves.png").stat().st_size > 100
    # Every source is crossed with EVERY target architecture/loss/beta.
    expected = {(layers, loss, beta) for layers in cfg["architectures"]["phase_1"] for loss, betas in cfg["grid"].items() for beta in betas}
    expected2 = {(layers, loss, beta) for layers in cfg["architectures"]["phase_2"] for loss, betas in cfg["grid"].items() for beta in betas}
    for source in sources if phase2 else []:
        assert {(r["layers"], r["loss"], r["beta"]) for r in second if r["source_id"] == source["source_id"]} == expected2
    assert {(r["layers"], r["loss"], r["beta"]) for r in first} == expected
    log = (root/"run.log").read_text()
    assert "INFO EPOCH " not in log and "EARLY STOP" not in log
    assert log.count("INFO START ") == count1+count2
    assert log.count("INFO COMPLETE ") == count1+count2
    ranking = pd.read_csv(root/"best_models_test.csv")
    assert len(ranking) == count1+count2
    assert len(pd.read_csv(root/"metrics.csv")) == 3*(count1+count2)
    for phase in (1, 2):
        group = ranking.loc[ranking.phase == phase]
        assert group.test_score.is_monotonic_decreasing
        assert group.rank_in_phase.tolist() == list(range(1, len(group)+1))
    assert len(list(root.rglob("best.pt"))) == len(keep)
    assert len(list(root.rglob("history.json"))) == len(keep)
    assert len(list(root.rglob("learning_curves.png"))) == count1+count2
    report = (root/"comparison.md").read_text()
    from psyche_nn.comparison import comparison_data
    selected_stages = {r["stage"] for phase in (1, 2)
                       for r in comparison_data(results, phase)[2].values()}
    for r in results:
        assert (f"({r['stage']}/learning_curves.png)" in report) == (r["stage"] in selected_stages)
    assert len(list(root.rglob("intermediate_predictions.parquet"))) == len(sources)
    assert sum(ranking.details_retained) == len(keep)
    assert ranking.loc[~ranking.details_retained, "model_path"].isna().all()
    summary = read_json(root/"retention_summary.json")
    assert summary["retained_models"] == len(keep)
    assert summary["summary_only_models"] == count1+count2-len(keep)
    assert summary["pending_models"] == 0
    return results


def test_35_full_cross_product_and_completed_resume(tmp_path):
    path, root = make_config(tmp_path, 35, {"cauchy": {"value": 2.85}, "welsch": {"value": 1.3}})
    execute(path)
    verify_output(path, root)
    checkpoints = {str(p): (sha256(p), p.stat().st_mtime_ns) for p in root.rglob("best.pt")}
    assert len(checkpoints) == 16
    execute(path)
    assert checkpoints == {str(p): (sha256(p), p.stat().st_mtime_ns) for p in root.rglob("best.pt")}
    assert all(read_json(p)["attempt"] == 1 for p in root.rglob("status.json"))
    before = (root/"run_status.json").read_bytes()
    bad = json.loads(path.read_text()); bad["training"]["phase_2"]["learning_rate"] = .002
    path.write_text(json.dumps(bad))
    proc = execute(path, expected=1)
    assert "Use a new output_dir" in proc.stderr
    assert (root/"run_status.json").read_bytes() == before


def test_80_phase1_only_then_phase2_every_parameter_for_both_architectures(tmp_path):
    path, root = make_config(tmp_path, 80, {"charbonnier": {"min": .5, "max": .6, "step": .1},
                                          "andrews": {"min": .5, "max": .6, "step": .1}})
    proc = execute(path, phase=None)  # Default command must run ONLY phase 1.
    verify_output(path, root, phase2=False)
    assert not (root/"phase_2").exists()
    assert proc.stderr.count("INFO START ") == 8
    preserved = {str(p): (sha256(p), p.stat().st_mtime_ns) for p in root.rglob("best.pt")}
    proc = execute(path, phase="2")
    verify_output(path, root)
    assert proc.stderr.count("INFO START ") == 24
    assert all((sha256(Path(p)), Path(p).stat().st_mtime_ns) == state for p, state in preserved.items())
    log = (root/"run.log").read_text().splitlines()
    first2 = next(i for i, line in enumerate(log) if "INFO START " in line and " phase=2 " in line)
    assert sum("INFO COMPLETE " in line for line in log[:first2]) == 8
    for layers in (1, 2):
        for loss in ("charbonnier", "andrews"):
            assert (root/"phase_1_parameters"/f"layers_{layers}"/f"{loss}_parameters.png").is_file()
    for source in read_json(root/"top3_phase1.json"):
        for layers in (1, 2):
            for loss in ("charbonnier", "andrews"):
                assert (root/"phase_2"/source["source_id"]/"parameters"/f"layers_{layers}"/f"{loss}_parameters.png").is_file()


    # Compact summaries must remain completed when the entire phase is repeated.
    fingerprints = {str(p): (sha256(p), p.stat().st_mtime_ns) for p in root.rglob("best.pt")}
    result_bytes = {str(root/r["stage"]/"result.json"): (root/r["stage"]/"result.json").read_bytes()
                    for r in read_json(root/"results.json")}
    proc = execute(path, phase="2")
    assert "INFO START " not in proc.stderr and "INFO COMPLETE " not in proc.stderr
    assert all((sha256(Path(p)), Path(p).stat().st_mtime_ns) == state for p, state in fingerprints.items())
    assert all(Path(p).read_bytes() == value for p, value in result_bytes.items())
    assert all(read_json(p)["attempt"] == 1 for p in root.rglob("status.json"))


def test_phase2_requires_completed_phase1_without_training(tmp_path):
    path, root = make_config(tmp_path, 35, {"ce": None})
    proc = execute(path, phase="2", expected=1)
    assert "Phase 1 is incomplete" in proc.stderr
    assert not list(root.rglob("best.pt"))


def test_parameterless_loss_fewer_than_three_sources_and_predict_cli(tmp_path):
    path, root = make_config(tmp_path, 35, {"ce": None})
    cfg = json.loads(path.read_text())
    cfg["training"]["phase_1"].update(max_epochs=1, batch_size=17, learning_rate=.002)
    cfg["training"]["phase_2"].update(max_epochs=3, patience=3, batch_size=43,
                                      learning_rate=.0005, weight_decay=.01, num_threads=2)
    path.write_text(json.dumps(cfg))
    execute(path)
    results = verify_output(path, root)
    assert len(results) == 6 and len(read_json(root/"top3_phase1.json")) == 2
    assert all(r["beta"] is None for r in results)
    for r in results:
        settings = cfg["training"][f"phase_{r['phase']}"]
        assert r["epochs_completed"] == settings["max_epochs"]
        assert all(r["training"][key] == value for key, value in settings.items())
    stage = root/next(r["stage"] for r in results if r["phase"] == 2)
    inputs = root/read_json(stage/"input_provenance.json")["phase2_inputs_path"]
    proc = subprocess.run([sys.executable, "-m", "psyche_nn", "predict", "--model", str(stage/"best.pt"),
                           "--data", str(inputs), "--output", str(tmp_path/"replay.parquet")],
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert pd.read_parquet(tmp_path/"replay.parquet").probability_1.between(0, 1).all()


def test_sigterm_keeps_completed_stages_and_restarts_partial_from_epoch_one(tmp_path):
    path, root = make_config(tmp_path, 35, {"ce": None}, max_epochs=80, patience=80)
    logpath = tmp_path/"process.log"
    interrupted = None
    with logpath.open("w") as log:
        process = subprocess.Popen([sys.executable, "-m", "psyche_nn", "run", "--config", str(path), "--phase", "1"], cwd=ROOT, stdout=log, stderr=log)
        try:
            deadline = time.monotonic()+120
            while time.monotonic() < deadline:
                states = []
                for p in root.rglob("status.json"):
                    try: states.append((p, read_json(p)))
                    except (OSError, ValueError): pass
                done = [p for p, state in states if state["status"] == "complete"]
                active = [p for p, state in states if state["status"] == "running" and state.get("epoch", 0) >= 1]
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
                process.kill(); process.wait()
    assert read_json(root/"run_status.json")["status"] == "interrupted"
    assert read_json(interrupted)["status"] == "interrupted"
    execute(path, phase="1")
    assert read_json(interrupted)["attempt"] == 2
    assert read_json(interrupted.parent/"history.json")[0]["epoch"] == 1
    assert all(sha256(Path(p)) == checksum for p, checksum in preserved.items())
    assert read_json(root/"run_status.json")["status"] == "phase_1_complete"
    assert not (root/"phase_2").exists()


def test_union_all_six_losses_full_products_and_quiet_logs(tmp_path):
    losses = {"ce": None, "log_cosh": None, "charbonnier": {"value": 2.45},
              "cauchy": {"value": 2.85}, "welsch": {"value": 1.3}, "andrews": {"min": 4.8, "max": 5.0, "step": .1}}
    path, root = make_config(tmp_path, 35, losses, max_epochs=1, patience=1)
    proc = execute(path)
    results = verify_output(path, root)
    assert len(results) == 64
    assert proc.stderr.count("INFO START ") == 64 and proc.stderr.count("INFO COMPLETE ") == 64
    assert 48 <= len(list(root.rglob("best.pt"))) <= 51
    assert "INFO EPOCH " not in proc.stderr
    assert read_json(root/"data_summary.json")["feature_counts"] == {"phase_1": 35, "phase_2": 23}


def test_configurable_top_k_one_source(tmp_path):
    path, root = make_config(tmp_path, 35, {"ce": None})
    raw = json.loads(path.read_text())
    raw["top_k"] = 1
    path.write_text(json.dumps(raw))
    execute(path)
    results = verify_output(path, root)
    assert len(read_json(root/"top3_phase1.json")) == 1
    assert len(read_json(root/"results.json")) == 4


def test_selected_losses_apply_to_both_phases(tmp_path):
    path, root = make_config(tmp_path, 35, {"ce": None, "log_cosh": None, "cauchy": {"value": 2.0}})
    raw = json.loads(path.read_text())
    raw.update(top_k=1, loss_names=["log_cosh", "ce"])
    path.write_text(json.dumps(raw))
    execute(path)
    verify_output(path, root)
    rows = read_json(root/"results.json")
    assert len(rows) == 8
    for phase in (1, 2):
        assert {r["loss"] for r in rows if r["phase"] == phase} == {"ce", "log_cosh"}
    assert not list(root.rglob("cauchy"))


def test_single_architecture_phase1_then_phase2(tmp_path):
    path, root = make_config(tmp_path, 35, {"ce": None})
    raw = json.loads(path.read_text())
    raw.update(architectures=[1], top_k=1)
    path.write_text(json.dumps(raw))
    execute(path, phase="1")
    verify_output(path, root, phase2=False)
    execute(path, phase="2")
    verify_output(path, root)
    rows = read_json(root/"results.json")
    assert len(rows) == 2
    assert {r["layers"] for r in rows} == {1}
    assert not list(root.rglob("layers_2"))


def test_different_architectures_by_phase(tmp_path):
    path, root = make_config(tmp_path, 35, {"ce": None})
    raw = json.loads(path.read_text())
    raw.update(architectures={"phase_1": [1], "phase_2": [2]}, top_k=1)
    path.write_text(json.dumps(raw))
    execute(path, phase="1")
    verify_output(path, root, phase2=False)
    execute(path, phase="2")
    verify_output(path, root)
    rows = read_json(root/"results.json")
    assert [(r["phase"], r["layers"]) for r in rows] == [(1, 1), (2, 2)]
