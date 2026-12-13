import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from psyche_nn.reporting import write_test_ranking


def test_twenty_models_ranked_by_test_without_changing_results(tmp_path):
    results = []
    for phase in (1, 2):
        primary = "kappa" if phase == 1 else "auprc"
        for layers in (1, 2):
            for i, loss in enumerate(("ce", "log_cosh", "charbonnier", "cauchy", "welsch")):
                score = (i+layers)/10
                test = {primary: score, "accuracy": .4}
                if phase == 1:
                    test["recall_per_class"] = [.1, .2, .3, .4, .5]
                results.append({"phase": phase, "layers": layers, "loss": loss,
                                "beta": None if i < 2 else 1.3, "best_epoch": 7,
                                "stage": f"layers_{layers}/{loss}/beta_none/phase_{phase}",
                                "metrics": {"validation": {primary: 1-score}, "test": test}})
    source = tmp_path/"results.json"
    source.write_text(json.dumps(results))
    before = source.read_bytes()
    run = subprocess.run([sys.executable, "-m", "psyche_nn", "summarize", "--output", str(tmp_path)],
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    table = pd.read_csv(tmp_path/"best_models_test.csv")
    assert len(table) == 20
    assert not table.duplicated(["phase", "layers", "loss"]).any()
    assert source.read_bytes() == before
    assert set(table.epoch_selected_by) == {"validation"}
    for phase in (1, 2):
        group = table[table.phase == phase]
        assert group.test_score.is_monotonic_decreasing
        assert group.rank_in_phase.tolist() == list(range(1, 11))
        for _, row in group.iterrows():
            original = next(r for r in results if (r['phase'], r['layers'], r['loss']) == (phase, row.layers, row.loss))
            assert row.test_score == pytest.approx(original['metrics']['test'][row.primary_metric])
            assert row.best_epoch == 7
            assert pd.isna(row.model_path)
            assert not row.details_retained
            assert row.stage == original["stage"]
    assert table.loc[table.phase == 1, 'test_recall_class_4'].tolist() == [.5]*10
    assert table.loc[table.phase == 2, 'test_kappa'].isna().all()
    write_test_ranking(tmp_path)
    pd.testing.assert_frame_equal(table, pd.read_csv(tmp_path/'best_models_test.csv'))


def test_empty_or_duplicate_results_rejected(tmp_path):
    with pytest.raises(ValueError, match="No model"):
        write_test_ranking(tmp_path, [])
    r = {"phase": 1, "layers": 1, "loss": "ce", "beta": None, "best_epoch": 2,
         "stage": "example", "metrics": {"test": {"kappa": .3}}}
    with pytest.raises(ValueError, match="duplicate"):
        write_test_ranking(tmp_path, [r, r])



def test_ranking_distinguishes_source_and_beta_in_full_phase2_grid(tmp_path):
    rows = []
    for source in ("source_01", "source_02", "source_03"):
        for beta in (.5, .6):
            rows.append({"phase": 2, "layers": 1, "loss": "andrews", "beta": beta,
                         "best_epoch": 1, "source_id": source, "source_phase1_loss": "ce",
                         "stage": f"{source}/andrews/{beta}", "metrics": {"test": {"auprc": beta}}})
    write_test_ranking(tmp_path, rows)
    table = pd.read_csv(tmp_path/"best_models_test.csv")
    assert len(table) == 6
    assert not table.duplicated(["source_id", "layers", "loss", "beta"]).any()
    for _, group in table.groupby("source_id"):
        assert group.rank_in_source.tolist() == [1, 2]
        assert group.beta.tolist() == [.6, .5]
