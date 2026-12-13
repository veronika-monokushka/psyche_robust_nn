"""Selection and transactional summary-only stage completion."""
from pathlib import Path

import pytest

from psyche_nn.artifacts import completed, complete_artifacts, read_json, write_json
from psyche_nn.retention import compact_stage, validation_winners


def test_winners_use_validation_group_by_source_architecture_loss_and_stable_ties():
    rows = []
    for phase in (1, 2):
        for source in (None,) if phase == 1 else ("source_01", "source_02", "source_03"):
            for layers in (1, 2):
                metric = "kappa" if phase == 1 else "auprc"
                for beta, val in [(1., .3), (2., .7), (3., .7)]:
                    rows.append({"phase": phase, "source_id": source, "layers": layers, "loss": "cauchy",
                                 "beta": beta, "metrics": {"validation": {metric: val}, "test": {metric: 1-val}}})
    winners = validation_winners(rows)
    assert len(winners) == 8
    assert all(r["beta"] == 2. for r in winners)


def test_deletion_interruption_preserves_completed_summary_and_is_retryable(tmp_path, monkeypatch):
    stage = tmp_path/"stage"; stage.mkdir()
    write_json(stage/"result.json", {"loss": "cauchy", "beta": 2.0, "phase": 1, "best_epoch": 1, "primary_metric": "kappa", "metrics": {"test": {"kappa": .4}}})
    (stage/"best.pt").write_bytes(b"checkpoint")
    write_json(stage/"history.json", [{"epoch": 1, "train_loss": .5, "validation_loss": .6, "validation": {"kappa": .4}}])
    write_json(stage/"input_provenance.json", {"source_id": "source_01"})
    write_json(stage/"status.json", {"status": "complete", "attempt": 1,
               "artifacts": complete_artifacts(stage, ["result.json", "best.pt", "history.json", "input_provenance.json"])})
    original = Path.unlink

    def interrupted(path, *args, **kwargs):
        if path.name == "best.pt":
            raise KeyboardInterrupt("simulated interruption during deletion")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", interrupted)
    with pytest.raises(KeyboardInterrupt):
        compact_stage(stage)
    assert completed(stage)
    assert read_json(stage/"status.json")["retention"] == "summary_only"
    monkeypatch.setattr(Path, "unlink", original)
    compact_stage(stage)
    assert completed(stage)
    assert {p.name for p in stage.iterdir()} == {"result.json", "status.json", "input_provenance.json", "learning_curves.png"}
    (stage/"result.json").write_text("{}")
    assert not completed(stage)  # Actual damage remains detectable.
