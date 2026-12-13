from PIL import Image

from psyche_nn.comparison import comparison_data, write_comparison


def row(phase, layers, loss, beta, score, source=None):
    return {"phase": phase, "layers": layers, "loss": loss, "beta": beta,
            "input_dim": 35 if phase == 1 else 23, "source_id": source,
            "stage": f"layers_{layers}/{loss}/beta_{beta}/phase_{phase}",
            "metrics": {"test": {"kappa" if phase == 1 else "auprc": score},
                        "validation": {"kappa" if phase == 1 else "auprc": 1-score}}}


def test_maxima_search_beta_and_sources_keep_first_tie():
    a = row(2, 1, "cauchy", 1, .32, "source_01")
    b = row(2, 1, "cauchy", 2, .38, "source_02")
    c = row(2, 1, "cauchy", 3, .38, "source_03")
    _, losses, winners = comparison_data([a, b, c], 2)
    assert losses == ["cauchy"]
    assert winners[("cauchy", 1)] is b


def test_report_tables_images_and_missing_phase(tmp_path):
    rows = [row(1, 1, "ce", None, .48), row(1, 2, "ce", None, .49),
            row(1, 1, "cauchy", 1, .50), row(1, 1, "cauchy", 2, .51)]
    output = write_comparison(tmp_path, rows)
    text = output.read_text()
    assert "| Коши | — | 0,5100 | Не проверялась |" in text
    assert "| LightGBM DART | 0,4760 | — | — |" in text
    assert "35 признаков, 1 слой" in text
    assert "Результатов этой фазы пока нет" in text
    assert not (tmp_path/"comparison_phase_2.png").exists()
    rows += [row(2, 1, "ce", None, .30), row(2, 2, "ce", None, .37)]
    write_comparison(tmp_path, rows)
    text = output.read_text()
    assert "23 признаков, 2 слоя" in text
    assert "| LightGBM DART | 0,3100 | — | — |" in text
    for phase in (1, 2):
        image = tmp_path/f"comparison_phase_{phase}.png"
        assert f"]({image.name})" in text
        with Image.open(image) as im:
            im.verify()


def test_curves_match_table_winners_only(tmp_path):
    rows = [row(1, 1, "cauchy", 1, .50), row(1, 1, "cauchy", 2, .51),
            row(1, 2, "ce", None, .49),
            row(2, 1, "cauchy", 1, .32, "source_01"),
            row(2, 1, "cauchy", 2, .38, "source_02"),
            row(2, 1, "cauchy", 3, .38, "source_03")]
    for r in rows:
        stage = tmp_path/r["stage"]
        stage.mkdir(parents=True, exist_ok=True)
        (stage/"learning_curves.png").write_bytes(b"existing curve")
    text = write_comparison(tmp_path, rows).read_text()
    selected = {r["stage"] for phase in (1, 2)
                for r in comparison_data(rows, phase)[2].values()}
    for r in rows:
        assert (f"({r['stage']}/learning_curves.png)" in text) == (r["stage"] in selected)
    assert text.count("#### Фаза") == len(selected) == 3
