"""Descriptive test maxima by loss and architecture, with published baselines."""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .artifacts import atomic_write, read_json

LOSS_LABELS = {"ce": "CE", "log_cosh": "Log-Cosh", "charbonnier": "Charbonnier",
               "cauchy": "Коши", "welsch": "Уэлша", "andrews": "Эндрюса"}
ARTICLE = "https://mhealth.jmir.org/2022/3/e34148/"


def comparison_data(results, phase):
    """Keep the first tied maximum; phase 2 also searches all saved sources."""
    metric = "kappa" if phase == 1 else "auprc"
    rows = [r for r in results if r["phase"] == phase]
    losses = [name for name in LOSS_LABELS if any(r["loss"] == name for r in rows)]
    winners = {}
    for r in rows:
        value = r["metrics"]["test"].get(metric)
        if value is None or not math.isfinite(value):
            continue
        key = (r["loss"], r["layers"])
        if key not in winners or value > winners[key]["metrics"]["test"][metric]:
            winners[key] = r
    return metric, losses, winners


def _number(value):
    return f"{value:.4f}".replace(".", ",")


def write_comparison(root, results=None):
    root = Path(root)
    results = read_json(root/"results.json") if results is None else results
    lines = ["# Сравнение со статьёй", "",
             "Все наши значения — максимумы **test** для каждой пары «потеря + число скрытых слоёв».",
             "Перебираются сохранённые β, а во второй фазе — также источники первой модели. "
             "Лучшая эпоха каждого обучения выбирается по validation.", "",
             "Максимумы по test служат описательным сравнением и могут быть завышены из-за выбора по test. "
             "В статье использованы пять разбиений участников, у нас — одно. "
             "Отсутствующие варианты не заменяются нулём.", "",
             f"Источник результатов LightGBM DART: [Makhmutova et al., 2022]({ARTICLE}).", ""]
    for phase in (1, 2):
        metric, losses, winners = comparison_data(results, phase)
        baseline = .476 if phase == 1 else .310
        label = "каппа" if phase == 1 else "AUPRC"
        target = "категория PHQ-9" if phase == 1 else "ухудшение PHQ-9"
        article_features = "22–28" if phase == 1 else "13"
        lines += [f"## Фаза {phase} — {target}, {label} ↑", ""]
        if not losses:
            lines += ["Результатов этой фазы пока нет.", ""]
            continue
        columns = []
        for layers in (1, 2):
            dims = sorted({r["input_dim"] for r in results
                           if r["phase"] == phase and r["layers"] == layers and "input_dim" in r})
            dimensions = "/".join(map(str, dims)) if dims else "—"
            columns.append(f"{dimensions} признаков, {layers} " + ("слой" if layers == 1 else "слоя"))
        lines += [f"| Модель / потеря | Статья, {article_features} признаков | {columns[0]} | {columns[1]} |",
                  "| :--- | ---: | ---: | ---: |",
                  f"| LightGBM DART | {_number(baseline)} | — | — |"]
        series = {}
        for layers in (1, 2):
            series[layers] = [winners[(loss, layers)]["metrics"]["test"][metric]
                              if (loss, layers) in winners else float("nan") for loss in losses]
        for i, loss in enumerate(losses):
            values = [_number(series[k][i]) if math.isfinite(series[k][i]) else "Не проверялась" for k in (1, 2)]
            lines.append(f"| {LOSS_LABELS[loss]} | — | {values[0]} | {values[1]} |")
        fig = plt.figure(figsize=(13, 5.5))
        ax = fig.add_axes([.08, .17, .58, .70])
        try:
            for layers, marker in ((1, "o"), (2, "s")):
                ax.plot(range(len(losses)), series[layers], marker=marker, label=columns[layers-1])
            ax.axhline(baseline, color="black", linestyle="--",
                       label=f"LightGBM DART: {_number(baseline)}")
            points = [(i, v) for values in series.values() for i, v in enumerate(values) if math.isfinite(v)]
            if points:
                x, best = max(points, key=lambda p: p[1])
                ax.annotate("", xy=(x, best), xytext=(x, baseline),
                            arrowprops={"arrowstyle": "|-|", "color": "#b2182b", "linewidth": 2})
                delta = f"{best-baseline:+.4f}".replace(".", ",")
                fig.text(.70, .20, f"Разница = {delta}", color="#b2182b", fontsize=12)
            ax.set_xticks(range(len(losses)), [LOSS_LABELS[n] for n in losses])
            ax.set(xlabel="Функция потерь", ylabel=f"{label} ↑", title=f"Фаза {phase} — {target}")
            ax.grid(axis="y", alpha=.25)
            ax.margins(x=.07, y=.15)
            fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.69, .88))
            image = f"comparison_phase_{phase}.png"
            atomic_write(root/image, lambda p: fig.savefig(p, format="png", dpi=180))
        finally:
            plt.close(fig)
        lines += ["", f"![Фаза {phase}: {label}]({image})", ""]
    lines += ["## Кривые обучения моделей из таблиц", "",
              "Для каждой пары «потеря + число скрытых слоёв» показан тот же вариант, "
              "который выбран в таблице по test (с тем же β и источником первой фазы).",
              "",
              "Train/validation loss и основная validation-метрика по эпохам. "
              "Вертикальная отметка показывает лучшую эпоху.", ""]
    for phase in (1, 2):
        _, losses, winners = comparison_data(results, phase)
        phase_rows = [winners[(loss, layers)] for loss in losses for layers in (1, 2)
                      if (loss, layers) in winners]
        if not phase_rows:
            continue
        lines += [f"### Фаза {phase}", ""]
        for r in phase_rows:
            beta = "без β" if r["beta"] is None else f"β={r['beta']:g}"
            source = f" · {r['source_id']}" if r.get("source_id") else ""
            caption = (f"Фаза {phase} · {r['layers']} скрыт. слоя · "
                       f"{LOSS_LABELS[r['loss']]} · {beta}{source}")
            lines += [f"#### {caption}", ""]
            curve = Path(r["stage"])/"learning_curves.png"
            if not (root/curve).exists() and (root/r["stage"]/"history.json").exists():
                from .plots import learning_curves
                learning_curves(root/r["stage"])
            if (root/curve).exists():
                lines += [f"![{caption}]({curve.as_posix()})", ""]
            else:
                lines += ["Кривая недоступна: PNG и история эпох не сохранены в этом запуске.", ""]
    output = root/"comparison.md"
    atomic_write(output, lambda p: p.write_text("\n".join(lines)+"\n", encoding="utf-8"))
    return output
