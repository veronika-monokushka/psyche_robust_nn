# Сравнение со статьёй

Все наши значения — максимумы **test** для каждой пары «потеря + число скрытых слоёв».
Перебираются сохранённые β, а во второй фазе — также источники первой модели. Лучшая эпоха каждого обучения выбирается по validation.

Максимумы по test служат описательным сравнением и могут быть завышены из-за выбора по test. В статье использованы пять разбиений участников, у нас — одно. Отсутствующие варианты не заменяются нулём.

Источник результатов LightGBM DART: [Makhmutova et al., 2022](https://mhealth.jmir.org/2022/3/e34148/).

## Фаза 1 — категория PHQ-9, каппа ↑

| Модель / потеря | Статья, 22–28 признаков | 35 признаков, 1 слой | — признаков, 2 слоя |
| :--- | ---: | ---: | ---: |
| LightGBM DART | 0,4760 | — | — |
| CE | — | 0,4889 | Не проверялась |
| Log-Cosh | — | 0,4913 | Не проверялась |
| Charbonnier | — | 0,4996 | Не проверялась |
| Коши | — | 0,4996 | Не проверялась |
| Уэлша | — | 0,4971 | Не проверялась |
| Эндрюса | — | 0,4989 | Не проверялась |

![Фаза 1: каппа](comparison_phase_1.png)

## Фаза 2 — ухудшение PHQ-9, AUPRC ↑

Результатов этой фазы пока нет.

## Кривые обучения всех моделей

Train/validation loss и основная validation-метрика по эпохам. Вертикальная отметка показывает лучшую эпоху.

### Фаза 1

#### Фаза 1 · 1 скрыт. слоя · CE · без β

![Фаза 1 · 1 скрыт. слоя · CE · без β](layers_1/ce/beta_none/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Log-Cosh · без β

![Фаза 1 · 1 скрыт. слоя · Log-Cosh · без β](layers_1/log_cosh/beta_none/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Charbonnier · β=15.1

![Фаза 1 · 1 скрыт. слоя · Charbonnier · β=15.1](layers_1/charbonnier/beta_15p1/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Charbonnier · β=15.2

![Фаза 1 · 1 скрыт. слоя · Charbonnier · β=15.2](layers_1/charbonnier/beta_15p2/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Charbonnier · β=15.3

![Фаза 1 · 1 скрыт. слоя · Charbonnier · β=15.3](layers_1/charbonnier/beta_15p3/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Charbonnier · β=15.4

![Фаза 1 · 1 скрыт. слоя · Charbonnier · β=15.4](layers_1/charbonnier/beta_15p4/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Charbonnier · β=15.5

![Фаза 1 · 1 скрыт. слоя · Charbonnier · β=15.5](layers_1/charbonnier/beta_15p5/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Charbonnier · β=15.6

![Фаза 1 · 1 скрыт. слоя · Charbonnier · β=15.6](layers_1/charbonnier/beta_15p6/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Charbonnier · β=15.7

![Фаза 1 · 1 скрыт. слоя · Charbonnier · β=15.7](layers_1/charbonnier/beta_15p7/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Charbonnier · β=15.8

![Фаза 1 · 1 скрыт. слоя · Charbonnier · β=15.8](layers_1/charbonnier/beta_15p8/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Charbonnier · β=15.9

![Фаза 1 · 1 скрыт. слоя · Charbonnier · β=15.9](layers_1/charbonnier/beta_15p9/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Charbonnier · β=16

![Фаза 1 · 1 скрыт. слоя · Charbonnier · β=16](layers_1/charbonnier/beta_16/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Charbonnier · β=16.1

![Фаза 1 · 1 скрыт. слоя · Charbonnier · β=16.1](layers_1/charbonnier/beta_16p1/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Charbonnier · β=16.2

![Фаза 1 · 1 скрыт. слоя · Charbonnier · β=16.2](layers_1/charbonnier/beta_16p2/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Charbonnier · β=16.3

![Фаза 1 · 1 скрыт. слоя · Charbonnier · β=16.3](layers_1/charbonnier/beta_16p3/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Charbonnier · β=16.4

![Фаза 1 · 1 скрыт. слоя · Charbonnier · β=16.4](layers_1/charbonnier/beta_16p4/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Charbonnier · β=16.5

![Фаза 1 · 1 скрыт. слоя · Charbonnier · β=16.5](layers_1/charbonnier/beta_16p5/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Charbonnier · β=16.6

![Фаза 1 · 1 скрыт. слоя · Charbonnier · β=16.6](layers_1/charbonnier/beta_16p6/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Charbonnier · β=16.7

![Фаза 1 · 1 скрыт. слоя · Charbonnier · β=16.7](layers_1/charbonnier/beta_16p7/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Charbonnier · β=16.8

![Фаза 1 · 1 скрыт. слоя · Charbonnier · β=16.8](layers_1/charbonnier/beta_16p8/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Charbonnier · β=16.9

![Фаза 1 · 1 скрыт. слоя · Charbonnier · β=16.9](layers_1/charbonnier/beta_16p9/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Charbonnier · β=17

![Фаза 1 · 1 скрыт. слоя · Charbonnier · β=17](layers_1/charbonnier/beta_17/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Charbonnier · β=17.1

![Фаза 1 · 1 скрыт. слоя · Charbonnier · β=17.1](layers_1/charbonnier/beta_17p1/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Коши · β=15.1

![Фаза 1 · 1 скрыт. слоя · Коши · β=15.1](layers_1/cauchy/beta_15p1/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Коши · β=15.2

![Фаза 1 · 1 скрыт. слоя · Коши · β=15.2](layers_1/cauchy/beta_15p2/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Коши · β=15.3

![Фаза 1 · 1 скрыт. слоя · Коши · β=15.3](layers_1/cauchy/beta_15p3/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Коши · β=15.4

![Фаза 1 · 1 скрыт. слоя · Коши · β=15.4](layers_1/cauchy/beta_15p4/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Коши · β=15.5

![Фаза 1 · 1 скрыт. слоя · Коши · β=15.5](layers_1/cauchy/beta_15p5/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Коши · β=15.6

![Фаза 1 · 1 скрыт. слоя · Коши · β=15.6](layers_1/cauchy/beta_15p6/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Коши · β=15.7

![Фаза 1 · 1 скрыт. слоя · Коши · β=15.7](layers_1/cauchy/beta_15p7/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Коши · β=15.8

![Фаза 1 · 1 скрыт. слоя · Коши · β=15.8](layers_1/cauchy/beta_15p8/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Коши · β=15.9

![Фаза 1 · 1 скрыт. слоя · Коши · β=15.9](layers_1/cauchy/beta_15p9/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Коши · β=16

![Фаза 1 · 1 скрыт. слоя · Коши · β=16](layers_1/cauchy/beta_16/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Коши · β=16.1

![Фаза 1 · 1 скрыт. слоя · Коши · β=16.1](layers_1/cauchy/beta_16p1/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Коши · β=16.2

![Фаза 1 · 1 скрыт. слоя · Коши · β=16.2](layers_1/cauchy/beta_16p2/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Коши · β=16.3

![Фаза 1 · 1 скрыт. слоя · Коши · β=16.3](layers_1/cauchy/beta_16p3/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Коши · β=16.4

![Фаза 1 · 1 скрыт. слоя · Коши · β=16.4](layers_1/cauchy/beta_16p4/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Коши · β=16.5

![Фаза 1 · 1 скрыт. слоя · Коши · β=16.5](layers_1/cauchy/beta_16p5/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Коши · β=16.6

![Фаза 1 · 1 скрыт. слоя · Коши · β=16.6](layers_1/cauchy/beta_16p6/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Коши · β=16.7

![Фаза 1 · 1 скрыт. слоя · Коши · β=16.7](layers_1/cauchy/beta_16p7/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Коши · β=16.8

![Фаза 1 · 1 скрыт. слоя · Коши · β=16.8](layers_1/cauchy/beta_16p8/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Коши · β=16.9

![Фаза 1 · 1 скрыт. слоя · Коши · β=16.9](layers_1/cauchy/beta_16p9/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Коши · β=17

![Фаза 1 · 1 скрыт. слоя · Коши · β=17](layers_1/cauchy/beta_17/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Коши · β=17.1

![Фаза 1 · 1 скрыт. слоя · Коши · β=17.1](layers_1/cauchy/beta_17p1/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Уэлша · β=1.1

![Фаза 1 · 1 скрыт. слоя · Уэлша · β=1.1](layers_1/welsch/beta_1p1/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Уэлша · β=1.2

![Фаза 1 · 1 скрыт. слоя · Уэлша · β=1.2](layers_1/welsch/beta_1p2/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Уэлша · β=1.3

![Фаза 1 · 1 скрыт. слоя · Уэлша · β=1.3](layers_1/welsch/beta_1p3/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Уэлша · β=1.4

![Фаза 1 · 1 скрыт. слоя · Уэлша · β=1.4](layers_1/welsch/beta_1p4/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Уэлша · β=1.5

![Фаза 1 · 1 скрыт. слоя · Уэлша · β=1.5](layers_1/welsch/beta_1p5/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Уэлша · β=1.6

![Фаза 1 · 1 скрыт. слоя · Уэлша · β=1.6](layers_1/welsch/beta_1p6/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Уэлша · β=1.7

![Фаза 1 · 1 скрыт. слоя · Уэлша · β=1.7](layers_1/welsch/beta_1p7/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Уэлша · β=1.8

![Фаза 1 · 1 скрыт. слоя · Уэлша · β=1.8](layers_1/welsch/beta_1p8/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Уэлша · β=1.9

![Фаза 1 · 1 скрыт. слоя · Уэлша · β=1.9](layers_1/welsch/beta_1p9/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Уэлша · β=2

![Фаза 1 · 1 скрыт. слоя · Уэлша · β=2](layers_1/welsch/beta_2/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Уэлша · β=2.1

![Фаза 1 · 1 скрыт. слоя · Уэлша · β=2.1](layers_1/welsch/beta_2p1/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Уэлша · β=2.2

![Фаза 1 · 1 скрыт. слоя · Уэлша · β=2.2](layers_1/welsch/beta_2p2/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Уэлша · β=2.3

![Фаза 1 · 1 скрыт. слоя · Уэлша · β=2.3](layers_1/welsch/beta_2p3/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Уэлша · β=2.4

![Фаза 1 · 1 скрыт. слоя · Уэлша · β=2.4](layers_1/welsch/beta_2p4/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Уэлша · β=2.5

![Фаза 1 · 1 скрыт. слоя · Уэлша · β=2.5](layers_1/welsch/beta_2p5/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Уэлша · β=2.6

![Фаза 1 · 1 скрыт. слоя · Уэлша · β=2.6](layers_1/welsch/beta_2p6/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Уэлша · β=2.7

![Фаза 1 · 1 скрыт. слоя · Уэлша · β=2.7](layers_1/welsch/beta_2p7/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Уэлша · β=2.8

![Фаза 1 · 1 скрыт. слоя · Уэлша · β=2.8](layers_1/welsch/beta_2p8/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Уэлша · β=2.9

![Фаза 1 · 1 скрыт. слоя · Уэлша · β=2.9](layers_1/welsch/beta_2p9/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Уэлша · β=3

![Фаза 1 · 1 скрыт. слоя · Уэлша · β=3](layers_1/welsch/beta_3/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Уэлша · β=3.1

![Фаза 1 · 1 скрыт. слоя · Уэлша · β=3.1](layers_1/welsch/beta_3p1/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Эндрюса · β=5.1

![Фаза 1 · 1 скрыт. слоя · Эндрюса · β=5.1](layers_1/andrews/beta_5p1/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Эндрюса · β=5.2

![Фаза 1 · 1 скрыт. слоя · Эндрюса · β=5.2](layers_1/andrews/beta_5p2/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Эндрюса · β=5.3

![Фаза 1 · 1 скрыт. слоя · Эндрюса · β=5.3](layers_1/andrews/beta_5p3/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Эндрюса · β=5.4

![Фаза 1 · 1 скрыт. слоя · Эндрюса · β=5.4](layers_1/andrews/beta_5p4/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Эндрюса · β=5.5

![Фаза 1 · 1 скрыт. слоя · Эндрюса · β=5.5](layers_1/andrews/beta_5p5/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Эндрюса · β=5.6

![Фаза 1 · 1 скрыт. слоя · Эндрюса · β=5.6](layers_1/andrews/beta_5p6/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Эндрюса · β=5.7

![Фаза 1 · 1 скрыт. слоя · Эндрюса · β=5.7](layers_1/andrews/beta_5p7/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Эндрюса · β=5.8

![Фаза 1 · 1 скрыт. слоя · Эндрюса · β=5.8](layers_1/andrews/beta_5p8/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Эндрюса · β=5.9

![Фаза 1 · 1 скрыт. слоя · Эндрюса · β=5.9](layers_1/andrews/beta_5p9/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Эндрюса · β=6

![Фаза 1 · 1 скрыт. слоя · Эндрюса · β=6](layers_1/andrews/beta_6/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Эндрюса · β=6.1

![Фаза 1 · 1 скрыт. слоя · Эндрюса · β=6.1](layers_1/andrews/beta_6p1/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Эндрюса · β=6.2

![Фаза 1 · 1 скрыт. слоя · Эндрюса · β=6.2](layers_1/andrews/beta_6p2/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Эндрюса · β=6.3

![Фаза 1 · 1 скрыт. слоя · Эндрюса · β=6.3](layers_1/andrews/beta_6p3/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Эндрюса · β=6.4

![Фаза 1 · 1 скрыт. слоя · Эндрюса · β=6.4](layers_1/andrews/beta_6p4/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Эндрюса · β=6.5

![Фаза 1 · 1 скрыт. слоя · Эндрюса · β=6.5](layers_1/andrews/beta_6p5/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Эндрюса · β=6.6

![Фаза 1 · 1 скрыт. слоя · Эндрюса · β=6.6](layers_1/andrews/beta_6p6/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Эндрюса · β=6.7

![Фаза 1 · 1 скрыт. слоя · Эндрюса · β=6.7](layers_1/andrews/beta_6p7/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Эндрюса · β=6.8

![Фаза 1 · 1 скрыт. слоя · Эндрюса · β=6.8](layers_1/andrews/beta_6p8/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Эндрюса · β=6.9

![Фаза 1 · 1 скрыт. слоя · Эндрюса · β=6.9](layers_1/andrews/beta_6p9/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Эндрюса · β=7

![Фаза 1 · 1 скрыт. слоя · Эндрюса · β=7](layers_1/andrews/beta_7/phase_1/learning_curves.png)

#### Фаза 1 · 1 скрыт. слоя · Эндрюса · β=7.1

![Фаза 1 · 1 скрыт. слоя · Эндрюса · β=7.1](layers_1/andrews/beta_7p1/phase_1/learning_curves.png)

