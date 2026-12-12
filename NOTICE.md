# Источники и лицензии

Данные `data/anon_processed_df_parquet`, словарь признаков и `data/LICENSE.pdf` взяты из [Zenodo 5085146](https://zenodo.org/records/5085146). Лицензия данных — **CC BY-NC 4.0**. Реальные исходные сигналы Fitbit в этот набор не входят.

В `vendor/PSYCHE-D` сохранены исходники и лицензия авторов: **Mariko Makhmutova, Raghu Kainkaryam, Marta Ferreira, Jae Min, Martin Jaggi, Ieuan Clay**. Репозиторий: https://github.com/evidation-opensource/PSYCHE-D, коммит `444d3a6594988c6730a1cb5d24f2bdb8d1a971ba`. Их код и производные части сохраняют условия **CC BY-NC 4.0** и атрибуцию.

Публикация: Makhmutova et al. *Predicting Changes in Depression Severity Using the PSYCHE-D (Prediction of Severity Change-Depression) Model Involving Person-Generated Health Data: Longitudinal Case-Control Observational Study.* JMIR mHealth and uHealth, 2022;10(3):e34148. DOI: https://doi.org/10.2196/34148.

Адаптация для этого проекта: заменены классификаторы на MLP; добавлены validation, требуемые потери и их взвешивание, обе архитектуры, предобработка, сохранение/повторный запуск и тесты. Авторские результаты не приписываются новой реализации.

PDF диссертации и практики в `docs/` — предоставленные пользователем исследовательские материалы, не объявленные частью лицензии PSYCHE-D. Разрешение на их публичное распространение здесь не утверждается. Репозиторий создан локально, без публикации.
