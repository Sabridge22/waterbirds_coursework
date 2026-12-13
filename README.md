# Waterbirds Coursework

Курсовая работа по ИИ: исследование устойчивости классификатора к ложным связям с фоном на датасете **Waterbirds** (WILDS).

## Реализовано

- Сравнение трёх методов обучения: **ERM**, **Balanced Sampling**, **Group DRO**
- Подбор `weight decay` из `{1e-5, 1e-3, 1e-1}`
- Проверка на 3 seed'ах (0, 1, 2)
- Сравнение регуляризаторов на лучшем методе: Early Stopping, Dropout, Gaussian Noise, Augmentation, Ensemble
- Оценка `worst-group accuracy`, `average accuracy`, `acc_wg` (WILDS)
- Анализ критерия выбора финальной модели (`val_worst` vs `val_avg`)
- Графики, таблицы (CSV + Excel), примеры ошибок

## Датасет

нужно скачать вручную, датасет используется локально

распаковать, чтобы было вот так:
```bash
data/waterbirds_v1.0/
├── metadata.csv
└── 001.Black_footed_Albatross/
└── ...
```

## Установка библиотек

```bash
pip install -r requirements.txt
```

## Запуск

python waterbirds_coursework.py

## Результаты

figures/ — 7 графиков (кривые, диаграммы, примеры ошибок)

01_grid.csv — подбор weight decay

02_core_summary.csv — сравнение методов

03_regularization.csv — сравнение регуляризаторов

04_group_counts.csv 

05_group_accuracies.csv

06_history.csv

results.xlsx — все таблицы в одном файле

waterbirds_results.zip — архив со всем