# 🔥 Виртуальный датчик для контроля процесса обжига в печи

**Лабораторная работа №2**  
Выполнил: Гимазетдинов Дмитрий Русланович | Группа: M80-209CB-24

---

## 📋 Описание задачи

Построение end-to-end ML-пайплайна **виртуального датчика** — модели, которая в реальном времени прогнозирует концентрацию целевого продукта на основе минутной телеметрии печи обжига, заменяя нерегулярные лабораторные замеры с задержкой 10–15 минут.

---

## 📁 Структура проекта

```
предективка_лр_2/
├── data/
│   ├── data_train.csv          # Минутная телеметрия (8 месяцев, 16 каналов)
│   ├── data_test_small.csv     # Тестовая телеметрия
│   ├── target_train.csv        # Лабораторные замеры (train)
│   └── target_test_small.csv   # Лабораторные замеры (test)
├── models/                     # Сохранённые модели (создаётся автоматически)
│   ├── ridge_pipeline.pkl
│   ├── lgbm_model.pkl
│   ├── lasso_window_pipeline.pkl
│   ├── feature_config.pkl
│   └── imputer_final.pkl
├── OUTS/                       # Графики и артефакты (создаётся автоматически)
│   ├── telemetry_trends.png
│   ├── missing_and_boxplots.png
│   ├── target_analysis.png
│   ├── correlations.png
│   └── winsor_bounds.csv
├── main.ipynb                  # Основной ноутбук с полным пайплайном
├── requirements.txt
└── README.md
```

---

## ⚙️ Установка и запуск

### 1. Клонировать репозиторий

```bash
git clone <url-репозитория>
cd предективка_лр_2
```

### 2. Создать виртуальное окружение

```bash
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows
```

### 3. Установить зависимости

```bash
pip install -r requirements.txt
```

### 4. Разместить данные

Положить файлы в папку `data/`:
```
data/data_train.csv
data/data_test_small.csv
data/target_train.csv
data/target_test_small.csv
```

> ⚠️ Колонка с датой в файлах телеметрии — `datetime`, в файлах target — `Дата`.

### 5. Запустить ноутбук

```bash
jupyter notebook main.ipynb
# или
jupyter lab main.ipynb
```

Выполнить все ячейки: **Kernel → Restart & Run All**

---

## 🔄 Описание пайплайна

### Раздел 1.1 — EDA
- Загрузка и валидация данных
- Визуализация трендов 16 каналов телеметрии
- Анализ пропусков (heatmap, процент по каналам)
- Анализ распределения и частоты лабораторных замеров
- **Синхронизация** телеметрии и замеров через `merge_asof` с учётом задержки `LAB_DELAY_MINUTES = 12` мин
- Spearman-корреляции при лагах 0, 5, 10, 15, 30 мин

### Раздел 1.2 — Feature Engineering
| Тип признака | Описание |
|---|---|
| Лаговые | Значения каналов за 1, 3, 5, 10, 15, 20, 30, 45, 60, 90, 120 мин до замера |
| Скользящие статистики | mean, std, min, max по окнам 5, 10, 15, 30, 60, 120 мин |
| Производные | diff1, diff2, rate-of-change за 5 мин |
| Межканальные | Разности между соседними каналами |
| Временны́е | hour, dayofweek + sin/cos кодирование цикличности |
| Авторегрессионные | Предыдущие лабораторные замеры (target_lag1, target_lag2, target_diff) |

Отбор признаков: **VarianceThreshold → Mutual Information → топ-60**.

### Раздел 1.3 — Модели

| Модель | Описание |
|---|---|
| **Ridge Regression** | Baseline с L2-регуляризацией, RidgeCV + TimeSeriesSplit |
| **LightGBM** | Основная модель, GridSearchCV + early stopping |
| **Lasso-Window** | Скользящее окно (3 шага) + LassoCV, аналог ARIMAX |

Разбивка: **временно́й сплит** — последние 20% train как валидация.

### Раздел 1.4 — Оценка качества
- Метрики: MAE, RMSE, MAPE%, **WAPE%**, **DirAcc%**
- Анализ остатков: нормальность (Shapiro-Wilk), автокорреляция (Ljung-Box, ACF/PACF), гетероскедастичность (Breusch-Pagan)
- SHAP values + Permutation Importance
- AIC/BIC для Ridge

---

## 📊 Интерпретация результатов

### Таблица метрик (test)

После выполнения ноутбука в разделе **1.4** отображается итоговая таблица:

| Метрика | Что означает | Хорошее значение |
|---|---|---|
| **MAE** | Средняя абсолютная ошибка в единицах target | Чем меньше — тем лучше |
| **RMSE** | Штрафует крупные выбросы сильнее MAE | Чем меньше — тем лучше |
| **MAPE%** | Относительная ошибка в % | < 15% — хорошо |
| **WAPE%** | Взвешенная относительная ошибка (устойчива к нулям) | < 15% — хорошо |
| **DirAcc%** | Доля верно предсказанных направлений (рост/падение) | > 50% — лучше случайного |

### SHAP-анализ

- **Длинные скользящие средние** (`rmean60`, `rmean120`) с высоким SHAP → тепловая инерция печи доминирует
- **Лаговые признаки** 10–30 мин → транспортное запаздывание материала
- **std-признаки** (`rstd15`) → нестабильность режима = риск отклонения качества
- **target_lag1** → авторегрессионный эффект: предыдущий замер предсказывает следующий

### Анализ остатков

| Тест | Результат | Интерпретация |
|---|---|---|
| Shapiro-Wilk p > 0.05 | ✅ Нормальные остатки | Доверительные интервалы корректны |
| Shapiro-Wilk p < 0.05 | ⚠️ Не нормальные | Использовать бутстреп для интервалов |
| Ljung-Box p < 0.05 | ⚠️ Автокорреляция остатков | Модель не учла часть временно́й динамики |
| Breusch-Pagan p < 0.05 | ⚠️ Гетероскедастичность | Ошибка больше при высоких значениях target |

### Выбор модели для продакшна

```
LightGBM — лучшее качество (RMSE, WAPE)
Ridge    — если нужна максимальная интерпретируемость
Lasso-W  — если важна явная временна́я последовательность
```

---

## 🚀 Инференс на новых данных

```python
import joblib
import pandas as pd

# Загрузка артефактов
ridge_pipe   = joblib.load('models/ridge_pipeline.pkl')
lgbm_model   = joblib.load('models/lgbm_model.pkl')
config       = joblib.load('models/feature_config.pkl')
imputer      = joblib.load('models/imputer_final.pkl')

FINAL_FEATURES = config['final_features']

# X_new — DataFrame с признаками (после build_features)
X_new_imputed = imputer.transform(X_new[FINAL_FEATURES])

pred_ridge = ridge_pipe.predict(X_new_imputed)
pred_lgbm  = lgbm_model.predict(X_new_imputed)
```

---

## ⚠️ Важные замечания

1. **Временно́й порядок** данных критичен — никогда не перемешивать строки перед обучением
2. **Winsorization** на тестовых данных применяется с границами из train (`OUTS/winsor_bounds.csv`)
3. Параметр `LAB_DELAY_MINUTES = 12` — среднее значение задержки; при изменении технологического процесса требует пересмотра
4. Модели обучены на данных **март–октябрь 2019**; при значительном дрейфе режима печи требуется дообучение

---

## 📦 Зависимости

Полный список в `requirements.txt`. Ключевые пакеты:

```
numpy
pandas
matplotlib
seaborn
scikit-learn
lightgbm
shap
statsmodels
scipy
joblib
jupyter
```