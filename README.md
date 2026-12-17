# MLOps Project: Предсказание цены жилья (Airbnb)

## Описание задачи
Проект предсказывает стоимость аренды жилья (поле `price`) на основе данных из S3 (Yandex Cloud). 
Реализован полный пайплайн: от чтения данных и обучения модели (sklearn Pipeline) до упаковки в Docker-контейнеры.

## Структура проекта
* `notebooks/` — Jupyter ноутбуки с исследованием и обучением.
* `src/train.py` — скрипт для обучения модели (используется в Docker Batch).
* `src/app.py` — FastAPI приложение для инференса (API).
* `Dockerfile.train` — Dockerfile для обучения модели.
* `Dockerfile.api` — Dockerfile для запуска API.
* `compose.yaml` — конфигурация Docker Compose для запуска обоих сервисов.
* `requirements.txt` — зависимости проекта.

## Настройка окружения
Перед запуском создайте файл `.env` в корне проекта и заполните следующие переменные:
```env
access_key
secret_key
S3_BUCKET
S3_KEY


## ДЗ2: MLflow, тесты, CI и Streamlit

### MLflow

Эксперименты по обучению Pipeline с разными гиперпараметрами запускаются в `03_mlflow.py` / `03_mlflow.ipynb`.

Команда запуска:

```bash
python 03_mlflow.py
