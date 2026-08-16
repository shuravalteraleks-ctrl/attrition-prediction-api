# Attrition Prediction API

Минимальный FastAPI-бэкенд, оборачивающий `sklearn.Pipeline` (StandardScaler + OneHotEncoder +
LogisticRegression) из `model_attrition.ipynb` в HTTP API. Один эндпоинт: `POST /predict`.

## Если у тебя уже есть свой обученный файл модели

Просто положи его в `app/model/attrition_model.joblib`, заменив тот, что здесь. Всё остальное
трогать не нужно — `model_service.py` грузит файл по этому пути и просто вызывает
`pipeline.predict_proba(df)`, ожидая на входе те же 30 колонок (сырые значения, без ручного
one-hot — препроцессинг уже зашит внутрь пайплайна).

Если у твоей модели другой набор признаков — поправь `schemas.py` (список полей и их
Literal-значения для категориальных) и `FEATURE_ORDER` в `model_service.py`.

## Запуск локально

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# если своего .joblib ещё нет — можно сгенерировать тестовый, воспроизводящий ноутбук:
python3 train_model.py

uvicorn app.main:app --reload --port 8000
```

Проверка:

```bash
curl http://127.0.0.1:8000/health

curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @example_request.json
```

Открытая документация со схемой запроса/ответа: `http://127.0.0.1:8000/docs`.

## Контракт API

**POST /predict** — тело запроса: 30 полей сотрудника (см. `app/schemas.py::EmployeeFeatures`
и `example_request.json`).

Успех (200):
```json
{"probability": 0.9538, "risk_level": "high"}
```

Ошибка валидации (400) — например, возраст вне диапазона:
```json
{"error": "validation_error", "message": "Input should be greater than or equal to 18", "field": "Age"}
```

Ошибка на стороне модели/сервера (500):
```json
{"error": "server_error", "message": "prediction failed"}
```

`risk_level` считается по вероятности: `< 0.3` → low, `0.3–0.6` → medium, `> 0.6` → high.
Пороги в `app/model_service.py::ModelService.risk_level` — поправь под свою задачу, если нужно.

## Деплой

Любой сервис, который умеет запускать `uvicorn app.main:app` (Render, Railway, Fly.io и т.п.):
build command — `pip install -r requirements.txt`, start command —
`uvicorn app.main:app --host 0.0.0.0 --port $PORT`.
