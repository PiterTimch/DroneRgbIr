# Thermal Audit Service (RGB + IR)

Модульний сервіс аналізує пару RGB та IR зображень, повертає карти аномалій і зони, панель порівняння, JSON-метрики та звіти Markdown/PDF. Код перенесено з Colab-прототипу `source.txt`: збережено порівняння двох модальностей, відсоток площі зон, поріг мінімальної зони, ІЧ-контраст, нормовані статистики поля та український резервний звіт.

## Структура

```text
thermal_audit_service/
├── pyproject.toml
├── requirements.txt
├── .env.example
├── README.md
├── colab_entrypoint.py
├── weights/
│   └── .gitkeep
├── src/thermal_audit/
│   ├── __init__.py
│   ├── config.py
│   ├── domain/
│   │   ├── __init__.py
│   │   ├── models.py
│   │   └── interfaces.py
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   └── image_loader.py
│   ├── detectors/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── supervised_pt.py
│   │   ├── patchcore.py
│   │   └── factory.py
│   ├── visualization/
│   │   ├── __init__.py
│   │   └── panel_renderer.py
│   ├── reporting/
│   │   ├── __init__.py
│   │   ├── llm_chain.py
│   │   ├── fallback.py
│   │   ├── service.py
│   │   └── pdf_renderer.py
│   ├── services/
│   │   ├── __init__.py
│   │   └── audit_service.py
│   └── api/
│       ├── __init__.py
│       ├── dependencies.py
│       ├── routes.py
│       └── app.py
└── tests/
    ├── conftest.py
    ├── test_detectors.py
    ├── test_reporting.py
    └── test_api.py
```

## Заміна моделі

API, use case і формування звітів спілкуються з детектором через `BaseDetector.predict(rgb_bytes, ir_bytes, sample_id)`, який повертає спільний `AnalysisResult`. Вибір робиться параметром `MODEL_TYPE` у `.env`; `DetectorFactory` створює `SupervisedPtDetector` (типово, ваги `weights/supervised.pt`) або `PatchCoreDetector` (окремий checkpoint пам'яті `weights/patchcore_wrn50_v2.pt`). Для переходу між ними достатньо змінити значення `MODEL_TYPE`, маршрути й сервіси змінювати не потрібно.

`supervised_weights_path` типово вказує на доданий у корінь `supervised_late_seed46_c81349a21c73b56b.pt`. Файл містить два state dict гілок supervised late-fusion і метадані навчання, але не містить готових `nn.Module` чи вихідного коду архітектури. Детектор розпізнає цей формат та видає пояснення замість помилки про відсутні ваги. Для реального інференсу потрібен клас мережі з тренувального проєкту: state dict сам по собі не задає forward-pass. Готовий `torch.nn.Module` або checkpoint із моделлю під ключем `model` завантажується напряму. PatchCore використовує незалежні RGB/IR банки версії 2 і калібровані пороги; побудова банку лишається окремим етапом, а вхід API завжди лише два зображення.

API доступний за `GET /health`, `POST /analyze/json`, `POST /report/markdown` та `POST /report/pdf`. Запити завантажують файли як `rgb_file` та `ir_file`; `sample_id` є необов'язковим полем форми.

## Локальний запуск та розробка

1. Створіть середовище та встановіть пакет:

   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # Linux/macOS: source .venv/bin/activate
   pip install -e ".[dev]"
   ```

2. Скопіюйте `.env.example` у `.env`, покладіть ваги `supervised.pt` до `weights/` і за потреби налаштуйте ключі AI. Якщо API-ключів немає, звіт автоматично створюється локальним детермінованим генератором.

3. Запустіть API та тести:

   ```bash
   uvicorn thermal_audit.api.app:app --app-dir src --reload
   pytest
   ```

   Тести API використовують синтетичні RGB/IR зображення й mock-модель, без реальних ваг. Тест повного `.pt` checkpoint тимчасово створює фіктивну PyTorch-модель.

## Деплой у Google Colab

Скопіюйте директорію проєкту у Colab або клонуйте репозиторій. Потім виконайте:

```bash
pip install -e .
python colab_entrypoint.py
```

Покладіть ваги у `weights/`, за потреби задайте `MODEL_TYPE` та збережіть API-ключі у Colab Secrets з назвами `GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY` або `DEEPSEEK_API_KEY`. Entrypoint читає ці секрети, запускає Uvicorn та використовує встановлений `cloudflared`, якщо він доступний, для quick tunnel. `/docs` відкриває Swagger UI.

## Примітки до прототипу

IR інтенсивність нормується у діапазон 0–1 і сама по собі не є температурою. RGB та IR опрацьовуються незалежно, без реєстрації/суміщення кадрів. Detector supervised зараз інтерпретує один вихід карти як карту для обох модальностей; якщо ваш чекпоінт має окремі голови RGB та IR, контракт виходу слід під'єднати у `_forward` відповідно до формату цієї моделі.
