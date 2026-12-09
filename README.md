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
│   ├── .gitkeep
│   └── *.pt / *.pth / *.ckpt / *.jit / *.torchscript
├── src/thermal_audit/
│   ├── __init__.py
│   ├── config.py
│   ├── weight_registry.py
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
│   │   ├── supervised_late_arch.py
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
    ├── test_api.py
    └── test_weights.py
```

## Заміна моделі

API, use case і формування звітів спілкуються з детектором через `BaseDetector.predict(rgb_bytes, ir_bytes, sample_id)`, який повертає спільний `AnalysisResult`. У стандартному режимі `MODEL_TYPE=auto` фабрика визначає формат вибраного checkpoint: TorchScript і готова PyTorch-модель запускаються через універсальний адаптер, PatchCore-банк розпізнається за його метаданими. `MODEL_TYPE=supervised_pt` та `MODEL_TYPE=patchcore` лишаються для примусового вибору стратегії.

Усі файли моделей зберігайте в окремій теці `weights/` (вона виключена з Git). `GET /weights` повертає їхні ID. У Swagger скопіюйте ID з цього списку в поле `weight_id` запиту `/analyze/json`, `/report/markdown` або `/report/pdf`. Список оновлюється з теки автоматично; підтеки теж скануються. У відповіді JSON є `weight_id`, а Markdown/PDF містять його у заголовку `X-Weights-ID`.

Детектор завантажує TorchScript-моделі, повні збережені `torch.nn.Module` та supervised late-fusion checkpoint із наданого тренувального коду. Архітектуру відтворено за тренувальною реалізацією, а checkpoint завантажується зі строгим зіставленням усіх параметрів — числові ваги не змінюються й повторне тренування не потрібне. Для моделей із різними інтерфейсами він пробує RGB+IR разом, окремі RGB/IR або кожне зображення окремо; карти сегментації й класифікаційні виходи приводяться до спільного формату. Інші `state_dict` потребують відповідного коду архітектури та preprocessing: один універсальний спосіб запуску довільних ваг технічно неможливий.

Надані supervised late-fusion ваги можна перетворити на один самодостатній TorchScript-файл, який потім так само з’явиться у `GET /weights`:

```bash
python -m thermal_audit.detectors.supervised_late_arch \
  weights/supervised_late_seed46_c81349a21c73b56b.pt \
  weights/supervised_late_torchscript.pt
```

Після експорту обирайте у Swagger ID з суфіксом `torchscript.pt`; код архітектури вже буде вбудований у файл. Для початкового `.pt` API під’єднує архітектуру з пакета.

PatchCore checkpoint має містити `version=2` та окремі банки `rgb`/`ir`; у режимі `auto` він визначається автоматично.

API доступний за `GET /health`, `POST /analyze/json`, `POST /report/markdown` та `POST /report/pdf`. Запити завантажують файли як `rgb_file` та `ir_file`; `sample_id` є необов'язковим полем форми.

## Локальний запуск та розробка

1. Створіть середовище та встановіть пакет:

   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # Linux/macOS: source .venv/bin/activate
   pip install -e ".[dev]"
   ```

2. Скопіюйте `.env.example` у `.env`, покладіть файли моделей до `weights/` і за потреби налаштуйте ключі AI. Якщо API-ключів немає, звіт автоматично створюється локальним детермінованим генератором.

3. Запустіть API та тести:

   ```bash
   uvicorn thermal_audit.api.app:app --app-dir src --reload
   pytest
   ```

   Тести API використовують синтетичні RGB/IR зображення й mock-модель, без реальних ваг. Тест повного `.pt` checkpoint тимчасово створює фіктивну PyTorch-модель.

## Деплой у Google Colab

Вставте клітинку нижче в чистий Colab runtime. Вона клонує репозиторій, встановить проєкт, попросить завантажити вагу, якщо папка порожня, і запустить API та Cloudflare quick tunnel:

```python
import os
import subprocess

repo = "/content/DroneRgbIr"
if os.path.isdir(os.path.join(repo, ".git")):
    subprocess.run(["git", "-C", repo, "fetch", "origin", "main"], check=True)
    subprocess.run(["git", "-C", repo, "reset", "--hard", "origin/main"], check=True)
else:
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/PiterTimch/DroneRgbIr.git", repo], check=True)
%cd /content/DroneRgbIr
!pip install -e .

# Secrets треба прочитати в kernel ноутбука й передати дочірньому процесу.
from google.colab import userdata
for name in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "DEEPSEEK_API_KEY"):
    try:
        value = userdata.get(name)
        if value:
            os.environ[name] = value.strip()
            print(f"{name}: передано")
        else:
            print(f"{name}: порожній")
    except Exception as exc:
        print(f"{name}: не прочитано ({type(exc).__name__})")

from pathlib import Path
weight_dir = Path("weights")
weight_dir.mkdir(exist_ok=True)
if not any(p.suffix.lower() in {".pt", ".pth", ".ckpt", ".jit", ".torchscript"} for p in weight_dir.iterdir() if p.is_file()):
    from google.colab import files
    for name, data in files.upload().items():
        target = weight_dir / Path(name).name
        target.write_bytes(data)

!python colab_entrypoint.py
```

Після старту відкрийте надруковану адресу `/docs`, викличте `GET /weights`, скопіюйте ID потрібної моделі та вкажіть його у `weight_id` запиту аналізу або звіту. Якщо потрібні AI-звіти, збережіть ключі в Colab Secrets: `GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY` або `DEEPSEEK_API_KEY`. Без ключів працює локальний fallback.

## Примітки до прототипу

IR інтенсивність нормується у діапазон 0–1 і сама по собі не є температурою. RGB та IR опрацьовуються незалежно, без реєстрації/суміщення кадрів. Модель з двома виходами може повертати словник `amap_ir`/`amap_rgb` або пару тензорів у цьому порядку.
