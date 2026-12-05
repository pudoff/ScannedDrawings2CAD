# Актуальный объединённый Web V36

Выбранный по итогам M6 численный профиль — **C12**, контракт `unified-cad/2.0`, runtime `unified-runtime/2.0`. Сервис включает исправленный редактор, просмотр DXF, очередь, историю, ZIP со шрифтами и регистрацию обучающих пар. Дополнительное соединение ARC и восстановители размеров из M6 отключены из-за регрессии/отсутствия подтверждённого прироста.

## Из клонированного Git-репозитория

См. [QUICKSTART](QUICKSTART.md). Установите CPython 3.14.6 AMD64 и получите закреплённый runtime ZIP. Из корня репозитория:

```powershell
py -3.14 run_unified.py --install --runtime-archive "$env:USERPROFILE\Downloads\runtime-win-cp314-v31-20261125.zip"
py -3.14 run_unified.py --check
py -3.14 run_unified.py --open
```

Скрипт собирает самостоятельный пакет в `.unified-service/v36-c12`, создаёт там `.venv` и устанавливает зависимости. Исследовательский checkout непосредственно как runtime не используется. Для остановки: `py -3.14 run_unified.py --stop`.

## Из готового самостоятельного пакета

```powershell
py -3.14 setup_unified_runtime.py --runtime-archive 'D:\Downloads\runtime-win-cp314-v31-20261125.zip'
.\.venv\Scripts\python.exe scripts\start_profiles_v36.py --check
.\.venv\Scripts\python.exe scripts\start_profiles_v36.py --open
```

Сайт **http://127.0.0.1:8000**, PostgreSQL — **55445**. Для другой установки выберите свободные `--port 8001 --db-port 55446`. Терминал запуска должен оставаться открытым. Остановка из этого же пакета: `.\.venv\Scripts\python.exe scripts\start_profiles_v36.py --stop`.

## Проверка версии и работа

`/v1/service-runtime` должен показывать `service_version: V36`, `runtime_version: unified-runtime/2.0`, `profile: native_cad_unified_draft`, численный SHA `b5e9f2402f0209022dbc95fcf31b2ff39a422b1d7899e18030a0ca6fc2add561`. Runtime index SHA сверяется с `unified-runtime-distribution.json`. `quality_admitted: false` означает сохранённые ограничения качества распознавания.

В Web выбирается **«CAD · актуальный объединённый»**. Загрузите PNG/JPEG/PDF, дождитесь результата. Режим DXF показывает сформированный файл. Редактор сохраняет отдельную ревизию; автоматический DXF сохраняется. ZIP содержит исправленный DXF и шрифты. Только явные назначения ролей и проверка листа дают соответствующие обучающие метки; изменение текста само по себе не подтверждает весь лист.

Старые результаты читаются с исходной версией. Не переносите только каталог PostgreSQL: нужны согласованные dump и storage. [Установка](docs/M7_WINDOWS_INSTALL.md), [данные и возврат](docs/M7_DOCKER_AND_ROLLBACK.md).
