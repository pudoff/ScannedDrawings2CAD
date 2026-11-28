# Запуск на Windows без Docker

Это альтернативный способ для Windows x64. Рекомендуемый запуск всего сервиса через Docker, без локального Python и `.venv`, описан в [QUICKSTART.md](QUICKSTART.md).

Платформа нативной поставки — **Windows x64, CPython 3.14**. Web V32 включает редактор DXF. Профиль по умолчанию — **«CAD · целые объекты и рамка (эксперимент)»**. Для обучения на NVIDIA GPU используйте [Docker-конфигурацию CUDA](DOCKER.md#обучение-на-nvidia-gpu).

## 1. Установить Python

Установите Windows x64 CPython 3.14 с [python.org](https://www.python.org/downloads/windows/), включая Python Launcher (`py`). В новом PowerShell проверьте:

```powershell
py -3.14 --version
```

Команды ниже выполняются **из корня клонированного ScannedDrawings2CAD**.

## 2. Получить runtime-архив

После `git clone` каталогов `.venv`, библиотек и PostgreSQL **ещё нет**: это генерируемое окружение и бинарные зависимости, исключённые из Git. Одного `pip install -e .` недостаточно.

Нужен архив **`runtime-win-cp314-v31-20261125.zip`**, соответствующий файлу `runtime-distribution.json` из этой версии репозитория. Он содержит:

- точные сервисные библиотеки, NumPy/OpenCV/ezdxf/RapidOCR/ONNX Runtime и прочие зависимости;
- CV-библиотеки `scikit-image`/SciPy;
- три ONNX-модели PP-OCRv5;
- готовый PostgreSQL runtime, без пользовательской базы данных.

Получите архив у владельца проекта или скачайте вложение из **GitHub → Releases**. Если владелец ещё не приложил архив к Release, в GitHub его нет: передайте владельцу имя архива выше. Не ищите `.venv` в репозитории и не копируйте чужую `.venv`.

## 3. Создать `.venv` и установить комплект

Если архив находится в Downloads:

```powershell
py -3.14 setup_repository.py --runtime-archive "$env:USERPROFILE\Downloads\runtime-win-cp314-v31-20261125.zip"
```

Установщик проверит SHA-256/размер архива и каждого файла, восстановит библиотеки/модели/PostgreSQL, создаст окружение **`.venv`** стандартным модулем `venv`, затем выполнит `--check`. Системные Python-пакеты менять не требуется: конвейер использует закреплённые библиотеки из runtime. Интернет для установки из локального архива не нужен.

Если владелец дал прямую HTTPS-ссылку на нужный архив, вместо `--runtime-archive` можно указать `--runtime-url "https://.../runtime-win-cp314-v31-20261125.zip"`. SHA берётся из репозитория, а не из скачанного файла. Сам архив не запускается как программа.

Эквивалент создания окружения вручную:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe setup_repository.py --runtime-archive "$env:USERPROFILE\Downloads\runtime-win-cp314-v31-20261125.zip"
```

Активация `.venv` через `Activate.ps1` не нужна. Не выполняйте `pip install -r requirements.runtime.lock` поверх каталогов runtime: lock здесь справочный список версий; точные файлы определяет `runtime/compact/index.json`.

## 4. Проверить и запустить

```powershell
# Проверка компонентов, моделей и версий; сервер и БД не запускаются
.\.venv\Scripts\python.exe run_service.py --check

# Web, обработчики конверсии и правок, тренер и локальная БД
.\.venv\Scripts\python.exe run_service.py --open
```

Сервис доступен на **http://127.0.0.1:8000**. Загрузите PNG, JPEG или скан PDF, дождитесь результата и откройте **«Редактировать чертёж»**. Редактор можно открыть на любом сохранённом листе с DXF. После подтверждения скачивается исправленная ревизия. `run_service.py` запускает `scripts/start_clean_demo_v1.py`, который использует текущий компактный runtime.

Остановка — **Ctrl+C** в терминале запуска; дождитесь штатного завершения PostgreSQL. Либо во втором PowerShell:

```powershell
.\.venv\Scripts\python.exe run_service.py --stop
```

При занятых портах:

```powershell
.\.venv\Scripts\python.exe run_service.py --port 8001 --db-port 55446 --open
```

Первый запуск создаёт пустую локальную БД; PostgreSQL может запускаться/восстанавливаться до 300 секунд. Документы сохраняются при остановке. Не запускайте второй экземпляр поверх уже работающего.

## Если запуск не получается

| Сообщение | Действие |
|---|---|
| `py` не найден / Python 3.14 отсутствует | Установите CPython 3.14 x64 и Launcher; откройте новый терминал |
| `.venv\Scripts\python.exe` не найден | Выполните шаг 3; `.venv` создаётся на вашей машине |
| Runtime отсутствует | Получите указанный ZIP и выполните шаг 3; файлы исходного исследовательского проекта не нужны |
| SHA/размер не совпадает | Архив от другой версии или повреждён; получите архив именно для текущего `runtime-distribution.json` |
| `Unexpected runtime file` | Не смешивайте две версии src/scripts/runtime; сохраните документы и используйте чистый checkout этой версии |
| Ошибка `cambria.ttc` | Сборка проверяет установленный CAD-шрифт Cambria по SHA. Windows может содержать другую версию. Сообщите владельцу фактический SHA; не заменяйте шрифт случайным файлом. Совместимость другой версии шрифта должна быть отдельно проверена |
| Ошибка загрузки DLL | Проверьте Windows x64/CPython 3.14 x64; при требовании системного VC++ Runtime установите его с сайта Microsoft, не копируйте случайные DLL |
| PostgreSQL не готов | Смотрите `postgres.log` в каталоге логов; не удаляйте существующую БД для повторной попытки |

Для CAD используется установленный в Windows **Cambria**. Шрифт не включён в архив и не скачивается установщиком. Ожидаемый SHA: `84e70ccc1664482f4a960442c7a166c91a1b2cf98ff88c33cb73f79403f66d7b`. Команда проверки:

```powershell
Get-FileHash "$env:WINDIR\Fonts\cambria.ttc" -Algorithm SHA256
```

Логи: `artifacts/profile-service-clean-v1/logs/`. Документы: `artifacts/profile-service-v1/storage/`. БД: `artifacts/demo-runtime-v1/postgres/data/`. Эти каталоги не публикуются в Git. Проверка на другом ПК и ручная приёмка CAD остаются отдельными этапами; качество распознавания геометрии/текста не стало выше от обновления установщика.
