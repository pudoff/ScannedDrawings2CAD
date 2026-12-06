# V36 в Linux-контейнерах

Это отдельный комплект V36/C12 для `linux/amd64`, CPython 3.14.6 и PostgreSQL 18.6. Windows-пакет `unified-runtime/2.0` и его численный SHA не меняются. Linux получает собственные контракт `unified-cad/2.0-linux.1`, runtime `unified-runtime/2.0-linux.1`, индекс и численный SHA. Результаты Windows/M6 не объявляются доказательством качества Linux.

**Техническая приёмка 06.12.2026 пройдена:** четыре документа / пять страниц, браузер, NanoCAD, согласованное backup/restore и restart. M7 закрыт в согласованном пользователем составе: 18/18 обязательных сценариев, CAD-приёмка по NanoCAD; TrueView исключён как обязательное требование. [Финальное решение](M7_FINAL_ACCEPTANCE.md). [Квитанция Linux](M7_LINUX_RECEIPT.json).

Статус конечной приёмки и точные идентификаторы фиксируются в [итогах M7/M8](unified-cad-m7-m8-results-2026-12-05.md). Обычные `Dockerfile` / `compose.yaml` остаются прежним Web V32. Для нового сервиса используется **`compose.unified-v36.yaml`** с отдельными БД и хранилищем.

## Установка из готовых образов

В локальном ScannedDrawings2CAD комплекты находятся в `release-assets/` (каталог исключён из Git). Для другого компьютера передайте эти два архива отдельно от Git checkout:

- `ScannedDrawings2CAD-V36-Linux-20261206.tar` — приложение и все библиотеки/ONNX. SHA-256: `0745b704a2420567dcba3dac1ef10112bcfc5da71c011ef57084005263056cfe`.
- `PostgreSQL-18.6-Linux-20261206.tar` — проверенный образ PostgreSQL 18.6; SHA приведён в `M7_LINUX_RECEIPT.json`.

```powershell
docker load --input release-assets/ScannedDrawings2CAD-V36-Linux-20261206.tar
docker load --input release-assets/PostgreSQL-18.6-Linux-20261206.tar
```

После загрузки подключите шрифт и выполните команды проверки/запуска ниже. Для этого пути Python на хосте, `.venv`, исследовательский каталог и повторная загрузка пакетов не требуются. Нужен Docker с Linux Engine. Если архивов у коллеги нет после `git clone`, это ожидаемо: получите их у сопровождающего либо соберите образ из исходников следующим способом.

## Подготовка из Git

Нужны Docker с Linux Engine, Python 3.14 для подготовки контекста и архив `runtime-win-cp314-v31-20261125.zip`. Из архива извлекаются **только три ONNX-модели**, с проверкой SHA; Windows DLL и PostgreSQL в Linux не копируются. Архив предоставляется отдельно от Git, SHA:

`7e9e1027a3698986f67117714a6960f7bc81d78dcf7a8e48fde1f9cee9adb938`.

В корне ScannedDrawings2CAD, PowerShell:

```powershell
py -3.14 docker/build_unified_linux_context_v1.py --source . --runtime-archive "$env:USERPROFILE\Downloads\runtime-win-cp314-v31-20261125.zip" --output .unified-linux-build/v36
docker build -f docker/Dockerfile.unified-linux-deps -t cad-v36-linux-deps:local .unified-linux-build/v36
docker build --build-arg DEPENDENCY_IMAGE=cad-v36-linux-deps:local -t cad-v36-m7-linux:20261205 .unified-linux-build/v36
```

Первый Python-скрипт запускает штатный сборщик закреплённых исходников, проверяет индекс выбранного Windows V36/C12, создаёт контекст без сторонних исследований и проверяет модели. Существующий каталог результата не удаляется и не перезаписывается; для повторной подготовки укажите новый `--output`. Чистая установка зависимостей использует все **51** точные версии из `requirements.runtime.lock` и `pip check`. Если уже есть проверенный Linux-образ с тем же полным набором версий, его можно явно передать как `DEPENDENCY_IMAGE` для использования кэша. Новая сборка проверяет версии и создаёт собственный полный файловый индекс независимо от этого кэша.

На Linux-хосте используйте `python3` вместо `py -3.14`; остальные команды подготовки те же. Python-окружение `.venv` Windows для этого не нужно.

## Шрифт и запуск

Один внешний ресурс — закреплённый `cambria.ttc`, SHA:

`84e70ccc1664482f4a960442c7a166c91a1b2cf98ff88c33cb73f79403f66d7b`.

Файл подключается **только для чтения** и в образ не включается. На этом Windows-компьютере он находится в `C:\Windows\Fonts\cambria.ttc`. На Linux-хосте задайте абсолютный путь к такому же файлу:

```bash
export CAD_FONT_FILE=/absolute/path/to/cambria.ttc
```

В PowerShell при другом расположении: `$env:CAD_FONT_FILE='D:\Fonts\cambria.ttc'`. Подмена шрифта другим файлом отклоняется. Ezdxf получает явную регистрацию закреплённого шрифта; системный поиск запасной гарнитуры не используется для `CAD_TEXT_DRAFT`.

```powershell
# Полная проверка файлов, библиотек, моделей, шрифта и импортов без запуска БД/Web.
docker compose -f compose.unified-v36.yaml run --rm --no-deps web check

# Отдельные БД, Web, worker и trainer.
docker compose -f compose.unified-v36.yaml up -d
docker compose -f compose.unified-v36.yaml ps
docker compose -f compose.unified-v36.yaml logs --tail 60 web worker
```

Открыть **http://127.0.0.1:8136**, выбрать «CAD · актуальный объединённый». Порт доступен только на localhost; прокси-заголовки не доверяются. Порт можно изменить переменной `CAD_UNIFIED_HTTP_PORT`. Фоновый тренер сохраняет прежний порог 64 пригодных уникальных документов и отдельную валидацию; тестирование поставки не включает обучение ради проверки.

Остановка с сохранением документов:

```powershell
docker compose -f compose.unified-v36.yaml stop
```

Не используйте `down -v` для обычной остановки. Новый проект Compose использует собственные volumes; данные прежнего Linux/Windows-сервиса автоматически в него не переносятся. Возврат к прежнему приложению выполняется с согласованной копией БД и файлового хранилища, а не подключением старого worker к новой очереди.

## Отличия платформы

- Сохранены CV/OCR/CAD-алгоритмы выбранного C12 и выключенные дополнения M6.
- Учитывается регистр имён ONNX в Linux; байты моделей и их SHA сохранены.
- Все изолированные численные процессы загружают собственный Linux-контракт. Чистый renderer не активирует численные адаптеры.
- Поле ширины TEXT DXF group 41 приводится в контрольном снимке к Double. Это устраняет ложное различие `1.0`/`1` после чтения DXF. Значение `1.0000000001` остаётся отличным от `1.0`; геометрический допуск не расширялся, проверка сохранности не отключалась.
- Поддержка Linux и нативных типов не означает исправление всех ролей, дуг, осей, размеров и тонкого текста. Эти ограничения остаются в этапе 3.
