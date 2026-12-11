# V36 в Linux-контейнерах

Это отдельный комплект V36/C12 для `linux/amd64`, CPython 3.14.6 и PostgreSQL 18.6. Windows-пакет `unified-runtime/2.0` и его численный SHA не меняются. Linux получает собственные контракт `unified-cad/2.0-linux.1`, runtime `unified-runtime/2.0-linux.1`, индекс и численный SHA. Результаты Windows/M6 не объявляются доказательством качества Linux.

**Техническая приёмка 06.12.2026 пройдена:** четыре документа / пять страниц, браузер, NanoCAD, согласованное backup/restore и restart. M7 закрыт в согласованном пользователем составе: 18/18 обязательных сценариев, CAD-приёмка по NanoCAD; TrueView исключён как обязательное требование. [Финальное решение](M7_FINAL_ACCEPTANCE.md). [Квитанция Linux](M7_LINUX_RECEIPT.json).

Статус конечной приёмки и точные идентификаторы фиксируются в [итогах M7/M8](unified-cad-m7-m8-results-2026-12-05.md). Корневой `compose.yaml` запускает Web V32. Для нового сервиса используется **`infra/compose/qualification/compose.unified-v36.yaml`** с отдельными БД и хранилищем.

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

Используйте готовый исходный пакет Web V36 для M7 или соберите его в PowerShell
из коммита `28c6fc5`, который соответствует закреплённому списку файлов.
Из корня текущего репозитория:

```powershell
git worktree add --detach ../ScannedDrawings2CAD-m7 28c6fc5
py -3.14 ../ScannedDrawings2CAD-m7/scripts/build_unified_service_v1.py --output .unified-linux-build/windows-source-compact
$linuxSourceRelease = Get-Content .unified-linux-build/windows-source-compact/unified-runtime-distribution.json -Raw | ConvertFrom-Json
py -3.14 infra/scripts/build/build_unified_linux_context_v1.py --source .unified-linux-build/windows-source-compact --source-index-sha256 $linuxSourceRelease.index_sha256 --runtime-archive "$env:USERPROFILE\Downloads\runtime-win-cp314-v31-20261125.zip" --output .unified-linux-build/compact-v1
docker build -f infra/docker/Dockerfile.unified-linux-deps -t cad-v36-compact-linux-deps:stage4 .unified-linux-build/compact-v1
docker build --build-arg DEPENDENCY_IMAGE=cad-v36-compact-linux-deps:stage4 -t cad-v36-compact-stage4:linux-v1 .unified-linux-build/compact-v1
$env:CAD_UNIFIED_IMAGE = 'cad-v36-compact-stage4:linux-v1'
$env:CAD_UNIFIED_PROJECT = 'scanned-drawings-cad-v36-compact'
```

Штатный сборщик создаёт исходный пакет с проверяемым index SHA. Подготовка контекста принимает именно этот явно переданный SHA, проверяет исходники и модели и закрепляет deployment adapters. У старого M7-пакета без дополнительного профиля остаётся прежний pin по умолчанию. Существующий каталог результата не удаляется и не перезаписывается; для повторной подготовки укажите новый `--output`. Чистая установка зависимостей использует все **51** точные версии из `requirements.runtime.lock` и `pip check`. Проверенный Linux-образ с тем же полным набором версий можно явно передать как `DEPENDENCY_IMAGE` для использования кэша. Новая сборка создаёт собственный полный файловый индекс и отдельные Linux numerical SHA обоих профилей.

Образ `cad-v36-m7-linux:20261205` и прежние архивы M7 сохраняются. Compose по умолчанию использует их; `CAD_UNIFIED_IMAGE` выбирает новый образ явно. Отдельный `CAD_UNIFIED_PROJECT` создаёт новые volumes. Старые документы не копируются автоматически: переносите согласованную пару БД+storage по инструкции резервирования/возврата. У нового образа дополнительный профиль «CAD · компактный остаток», основной C12 остаётся выбором по умолчанию. Это сокращение остаточных фрагментов, а не повышение точности распознавания.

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
py cli.py docker m7 check

# Отдельные БД, Web, worker и trainer.
py cli.py docker m7 up
py cli.py docker m7 ps
py cli.py docker m7 logs --tail 60 web worker
```

Открыть **http://127.0.0.1:8136**, выбрать «CAD · актуальный объединённый». Порт доступен только на localhost; прокси-заголовки не доверяются. Порт можно изменить переменной `CAD_UNIFIED_HTTP_PORT`. Фоновый тренер сохраняет прежний порог 64 пригодных уникальных документов и отдельную валидацию; тестирование поставки не включает обучение ради проверки.

Остановка с сохранением документов:

```powershell
py cli.py docker m7 stop
```

Не используйте `down -v` для обычной остановки. Новый проект Compose использует собственные volumes; данные прежнего Linux/Windows-сервиса автоматически в него не переносятся. Возврат к прежнему приложению выполняется с согласованной копией БД и файлового хранилища, а не подключением старого worker к новой очереди.

## Отличия платформы

- Сохранены CV/OCR/CAD-алгоритмы выбранного C12 и выключенные дополнения M6.
- Учитывается регистр имён ONNX в Linux; байты моделей и их SHA сохранены.
- Все изолированные численные процессы загружают собственный Linux-контракт. Чистый renderer не активирует численные адаптеры.
- Поле ширины TEXT DXF group 41 приводится в контрольном снимке к Double. Это устраняет ложное различие `1.0`/`1` после чтения DXF. Значение `1.0000000001` остаётся отличным от `1.0`; геометрический допуск не расширялся, проверка сохранности не отключалась.
- Поддержка Linux и нативных типов не означает исправление всех ролей, дуг, осей, размеров и тонкого текста. Эти ограничения остаются в этапе 3.
