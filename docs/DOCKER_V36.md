# Docker V36 / 4.2 — отдельный запуск

Коммит `d48c7d7` (08.12.2026, 13:03 +05:00, `Last fixes`) переключил
обычные Dockerfile и compose.yaml с Web V32 на Linux V36.
До него использовался локальный образ `scanned-drawings-to-cad:local`,
команды из `/app/docker/service.py` и хранилище `/app/artifacts/profile-service-v1`.

Пока базовый образ V36 отсутствует, обычный `compose.yaml` снова использует
готовый образ Web V32 без пересборки. Его запуск:

```powershell
docker compose up --build -d --wait --wait-timeout 300
```

Параметр `--build` допустим, но у временной конфигурации нет секций `build`.
PostgreSQL `postgres:18.6-bookworm` скачивается автоматически, если его нет
локально (`pull_policy: missing`). Для первого скачивания нужен доступ к
Docker Hub. Образ приложения `scanned-drawings-to-cad:local` остаётся локальным:
он не опубликован в реестре и после `git pull` сам не появится. Для нового
компьютера передайте его отдельно:

```powershell
# На компьютере с рабочим образом:
docker save -o release-assets/cad-web-v32.tar scanned-drawings-to-cad:local
# На новом компьютере после передачи архива:
docker load -i release-assets/cad-web-v32.tar
```

БД и файлы используют прежние именованные тома. Фоновый тренер включается
отдельно: `docker compose --profile training up -d trainer`.
Сборка прежнего сервиса из исходников остаётся в `compose.legacy.yaml` /
`Dockerfile.legacy`. Dockerfile в корне предназначен для V36, а не для
пересборки установленного Web V32.

Конфигурация V36 перенесена в `compose.v36.yaml`. Она запускает Linux V36,
unified-runtime/4.2-large-feedback-linux.1. В форме загрузки доступны
«CAD · актуальный объединённый» и «CAD · компактный остаток».
Компактный профиль уменьшает число остаточных фрагментов, сохраняя маску;
его нужно выбрать перед загрузкой или созданием новой версии обработки.

## Запуск

Сначала подготовьте локальный базовый образ (см. ниже). Затем из корня
ScannedDrawings2CAD:

    docker compose -f compose.v36.yaml up -d --build --remove-orphans --wait --wait-timeout 240

Открыть http://127.0.0.1:8000 и обновить страницу Ctrl+F5.
Остановка: `docker compose -f compose.v36.yaml stop`.
Повторный запуск использует ту же БД и файлы.

Сборка использует готовый локальный образ
`cad-stage4-large-feedback:linux-candidate-v2` с **Image ID**
`sha256:c886699cb92511c0f3b60e4a0dbfede8722856457ef2cc52463f8504a5cf9909`.
Образ не опубликован в реестре и не входит в Git. На новом компьютере
сначала нужен его офлайн-архив. Архив Windows runtime и прежний Linux V36/C12
из инструкции M7 не заменяют этот образ V36 / 4.2.

На компьютере, где есть нужный образ, проверьте его Image ID и экспортируйте:

```powershell
docker image inspect cad-stage4-large-feedback:linux-candidate-v2 --format '{{.Id}}'
docker image save --output ScannedDrawings2CAD-V36-4.2-base.tar cad-stage4-large-feedback:linux-candidate-v2
```

Передайте архив на новый компьютер, например в `release-assets/`, и загрузите:

```powershell
docker image load --input release-assets/ScannedDrawings2CAD-V36-4.2-base.tar
if ($LASTEXITCODE -ne 0) { throw 'Не удалось загрузить базовый образ V36 / 4.2' }
$v36BaseId = docker image inspect cad-stage4-large-feedback:linux-candidate-v2 --format '{{.Id}}'
if ($LASTEXITCODE -ne 0 -or $v36BaseId -ne 'sha256:c886699cb92511c0f3b60e4a0dbfede8722856457ef2cc52463f8504a5cf9909') {
    throw 'Нужен исходный базовый образ V36 / 4.2 с указанным Image ID'
}
docker compose -f compose.v36.yaml build --pull=false web
```

Имя архива здесь — пример для экспорта, а не файл, поставляемый в Git.
Если образа нет ни локально, ни в архиве, получите его у сопровождающего;
`docker login` и повторный запуск сборки его не создадут.

Image ID нельзя подставлять после `@sha256:` в `FROM`: там нужен digest
манифеста реестра. Для этой офлайн-поставки Dockerfile использует локальный
тег, проверяет SHA-256 индекса runtime при сборке, а численный runtime —
при запуске. Сборка добавляет только адаптеры развёртывания в `/opt/cad`,
вне запечатанного `/app`.

Ошибка `pull access denied` для `docker.io/library/cad-stage4-large-feedback`
означает, что сборщик пытается найти отсутствующую локальную базу в Docker Hub.
`pull_policy: never` в Compose относится к образу сервиса и не обеспечивает
наличие базового образа из `FROM`. Проверяйте образ в том же Docker context,
в котором выполняется сборка; для локальной базы используйте сборщик с
драйвером `docker` (`docker buildx ls`).

Также нужны локальный PostgreSQL 18.6 и закреплённый Cambria:
C:/Windows/Fonts/cambria.ttc, SHA-256
84e70ccc1664482f4a960442c7a166c91a1b2cf98ff88c33cb73f79403f66d7b.
Другой путь задаётся переменной CAD_CAMBRIA_TTC.
HTTP-порт меняется через CAD_HTTP_PORT, по умолчанию 8000, только 127.0.0.1.

## Переход со старого Docker

Перед первым переходом остановите приложения старого комплекта, завершите
очередь и сохраните согласованную копию БД и тома документов:

    docker compose stop web worker corrections tables trainer

БД и именованные тома scanned-drawings-to-cad_database и
scanned-drawings-to-cad_documents сохраняются. Setup проверяет UUID связи
БД/хранилища и отсутствие queued/running заданий, затем копирует прежнее
storage/ в workspace нового runtime внутри того же тома документов.
Размер и SHA-256 каждого файла проверяются до и после копирования.
Исходное storage/ остаётся без изменений. Повторный setup не перезаписывает
уже перенесённое хранилище и новые пользовательские ревизии.
Не запускайте старые и новые worker одновременно на одной БД.

Фактический переход 08.12.2026: 14 документов, 15 запусков,
1096 файлов / 783153444 байта перенесены с точной проверкой.
Все прежние записи документов/запусков сохранены; 11 завершённых версий
проверены через HTTP, 11 DXF скачаны с проверкой SHA-256.
Резервная копия до перехода:
.update-backups/docker-v36-20261208-v1/database.dump и documents.tar.gz;
контрольные суммы находятся рядом в backup-checksums.json.
Резервная БД восстановлена в отдельной QA-БД: все 7 исходных таблиц совпали.
Шесть проверок переноса прошли. На отдельном Compose-проекте свежая установка
и реальная Web-обработка компактным профилем прошли: DXF содержит 11 сущностей,
audit 0 ошибок / 0 исправлений. Тестовые документы в рабочую историю не добавлялись.
Web и worker используют один образ; исходные слои квалифицированной поставки
сохранены. Итоговая квитанция: upgrade-completed.json рядом с резервной копией.

## Возврат и отдельные возможности

Dockerfile.legacy и compose.legacy.yaml сохраняют прежний Web V32;
compose.gpu.yaml применяется только вместе с compose.legacy.yaml.
Историческая CI-проверка явно использует legacy Compose.
Обычный V36 запускает web и worker; trainer включается явно:

    docker compose -f compose.v36.yaml --profile training up -d trainer

Сохранённые старые результаты доступны для чтения. Старые операции повторной
обработки таблиц и прежних исправлений требуют legacy-сервиса;
V36 использует редактор чертежа и его отдельные ревизии.

Для точного возврата к состоянию до обновления остановите V36 и восстановите
согласованную пару резервных копий в отдельный проект/новые тома.
Не затирайте действующие тома и новые ревизии. Затем запускайте legacy Compose
на восстановленной паре; backup исходной конфигурации сохранён рядом с архивами.

Лимиты рабочей поставки сохранены: 1 CPU, 3 GiB RAM, tmpfs 128 MiB,
тайм-аут 1800 секунд. Это обновление доставки профиля.
Отказ cv_paths_incomplete для большого листа «Тележка тяговая» не исправлен.
