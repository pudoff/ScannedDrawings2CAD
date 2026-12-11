# Офлайн-комплект V36 / 4.2

`v36-release` запускает готовый Linux-образ на `127.0.0.1:8137`. Проект
`scanned-drawings-to-cad-v36-release` использует собственные тома PostgreSQL и
документов. Для существующей установки и перехода с V32 используется
[текущий запуск V36](DOCKER_V36.md).

## Установка

Нужны Docker с Linux Engine, поддержка образов `linux/amd64`, Docker Compose
2.24.4 или новее и закреплённый `cambria.ttc`. Шрифт берётся на машине
пользователя и монтируется только для чтения. Его SHA-256 указан в манифесте.

Распакованный комплект от сопровождающего содержит `manifest.json`,
`images.tar` и `compose.yaml`. Сохраните все три файла вместе.

```bash
python3 cli.py docker v36-release install release-assets/v36-release
python3 cli.py docker v36-release --font /path/to/cambria.ttc up
```

`install` сверяет размер и SHA-256 файлов, проверяет ID и платформу обоих
образов и загружает их без тегов. `up` проверяет наличие образов и шрифта,
запускает готовые образы по ID и ждёт готовности Web. При другом расположении
комплекта передайте `--bundle DIRECTORY` перед `up`. Порт можно выбрать через
`--port`. Для остановки используйте `python3 cli.py docker v36-release stop`
с теми же параметрами проекта, комплекта и шрифта. В PowerShell используйте `py`.

Для запуска без Git-репозитория сверяйте SHA-256 `images.tar`, `compose.yaml`
и `cambria.ttc` с `manifest.json` из доверенной поставки. Загрузите архив командой
`docker image load --input images.tar`, задайте абсолютный путь
`CAD_CAMBRIA_TTC` и из каталога комплекта выполните:

```bash
docker compose --project-name scanned-drawings-to-cad-v36-release -f compose.yaml up -d --no-build --pull never --wait
```

## Сборка комплекта

На машине сборки нужны закреплённый базовый образ V36, PostgreSQL из
[описания текущей поставки](DOCKER_V36.md#запуск) и точный Cambria. Используйте
тот же Docker context для загрузки образов и сборки. Например, на Linux:

```bash
python3 cli.py docker v36-release --font /path/to/cambria.ttc package release-assets/v36-release
```

`package` проверяет ID базы V36 и берёт инструкции сборки и адаптеры из
выбранного Git-коммита. Затем собирает финальный образ с отключённой сетью
для шагов сборки и проверяет запуск и PNG → DXF в отдельном временном
проекте. После проверки команда сохраняет готовые образы приложения и
PostgreSQL, итоговую конфигурацию Compose и манифест с Git SHA, ID образов
и контрольными суммами. Каталог для нового комплекта должен быть свободным.
