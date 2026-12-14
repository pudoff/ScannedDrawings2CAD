# Готовый офлайн-комплект V36

Актуальный комплект содержит V36 / 6.2 с DejaVu Sans и PostgreSQL. Его можно
перенести на другую машину и запустить без доступа к реестру. По умолчанию Web
доступен на `127.0.0.1:8137`. Проект `scanned-drawings-to-cad-v36-release-source`
выделяет отдельные тома. [Запуск из исходников](DOCKER_V36.md) использует
собственный проект `scanned-drawings-to-cad-source`.

## Установка

Нужны Docker с Linux Engine, поддержка образов `linux/amd64` и Compose 2.24.4
или новее для команд CLI. Сохраните `manifest.json`, `images.tar` и
`compose.yaml` из комплекта в одном каталоге.

```bash
python3 cli.py docker v36-release install release-assets/v36-release
python3 cli.py docker v36-release up
```

`install` сверяет размер и SHA-256 файлов, проверяет ID и платформу образов
и загружает их под отдельными метками `scanned-drawings-to-cad-release:sha256-<config SHA>`. Конфликтующие существующие метки не переназначаются. `up` использует эти метки без сборки и скачивания,
проверяет проект и ждёт готовности Web. `--bundle DIRECTORY` выбирает другой
каталог комплекта, `--port` меняет порт. Параметры передаются перед действием.
Остановка — `python3 cli.py docker v36-release stop` с теми же параметрами.

Для запуска без Git-репозитория сверяйте SHA-256 `images.tar` и `compose.yaml`
с манифестом из доверенной поставки. Из каталога комплекта выполните:

```bash
docker image load --input images.tar
docker compose --project-name scanned-drawings-to-cad-v36-release-source -f compose.yaml up -d --no-build --pull never --wait
```

## Сборка комплекта

На машине сборки нужен сохранённый в Git checkout и доступ к публичным
зависимостям первой сборки. Cambria входит в требования только исторического
комплекта V36 / 4.2.

Для упаковки нужен плагин Docker Buildx. Команда `package` поддерживает выбранный
`BUILDX_BUILDER` и загружает результат сборки в локальное хранилище образов.
Историческая команда `package-legacy` использует встроенный сборщик текущего
Docker context, чтобы получить доступ к уже загруженному базовому образу.

```bash
python3 cli.py docker v36-release package release-assets/v36-release
```

`package` собирает образ, проверяет обработку PNG → DXF в отдельном проекте
и сохраняет образы, самостоятельную Compose-конфигурацию и манифест с Git SHA,
ID и config SHA образов, отдельными метками выпуска и контрольными суммами. Комплект формата v2 содержит совместимые Docker и OCI описания для classic и containerd image stores. Каталог для нового комплекта должен быть свободным.

## Совместимость с комплектом V36 / 4.2

Ранее собранные комплекты запускаются через `v36-release` с `--font` и используют
исходный проект `scanned-drawings-to-cad-v36-release`. Для сборки такого комплекта
используйте `package-legacy` и ресурсы из исторической инструкции в Git-коммите соответствующего выпуска.
В PowerShell используйте `py` вместо `python3`.
