# Запуск ScannedDrawings2CAD

Оба способа запуска Web V32, через Docker Compose и через CLI, приведены
в [быстром старте README](README.md#быстрый-запуск).
Параметры остальных выпусков перечислены в справке CLI.

```text
python3 cli.py --help
python3 cli.py docker --help
```

В PowerShell используйте `py cli.py docker --help` для Docker и
`py cli.py windows --help` для нативных Windows-пакетов.
Отдельно описаны [диагностика Docker](docs/QUICKSTART.md),
[переход на Docker V36](docs/DOCKER_V36.md#переход-со-старого-docker)
и [резервирование данных и откат](docs/M7_DOCKER_AND_ROLLBACK.md).
