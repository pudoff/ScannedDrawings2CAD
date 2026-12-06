# Чертёжные шрифты для RapidOCR

Для надписей на чертежах подготовлен отдельный вариант распознавателя PP-OCRv5 eslav. В обучении использованы два шрифта OpenGOST. Вариант работает через обычный параметр RapidOCR `Rec.model_path`. Файлы TTF нужны на этапе генерации обучающих строк.

## Выбор шрифтов

В [индексе 131 DXF](https://github.com/pudoff/ProjectPractice44Labs/blob/fa855522bb2f8e2f650d5ed6c824e5cff61f2e66/runs/klapan_png2dxf/work/dataset_index.md) есть 18 упоминаний `GOST_A.TTF` в стилях, 52 упоминания `gost_b.ttf` и 46 упоминаний `isocpeur.ttf`. Один документ может объявлять несколько стилей. Эти числа не определяют шрифт конкретной надписи на скане.

| Кандидат | Наблюдение и решение |
|---|---|
| GOST_A | Имя встречается в DXF. Для предложенного командой файла нет подтверждённого источника и лицензии. |
| **OpenGOST type A v0.7** | Тонкое чертёжное начертание. Файл содержит русскую азбуку, включая Ё/ё, и знаки Ø, ⌀, ±, °, №, ×. Используется для обучения. [Релиз и лицензия OFL 1.1](https://github.com/ingenium-am/open-gost-arm/releases/tag/v0.7) |
| OpenGOST type B v0.7 | Более толстые штрихи. В этом TTF отсутствует U+00D8 Ø. Генератор выбирает B только для полностью поддерживаемых строк. [Проверенные файлы и хеши](fonts/manifest.json) |
| Draughtsman A | Альтернатива с открытой лицензией OFL. На образце знак диаметра ближе к круглой форме на скане. У строчной «т» сохраняется заметное расхождение. [Публикация](https://fontlibrary.org/font/draughtsman-a) · [Сравнение начертаний](report/draughtsman-comparison.png) |
| osifont | Открытый CAD-шрифт. Upstream сообщает об удалении части кириллицы, включая Ё/ё. Для русского набора выбраны шрифты с полным алфавитом. [История проекта](https://github.com/hikikomori82/osifont) |

Сравнивались три фрагмента с размерами, отверстиями и обозначением материала. У OpenGOST A с наклоном 15° похож наклон цифр и прописных букв. На сканах штрихи тоньше, знак диаметра округлее, а курсивная «т» похожа на латинскую m. Точное совпадение исходной гарнитуры установить не удалось. [Сканы рядом с OpenGOST A и B](report/font-comparison.png)

## Запуск в ScannedDrawings2CAD

Из корня репозитория в окружении проекта (Python 3.14, зависимости из `requirements.runtime.lock`, пакет `cad_recovery` установлен из `src`) выполните:

```bash
python -m experiments.opengost.recognize experiments/opengost/crops/real-3.png --out experiments/opengost/out/page
```

Команда передаёт выбранные веса в локальный RapidOCR и обрабатывает растр штатной функцией `cad_recovery.ocr.recognize_text`. В выходной папке появятся JSON с текстом, координатами и контрольными суммами моделей и PNG для просмотра. Детектор и классификатор берутся из `artifacts/models/ppocr-v5`. Эксперимент запускается отдельно от веб-сервиса с закреплённым набором весов.

Для сравнения готовых весов в окружении обучения запустите обе команды. Параметр `--qa` выбирает 159 размеченных надписей, без него оцениваются три контрольных фрагмента.

```bash
python -m experiments.opengost.benchmark --qa --out experiments/opengost/out/base-qa
python -m experiments.opengost.benchmark --qa --model experiments/opengost/rec_opengost.onnx --out experiments/opengost/out/gost-qa
```

## Повторить обучение и оценку

Для воспроизведения исходного эксперимента используется отдельное окружение обучения с CPU и Python 3.12. Обучение использует ONNX Runtime для извлечения признаков из исходного eslav и PyTorch для оптимизации заключительного линейного слоя с CTC loss. Детектор, алфавит и порядок выходных классов сохраняются. Новые веса записываются в отдельный ONNX.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0
python -m pip install -r experiments/opengost/requirements.txt
python -m experiments.opengost.font_data --out experiments/opengost/out/new-data
python -m experiments.opengost.train_head --data experiments/opengost/out/new-data --out experiments/opengost/out/new-run
python -m experiments.opengost.benchmark --model experiments/opengost/out/new-run/recognizer.onnx --out experiments/opengost/out/new-run/real
python -m experiments.opengost.benchmark --model experiments/opengost/out/new-run/recognizer.onnx --qa --out experiments/opengost/out/new-run/qa
python -m experiments.opengost.benchmark --model experiments/opengost/out/new-run/recognizer.onnx --synthetic experiments/opengost/out/new-data --out experiments/opengost/out/new-run/val
```

Генератор создаёт 5 000 обучающих и 500 проверочных строк с разными наклонами, шириной, поворотом, размытием и шумом. Для `train` и `val` тексты различаются даже после удаления пробелов. Эталонные строки из реальной QA-таблицы и трёх регрессионных примеров исключены. Для шрифтов сохранены [лицензия](fonts/OFL.txt) и [уведомления авторов](fonts/NOTICE.txt).

В оценке реальных данных используются все непустые эталоны QA и заданные в таблице координаты. Поворот каждой области выбирается по уверенности распознавателя среди 0°, 90°, 180° и 270°. Сравниваются исходные строки с учётом алфавита и пробелов. CER — суммарное расстояние Левенштейна, делённое на число эталонных символов. По этим данным можно оценить чтение выделенных надписей. Для оценки детекции или итогового DXF нужна отдельная проверка полного конвейера.

## Результаты в ProjectPractice44Labs (RapidOCR 3.10.0)

| Набор | Штатный eslav | OpenGOST |
|---|---:|---:|
| 159 надписей на реальных сканах, точные строки | 67 | 96 |
| 159 надписей на реальных сканах, CER | 18,42% | 11,48% |
| 3 контрольных фрагмента, точные строки | 0 | 2 |
| 500 синтетических строк из проверочного набора, точные строки | 220 | 446 |
| 500 синтетических строк из проверочного набора, CER | 18,17% | 1,23% |

На реальной QA-выборке 38 строк стали точными, а 9 ранее точных строк получили ошибки. После дообучения модель точно прочла `Ø32` и `Ст3 ГОСТ 380-2005`. В строке `8отв.Ø4` она распознала знак диаметра, но заменила строчную «т» латинской `m`.

В исходном проекте на полном листе `втулка.pdf` обработчик бэкенда прошёл проверку манифеста OpenGOST, завершил три прохода OCR и передал все 67 текстовых наблюдений в граф чертежа. [Параметры обучения, метрики и хеш файла ONNX](report/opengost.json)

Предыдущая проба дообучения всех весов PaddleOCR на 32 строках дала 63 точных строки из 159 при исходных 67. Сохранился [отчёт той пробы](report/metrics.json).
