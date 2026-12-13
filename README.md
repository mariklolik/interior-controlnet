# Как добавить мебель и сохранить планировку

Группа 6 · Mark Kashirskiy · SDXL Inpainting + LoRA · 14 декабря 2026 года

[PDF](reports/xl01/paper/interior.pdf) · [Исходник](reports/xl01/paper/interior.typ) · [Ноутбук](reports/xl01/paper/interior_controlnet.ipynb) · [Открыть HTML](https://mariklolik.github.io/interior-controlnet/xl01/) · [Таблицы](reports/xl01/paper/) · [Выпуск 2.0](https://github.com/mariklolik/interior-controlnet/releases/tag/v2.0.0)

**Для демонстрации выбран A, обученный редактор без карт.** Из 400 попыток детектор нашёл целевой класс в 199 против 159 до обучения. Прирост 10 п.п. с парным 95% интервалом от 6,75 до 13,50 п.п. Обе карты вместе слегка повышают диагностический Boundary F1, но не дают убедительного улучшения глубины. Режим B прошёл автоматическую проверку на один раз чаще A. Убедительного преимущества B нет, вычисления дороже.

![Вход, референс и пять вариантов редактора](reports/xl01/paper/strong.jpg)

В галерее одна и та же комната, одинаковый шум во всех режимах. [Примеры с неудачами](reports/xl01/paper/gallery.jpg) · [Маски и ошибки глубины](reports/xl01/paper/overlay.jpg) · [Эффект расширения маски](reports/xl01/paper/ablation.jpg) · [Опоры и габариты](reports/xl01/paper/support.png).

| Режим | Целевой класс, 95% ДИ | Автоуспех | Boundary F1 | AbsRel | с/кадр |
|---|---:|---:|---:|---:|---:|
| A₀ · исходная модель | 159/400 · 32,75–46,75% | 134/400 | 0,8766 | 0,0772 | 1,38 |
| A · LoRA | 199/400 · 42,25–56,75% | 171/400 | 0,8816 | 0,0757 | 1,67 |
| B · глубина | 199/400 · 42,50–57,50% | 172/400 | 0,8855 | 0,0758 | 1,88 |
| C · контуры | 195/400 · 41,24–56,25% | 167/400 | 0,8845 | 0,0759 | 1,88 |
| D · обе карты | 193/400 · 40,50–55,50% | 165/400 | 0,8893 | 0,0761 | 2,10 |

Сто новых квартир, по четыре повтора. По 40 отказов в каждом режиме. AbsRel измерена на 360 изображениях, F1 на 357 в A₀ и 358 в остальных. Интервалы построены по 5 000 выборкам квартир. Автоуспех требует целевого класса, отсутствия изменений мебели в защищённых зонах и AbsRel ≤ 0,10. Порог меблировки 90% не достигнут. На эталонах F1 не прошёл калибровку. Видимый контакт с полом не гарантирует, что предмет поместится. Голосов людей нет.

## Что входит в комплект

- [Команды для CPU, одной картинки и полного обучения](reports/xl01/paper/RUN.md) и [код редактора](scripts/xl/). Воспроизведение таблиц без GPU из корня проекта после установки зависимостей — `python -m scripts.publication.stats`, затем `python -m scripts.publication.charts`.
- [Протокол](reports/xl01/paper/protocol.yaml), [фиксированные настройки](reports/xl01/paper/final_config.yaml), [попытки](reports/xl01/paper/test.csv), [контрасты](reports/xl01/paper/test_contrasts.csv), [измерения](reports/xl01/paper/test_objects.csv). Пути в CSV описывают оригинальный запуск. Сырые PNG всех попыток и полные исходные наборы не включены. Включены выбранные иллюстрации и вход для демонстрации.
- [Адаптер и условия использования](https://github.com/mariklolik/interior-controlnet/releases/download/v2.0.0/adapter.zip). 890 пар, 518 квартир, 224 обновления. Выбран шаг 112 по успеху и ошибке глубины на validation. SHA-256 файла check-2.safetensors — `536462107e37acb193d3f43914efc10b55274aec50c16a239099bb2316c852d3`.
- [Архив для слепой оценки](https://github.com/mariklolik/interior-controlnet/releases/download/v2.0.0/blind.zip). Откройте index.html после распаковки. Для участников используйте только этот архив. В нём нет ключа организатора.
- [Условия использования](reports/xl01/paper/licenses/NOTICE.md). Только научные исследования. 3D-FRONT и 3D-FUTURE предоставлены Tao Bao (China) Software Co., Ltd. Соблюдайте оба соглашения, лицензию SDXL и ограничения её приложения A. Коммерциализация и внешние сервисы запрещены.

## Исторический эксперимент с SD 1.5

[**Открыть отчёт в браузере**](https://mariklolik.github.io/interior-controlnet/) · [Скачать ноутбук](https://github.com/mariklolik/interior-controlnet/releases/download/v1.0.0/interior_controlnet.ipynb) · [Все материалы](https://github.com/mariklolik/interior-controlnet/releases/tag/v1.0.0)

На 3 900 синтетических парах 3D-FRONT проверили, как глубина и контуры влияют на виртуальную меблировку. Обучили один редактор на основе SD 1.5. На двух тестах получили 4 800 изображений для 300 квартир. Для каждого входа использовали четыре режима и три одинаковых seed.

**Две карты лучше всего сохраняют границы комнаты, но комната часто остаётся пустой.** На основном тесте детектор нашёл подходящую мебель в 286 из 600 кадров без карт и только в 6 из 600 с обеими картами. Сравнение реалистичности требует слепых оценок людей.

| Режим | Boundary F1 ↑ | AbsRel ↓ | Детектор мебели |
|---|---:|---:|---:|
| A · Без карт | 0,080 | 0,151 | 47,7% |
| B · Глубина | 0,327 | 0,057 | 4,0% |
| C · Контуры | 0,423 | 0,057 | 3,2% |
| D · Обе карты | 0,536 | 0,035 | 1,0% |

Слева направо — пустая комната X, эталонная расстановка Y, затем A, B, C и D. В первых двух строках детектор принял участок с рисунком на полу за возможную мебель. Это примеры для разбора ошибок.

![Одинаковые входы для четырёх вариантов](docs/figures/hits.jpg)

### Материалы для скачивания

- [Комплект для пересчёта отчёта](https://github.com/mariklolik/interior-controlnet/releases/download/v1.0.0/report.zip) · [HTML](https://github.com/mariklolik/interior-controlnet/releases/download/v1.0.0/interior_controlnet.html) · [Превью пар и разметки](docs/figures/front_v2.jpg)
- [LoRA и входная проекция](https://github.com/mariklolik/interior-controlnet/releases/download/v1.0.0/editor.zip) · [Лицензия модели](https://github.com/mariklolik/interior-controlnet/releases/download/v1.0.0/LICENSE-SD.txt) · [Описание изменений](https://github.com/mariklolik/interior-controlnet/releases/download/v1.0.0/NOTICE.txt)
- [Сводка](https://github.com/mariklolik/interior-controlnet/releases/download/v1.0.0/summary.csv) · [Все измерения](https://github.com/mariklolik/interior-controlnet/releases/download/v1.0.0/results.csv) · [Парные сравнения и интервалы](https://github.com/mariklolik/interior-controlnet/releases/download/v1.0.0/contrasts.csv) · [Габариты](https://github.com/mariklolik/interior-controlnet/releases/download/v1.0.0/dimensions.csv)
- [Анкета для слепой оценки](https://github.com/mariklolik/interior-controlnet/releases/download/v1.0.0/blind.zip). Участникам отправляйте только эту ссылку. В полном комплекте есть ключ.
- [Протокол](https://github.com/mariklolik/interior-controlnet/releases/download/v1.0.0/protocol.yaml) · [Конфигурация](https://github.com/mariklolik/interior-controlnet/releases/download/v1.0.0/final_config.yaml) · [Контрольные суммы](https://github.com/mariklolik/interior-controlnet/releases/download/v1.0.0/SHA256SUMS)

Релиз v1.0.0 описывает эксперимент на синтетических изображениях. В него входят примеры. Полные исходные архивы сцен и все тестовые PNG в него не входят.

После выпуска мы отдельно проверили перенос редактора на реальные фотографии. [Код обработки](scripts/rooms) сохраняет пропорции кадра и сравнивает четыре режима при одинаковом начальном шуме. Исходные фотографии, производные изображения и результаты этой проверки остаются в закрытом окружении. Для таких кадров нет эталонной расстановки и известного масштаба.

[Ход работы](контекст/Текущее%20состояние.md) · [План](docs/superpowers/plans/2026-12-13-interior.md)

## Как открыть результат

Откройте `interior_controlnet.html` из комплекта отчёта. В `interior_controlnet.ipynb` все выходы сохранены. Для пересчёта распакуйте комплект и запустите ноутбук из его корня. В нём есть индексы, пример пары, выборочные PNG, построчные результаты, журнал обучения и экспорт редактора. Все PNG, остальные веса и полные диагностические карты остаются в вычислительном окружении.

| Путь от корня проекта | Содержимое |
|---|---|
| `data/front_v2/independent01` | Независимая сборка, 3 900 пар, индексы и проверка |
| `runs/main/editor` | Входная проекция, LoRA и конфигурация |
| `runs/main/generations.csv` | Пути и SHA-256 изображений |
| `runs/main/results.csv` | Построчные метрики, время и память |
| `runs/main/dimensions.csv` | Измерения и причины отказов |
| `runs/main/summary.csv`, `contrasts.csv` | Средние по квартирам, парные разницы и интервалы |
| `runs/main/_system` | Протокол, финальные параметры, контрольные суммы, ключ оценки и диагностика |

Для слепой оценки распакуйте отдельный архив с анкетой. Откройте `index.html` без сети. Сохраните ответы в `runs/main/blind/ratings.csv` в комплекте отчёта и повторите раздел 8. Каждая строка должна содержать token, realism от 1 до 5 и instruction 0 или 1. Не показывайте участнику файл ключа.

Проверка одной пары из корня проекта работает и в компактном комплекте.

```python
from pathlib import Path
import json
from PIL import Image

root = Path("data/front_v2/independent01")
row = json.loads((root / "train.jsonl").read_text().splitlines()[0])
x, y = [Image.open(root / row[key]).convert("RGB") for key in ("x", "y")]
print(x.size, y.size)
```

## Отдельное воспроизведение с нуля

Используйте чистую копию проекта. Не запускайте сборку поверх готовых результатов. Команды рассчитаны на Bash, Linux, Python 3.11, uv, curl и jq. Для длительных шагов используйте tmux с журналом. Для GPU-части после проверки очередей и процессов выберите свободное устройство по UUID в CUDA_VISIBLE_DEVICES. Использованы H100 80 ГБ и CUDA 12.6. Каждая команда работает на одной карте. В исследовании оба теста и их оценка шли параллельно на четырёх картах.

```bash
set -eu
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv venv --python 3.11 .front
uv pip install --python .front/bin/python -r scripts/front/requirements.txt
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --extra-index-url https://download.pytorch.org/whl/cu126 -r scripts/study/requirements.txt
export PATH="$PWD/.venv/bin:$PATH"
root=data/front_v2/independent01
run=runs/main
bash scripts/front/download.sh "$root"
build_data() {
    .front/bin/python scripts/front/build.py "$root" --archives "$root/_system/archives" --workers 40
    .front/bin/python scripts/front/preview.py "$root"
    .front/bin/python scripts/front/validate.py "$root" --workers 16
}
build_data
```

Перед применением журнала визуальной проверки сравните порядок квартир и листы `_system/openings_*.jpg`. Позиции считаются с нуля, каждая следующая замена использует обновлённый индекс. При ином порядке проверьте все проёмы заново. Исходных индексов v1 не было.

```bash
.front/bin/python scripts/front/review.py "$root" review1 8 22 24 26 32 46 49 50 68 73 82 84 85 91 92 94 96 108 111 114 117 122 126 128 133 137 149 162 168 182 183 188 189 190 193 198
build_data
.front/bin/python scripts/front/review.py "$root" review2 171 173 177 191 193
build_data
python -m scripts.editor.weights
bash scripts/metrics/fetch.sh
export HF_HUB_OFFLINE=1
python scripts/study/design.py
python scripts/metrics/evaluate.py calibration
python -m scripts.study.polarity
python scripts/study/calibration.py
python -m scripts.editor.smoke
python -m scripts.editor.smoke --reload
python -m scripts.editor.train --manifest "$run/_system/train.jsonl" --name overfit --overfit 100
python -m scripts.editor.train --manifest "$run/_system/train.jsonl" --name benchmark --benchmark 105
python scripts/study/protocol.py
python -m scripts.editor.generate --manifest "$run/_system/validation.jsonl" --stage baseline
python scripts/metrics/evaluate.py baseline
python -m scripts.editor.train --manifest "$run/_system/train.jsonl" --name main --epochs 3
for i in 1 2 3
do
    python -m scripts.editor.generate --manifest "$run/_system/validation.jsonl" --stage "epoch$i" --checkpoint "$run/_system/editor/main/epoch-$i.pt" --modes A
    python scripts/metrics/evaluate.py "epoch$i" --modes A
done
bash scripts/study/tune.sh 4 7 10
python scripts/study/selection.py freeze
python -m scripts.study.package_editor
for stage in adapted oracle test test_openings
do
    bash scripts/study/apply.sh "$stage" generate
    bash scripts/study/apply.sh "$stage" evaluate
done
python scripts/study/integrity.py
python scripts/study/blind.py
python scripts/study/gallery.py
RECORD_REPORT=1 python scripts/study/notebook.py
python scripts/study/pack.py
python -m pytest -q scripts/study
```

Для отдельной проверки экспорта на GPU после загрузки базовых весов и подготовки входов запустите `python -c 'import scripts.study.package_editor as editor; editor.example()'`. Функция соединяет `lora.safetensors` и `conv_in.safetensors` в одном редакторе и сохраняет первый кадр D из восьми входов validation в `runs/main/_system/reload.png`. Проверка отчёта сравнивает его с сохранённой генерацией. В ноутбуке есть и переключатель RUN_GPU для этого примера.

Пороговые значения и текст разбора в отчёте относятся к зафиксированному запуску. При изменении данных, порядка строк или моделей нужно пересмотреть калибровку и выводы. Тестовые изображения нельзя использовать для подбора параметров. Обработка реальных объявлений требует отдельного подтверждения допустимости учебного использования и контура хранения.
