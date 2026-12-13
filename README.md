# Сохранение планировки при виртуальной меблировке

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
