Все команды выполняются из корня распакованного проекта. Нужны Python 3.11 и шрифты DejaVu Sans. На Linux использован uv. Проверьте условия в reports/xl01/paper/licenses до работы с данными, весами и производными.

### 1. Таблицы и графики на CPU

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r scripts/publication/cpu.txt
python -m scripts.publication.stats
python -m scripts.publication.charts
python -m scripts.publication.document
python -m scripts.publication.notebook
```

Четыре последние команды заново записывают производные отчёты. Используйте рабочую копию. Редактируемый исходник PDF лежит в reports/xl01/paper/interior.typ. Для пересчёта из CSV редактируйте scripts/publication/report.typ. Текст интерпретации и наблюдения в discussion.json относятся к выпуску 2.0.

### 2. Одна комната на GPU

Используйте Linux с CUDA и BF16. В проверке участвовали H100 80 ГБ. Архив адаптера содержит только дообученные веса и условия использования. Распакуйте его в корне. Только после проверки прав скачайте открытые компоненты, перечисленные в scripts/xl/fetch.py, scripts/metrics/xl_fetch.sh и scripts/editor/weights.json.

```bash
source .venv/bin/activate
uv pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
uv pip install -r scripts/publication/gpu.txt
bash scripts/publication/rerun.sh weights
echo '536462107e37acb193d3f43914efc10b55274aec50c16a239099bb2316c852d3  models/xl01/main/check-2.safetensors' | sha256sum -c -
HF_HUB_OFFLINE=1 python -m scripts.xl.demo reports/xl01/paper/example.png --room Bedroom --out demo --mode all --seed 17
```

Для своего X замените файл, укажите Bedroom, LivingRoom или DiningRoom и новый каталог вывода. Выходы A0.png, A.png, B.png, C.png и D.png сопровождаются сырыми PNG. Для одного режима замените all на A. При отказе причина остаётся в plan.json. Для повтора с неизменными локальными компонентами загрузка весов через сеть не нужна.

### 3. Полный эксперимент с нуля

Нужны чистая копия без каталога models, Linux, jq, curl, tmux и место для шести ZIP (34,12 ГБ), весов и промежуточных результатов. Использованы фиксированные ревизии и локальное чтение ZIP. Нужен доступ к наборам на условиях их правообладателей. Историческая синтетическая сборка должна совпадать по индексам. Позиции визуальных исключений в rerun.sh рассчитаны только на исходный порядок. Перед отдельной сборкой проверьте соответствие хешей и контактных листов. Протокол защищает от смешивания запусков. Используйте окружение GPU из пункта 2 без скачивания адаптера.

```bash
source .venv/bin/activate
uv pip install -r scripts/front/requirements.txt
bash scripts/publication/rerun.sh front
bash scripts/publication/rerun.sh weights
bash scripts/publication/rerun.sh prepare
```

Далее используйте три свободные GPU. Укажите UUID в переменных WORKER, SELECT и TRAIN. Команды для длительных задач ниже предполагают tmux и запуск из корня. Каждый процесс читает локальные веса. Проверяйте журналы и коды в каталоге запуска. Генератор ждёт заданий между этапами.

```bash
sys=reports/xl01/_system
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
tmux new -ds xl_gen "CUDA_VISIBLE_DEVICES=$WORKER python -um scripts.xl.jobs >$sys/gen.log 2>&1; echo \$? >$sys/gen.exit"
tmux new -ds xl_select "CUDA_VISIBLE_DEVICES=$SELECT python -um scripts.xl.choose >$sys/select.log 2>&1; echo \$? >$sys/select.exit"
CUDA_VISIBLE_DEVICES=$TRAIN bash scripts/publication/rerun.sh train
while ! test -s "$sys/select.exit"; do sleep 5; done
test "$(cat "$sys/select.exit")" = 0
CUDA_VISIBLE_DEVICES=$SELECT bash scripts/publication/rerun.sh test
until test -s "$sys/queue/explore/results.jsonl"; do sleep 5; done
touch "$sys/queue/stop"
CUDA_VISIBLE_DEVICES=$SELECT python scripts/metrics/xl.py "$sys/queue/explore/results.jsonl"
python -m scripts.publication.export common compare test extra
python -m scripts.publication.gallery examples
python -m scripts.publication.gallery test
python -m scripts.publication.gallery publish 14
CUDA_VISIBLE_DEVICES=$SELECT python -m scripts.publication.overlay
python scripts/publication/support.py
cp reports/xl01/figures/support.* reports/xl01/paper/
cp reports/xl01/blind_summary.json reports/xl01/paper/
python -m scripts.publication.charts
```

Дополнительный визуальный аудит использует локальный vLLM с Qwen3.5-9B по ревизии из judge.json. Запустите модель на 127.0.0.1 с именем rooms и примените `python -m scripts.publication.qa "$PORT" test`. Скопируйте test.jsonl из каталога _system/visual в reports/xl01/paper/visual.jsonl. Для новой публикации обновите иллюстрации и текст выводов по фактическим результатам. Скрипт gallery publish принимает номер строки удачного примера с нуля в отсортированной тестовой галерее. Повторный запуск в иной среде может дать другие изображения и веса. Исходные метрики и интервалы проверяются без скачивания исходных сцен.

Для участников предназначен только архив blind.zip. После сбора ответов организатор использует `python -m scripts.xl.blind import ответы/*.json` с сохранённым закрытым ключом своей формы. Новый выпуск формы создаёт собственное соответствие вариантов. В расчётах нет придуманных голосов.
