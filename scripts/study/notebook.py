from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient
from nbconvert import HTMLExporter


book=nb.v4.new_notebook(metadata=dict(kernelspec=dict(name='python3',language='python',display_name='Python 3')))


def md(text):
    book.cells.append(nb.v4.new_markdown_cell(text.strip()))


def code(text):
    book.cells.append(nb.v4.new_code_cell(text.strip()))


md(r"""
# Сохраняет ли ControlNet планировку, когда в комнате появляется мебель?

**Парный эксперимент на 3D-FRONT · SD 1.5 · 512 × 512**

По пустой комнате X нужно получить обставленную комнату Ŷ с теми же стенами, полом, окнами и дверями. **Гипотеза** — глубина и контуры вместе лучше сохранят видимые границы, чем один редактор без карт. Проверим, не достигается ли это за счёт исчезновения мебели. Y показывает одну допустимую расстановку. Пиксельное совпадение Ŷ с Y не является целью.

Основное сравнение — D с A на обычном тесте. Проверка проёмов, отдельные карты и их взаимодействие дают дополнительные результаты. Значения ниже пересчитываются из сохранённых строк. Для повторного запуска нужен каталог проекта с данными, описанный в README. По умолчанию GPU не используется.
""")
code("""
import sys, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from IPython.display import display, Markdown
import yaml

sys.path.insert(0, 'scripts/study')
from design import data, run, system, read
from selection import sha
from report import paired, summarize
from integrity import verify_set, fields
from blind import ratings

plt.rcParams.update({'figure.dpi':110,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
colors=['#475569','#087e83','#c26d20','#6244be']
cfg=yaml.safe_load((system/'final_config.yaml').read_text())
assert sha(system/'protocol.yaml')==cfg['protocol']
assert sha(data/'_system/manifest.json')==cfg['manifest']
val=json.loads((data/'_system/validation.json').read_text())
assert val['ok'] and val['png']==31200 and val['records']==1500
raw=pd.read_csv(run/'results.csv')
print('Версия данных', data.name, '· Протокол', cfg['protocol'][:16])
""")
md("""
## 1. Как собраны пары

Из 6 813 сцен фиксированной [ревизии 3D-FRONT](https://huggingface.co/datasets/JIAQI-CHEN/3D-Front/tree/e38da7afbe04ac5e561ce8148dcf1ec9f295502e) выбрана одна комната на квартиру. Разбиение независимое. Сверить индексы v1 не удалось. Порядок задаётся перемешиванием отсортированных путей с seed 20261213. Сначала назначены 1 000 обучающих квартир, затем validation, test и ещё 100 обучающих квартир. Специальный тест состоит из новых квартир.

По лучам одной камеры Embree отдельно трассирует архитектуру и сцену с мебелью, декором и светильниками. Для отбора ракурсов использован проход 48 × 48. Материалы, положение источника света и камера совпадают. Возможны изменения теней. Проёмы часто представлены светлым отверстием с узкими откосами, без вида улицы. На специальном тесте проверены проекции и видимость. Агент просмотрел контактные листы и заменил 41 пару за два прохода. Качество разметки независимо человеком не проверялось.
""")
code("""
splits=list(val['splits'])
samples={s:read(data/(s+'.jsonl')) for s in splits}
houses={s:{r['house_id'] for r in rows} for s,rows in samples.items()}
assert len(set.union(*houses.values()))==sum(map(len,houses.values()))==1500
index={r['id']:r for rows in samples.values() for r in rows}
assert len(index)==3900
cal={r['house_id'] for r in read(system/'calibration.jsonl')}
train=read(system/'train.jsonl')
assert len(cal)==40 and len(train)==3180 and not cal.intersection(r['house_id'] for r in train)
display(pd.DataFrame([dict(выборка=s,квартир=len(houses[s]),пар=len(samples[s]),окна_X=v['window_x']['frames'],окна_Y=v['window_y']['frames'],двери_X=v['door_x']['frames'],двери_Y=v['door_y']['frames']) for s,v in val['splits'].items()]))
display(pd.DataFrame([v['types'] for v in val['splits'].values()],index=splits).fillna(0).astype(int))
print('Доля мебели, квантили 0, 10, 50, 90, 100%',np.round(val['summary']['mask_p0_10_50_90_100'],3))
print('Максимальная медианная ошибка высоты пола, мм',round(1000*val['max_floor_median_m'],3))
preview=Image.open(data/"preview.jpg")
preview.thumbnail((1200,1200))
display(preview)
""")
md("""
Слева направо — X, Y, маска добавленных предметов, глубина X и Y от 0 до 8 м, Canny, разметка архитектуры. Пурпурные участки на глубине означают отсутствие измерения. В таблице учитывается проекция площадью от 3% с видимостью от 50%. Стартовый фильтр использовал площадь охватывающего прямоугольника. Поэтому в более строгой сводке видны 99 из 100 целевых дверей.

Для каждой пары проверены типы, хеши, номера экземпляров, воспроизводимость Canny и фоновая глубина. Нулевую глубину исключаем. Пересечений квартир и копий RGB между частями нет. Тестовые изображения не участвовали в настройке.
""")
code("""
sample=samples['train'][0]
record=json.loads((data/sample['geometry']).read_text())
frame=record['frames'][sample['view']]
for k in frame['files']:
    assert sha(data/sample[k])==frame['sha256'][k]
mask=np.array(Image.open(data/sample['mask_y']))>0
inst=np.array(Image.open(data/sample['instances_y']))
z0,z1=[np.array(Image.open(data/sample[s]),dtype='int32') for s in ('depth_x','depth_y')]
assert np.array_equal(mask,inst>0) and np.abs(z0[~mask]-z1[~mask]).max()<=1
print('Проверена одна пара',sample['room_type'],z0.shape,'· площадь пола',round(record['floor_area_m2'],1),'м²')
""")
md(r"""
## 2. Что обучалось

В основе — [SD 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) и парная схема [InstructPix2Pix](https://github.com/huggingface/diffusers/blob/main/examples/instruct_pix2pix/train_instruct_pix2pix.py). Замороженный VAE кодирует X и Y. Латенты масштабируются одинаково с коэффициентом 0,18215. Для случайного шага $t$ обучаем предсказание шума

$$z_t=\sqrt{\bar\alpha_t}\,z_Y+\sqrt{1-\bar\alpha_t}\,\epsilon, \qquad L=\mathbb E\|\epsilon-\epsilon_\theta([z_t,z_X],t,c)\|^2.$$

Цель планировщика — epsilon. Первые четыре канала входной свёртки и bias перенесены из SD, четыре новых канала инициализированы нулями. Обновлялись входная проекция и LoRA ранга 16 на Q, K, V и выходе attention. Итого 3 212 096 обучаемых параметров. AdamW, шаг 0,0001, BF16, batch 8 с последним неполным батчем. Текстовый энкодер, VAE, прочие параметры U-Net и ControlNet заморожены.

**A** получает X и текст. В **B** добавляется оценка обратной глубины DPT из X, в **C** контуры X после размытия 5 × 5 с σ 1,1 и Canny 30/85. **D** получает обе карты. ControlNet обрабатывает только четыре канала текущего зашумлённого латента. Остатки соответствующих блоков умножаются на силу карты один раз и суммируются. U-Net получает восемь каналов. Генерация начинается с общего для всех режимов шума. DDIM, 25 шагов, guidance 1. У базовой img2img до обучения strength 0,75 и контроль 0,7. Её отличие от редактора включает смену архитектуры, старта денойзинга и подбор силы контроля.
""")
md(r"""
## 3. Проверка измерителей и протокол

В калибровку вошли 40 квартир с минимальными SHA-256 идентификатора, все 120 видов исключены из обучения. Проверяем X, Y, сдвиги X вправо и локальное увеличение глубины в 1,5 раза в центральном квадрате 256 × 256.

**Границы.** Извлекаем однопиксельные семантические границы до исключения мебели. На Ŷ определяем предметы заново через OneFormer ADE20K. Расширяем маску на 6 пикселей. Precision показывает, какая доля предсказанных граничных пикселей имеет эталонный в радиусе 5 пикселей. Recall проверяет обратное направление. $F_1=2PR/(P+R)$. Пропуск видимой границы и лишний класс получают 0. Полностью скрытый класс не оценивается. Повторяем измерение на общей видимой области четвёрки.

**Глубина.** Независимая Depth Anything V2 Small оценивает обратную глубину. Робастно подбираем масштаб и сдвиг к $1/d_X$ на половине фона, разбитого на шахматные квадраты 16 × 16. На остальных квадратах считаем $\mathrm{AbsRel}=\operatorname{mean}(|d-d_X|/d_X)$ после обратного преобразования, только для валидных лучей. Такое выравнивание не подтверждает физический масштаб.

**Мебель.** Детектор должен найти хотя бы 2,5% площади подходящего класса. У спальни это кровать, у столовой стол или стул, у гостиной диван или кресло, у смешанной комнаты любая из двух групп. Если средняя абсолютная разница с X меньше 1% диапазона RGB, результат считается копией. Правдоподобие предметов требует отдельного просмотра.
""")
code("""
calibration=pd.read_csv(run/'calibration.csv',index_col=0)
display(calibration.loc[['X','Xdx3','Xdx5','Xdx10','Xdx20','Y','depth_exact','depth_local']].round(4))
display(pd.read_csv(run/'calibration_objects.csv').round(3))
print('Полярность DPT на 20 исходных видах, медианная корреляция с обратной глубиной 0,980.')
""")
md("""
У X исходный Boundary F1 равен 0,659, далеко от цели 0,85. При сдвиге на 20 пикселей он падает до 0,359. Направление изменения осмысленно, но измеритель часто пропускает рамы. На Y IoU маски предметов 0,828, детектор меблировки срабатывает на 104 из 120 эталонов. Для X он правильно отклоняет все копии. Ошибка глубины на X и Y ниже 0,10. Пороги оставлены без изменения. Особенно осторожно трактуем окна, двери и абсолютный уровень меблировки.

Главный критерий улучшения — нижняя граница 95% интервала D−A по Boundary F1 выше нуля. Для улучшения глубины верхняя граница разницы AbsRel должна быть ниже нуля. Для общей успешности требуются меблировка от 90% и нижняя граница разницы человеческих оценок реалистичности выше −0,2. Нет достаточных оснований объявлять успех, если измеритель ненадёжен.
""")
md("""
## 4. Обучение и выбор режима

В техническом тесте D с нулевыми коэффициентами совпал с A, обе карты при ненулевых коэффициентах изменяли результат. После перезагрузки предсказание шума совпало точно. На 16 парах за 100 шагов проверяем реакцию на перестановку X при фиксированном шуме. Основной запуск начинается заново.

На validation фиксируем 16 квартир и один ракурс каждой с seed 17. Выбираем общую эпоху по A. Среди достигших 90% меблировки максимизируем Boundary F1, при равенстве минимизируем AbsRel. Если таких нет, сначала максимизируем долю меблировки. Тем же правилом настраиваем B и C отдельно. В D используем обе выбранные силы без дополнительного поиска.
""")
code("""
editor=system/'editor'
training=pd.DataFrame(read(editor/'main/training.jsonl')).dropna(subset=['loss'])
overfit=pd.DataFrame(read(editor/'overfit/training.jsonl')).dropna(subset=['matched'])
print('Проверка замены X')
display(overfit[['step','matched','swapped']].round(5))
bench=pd.DataFrame(read(editor/'benchmark/training.jsonl')).dropna(subset=['loss']).tail(100)
print('100 шагов после прогрева, с',round(bench.seconds.sum(),2))
assert len(training)==1194 and np.isfinite(training[['loss','grad_norm','lr']]).all().all()
display(training.groupby('epoch').agg(loss=('loss','mean'),норма=('grad_norm','mean'),шаги=('step','size'),секунды=('seconds','sum'),память_МиБ=('peak_mib','max')).round(4))
search=pd.concat([pd.read_csv(run/f'selection_{m}.csv') for m in 'ABC'],ignore_index=True)
display(search.round(4))
epochs=search[search['mode']=='A']
fig,axes=plt.subplots(1,3,figsize=(12,3.3),layout='constrained')
axes[0].plot(training.step,training.loss,alpha=.16,color=colors[0])
axes[0].plot(training.step,training.loss.rolling(55).mean(),color=colors[1])
axes[0].set(xlabel='Шаг',title='MSE и среднее за 55 шагов')
for ax,col,title in zip(axes[1:],['bf1','furnished'],['Boundary F1','Доля меблировки']):
    ax.plot([1,2,3],epochs[col],marker='o',color=colors[3])
    ax.set(title=title+' на validation',xlabel='Эпоха',xticks=[1,2,3],ylim=(0,1))
axes[2].axhline(.9,ls='--',color=colors[2])
plt.show()
""")
md("""
На H100 80 ГБ полный запуск обучения занял 2 мин 43 с, из них 146 с ушло на цикл оптимизации. Генерация на двух тестах и потоковая оценка на четырёх H100 заняли 10 мин 45 с с момента старта. На малом наборе при перестановке X ошибка после 100 шагов выросла с 0,0976 до 0,1043. Зависимость от X есть, но полного запоминания малой выборки не наблюдается. Потери снижаются, а доля меблировки к третьей эпохе падает до 5/16. Ни одна эпоха не достигает 90%. По запасному правилу выбрана первая с 14/16. Сила 0,4 у каждой карты выбрана по тому же правилу. Коэффициенты 0,7 и 1,0 не дали ни одного срабатывания детектора подходящей мебели. Это тревожный результат даже с учётом пропусков детектора.
""")
code("""
key=['bf1','absrel','furnished','quality','visible','seconds','peak_mib']
dev=raw[raw.split.isin(['baseline','adapted','oracle'])]
display(dev.groupby(['split','mode'])[key].mean().round(4))
assert all(set(g.id)==set(read_row['id'] for read_row in read(system/'validation.jsonl')) for _,g in dev.groupby('split'))
print('Перезагрузка LoRA и conv_in, максимальное отклонение RGB')
reloaded=np.array(Image.open(system/'reload.png'),dtype=int)
reference=run/'adapted'/read(system/'validation.jsonl')[0]['id']/'17/D.png'
delta=np.abs(reloaded-np.array(Image.open(reference))).max()
print(delta)
assert delta==0
""")
md("""
На validation до адаптации в A детектор нашёл мебель на одном изображении из 16. После адаптации на тех же входах доля выросла, но планировка в A часто изменилась. Строки oracle показывают отдельную проверку с истинной обратной глубиной X вместо DPT. В B значение AbsRel стало меньше, в D больше. Проблема пустых выходов в D сохранилась.
""")
md("""
## 5. Сравнение на закрытых выборках

Каждая четвёрка получает одинаковые X, инструкцию и начальный шум. Меняется только набор карт. В таблице quality — косвенная эстетическая оценка, seconds — время денойзинга с декодированием на кадр внутри батча, peak_mib — пик выделенной памяти с резидентными моделями. Сначала усредняем три повтора и виды внутри квартиры, затем квартиры. Для разниц берём полные четвёрки с измеренным признаком и 5 000 раз выбираем квартиры с возвращением. Интервал ограничен 2,5-м и 97,5-м процентилями. Он характеризует разброс между квартирами при данных seed.
""")
code("""
tests=['test','test_openings']
sets={s:raw[raw.split==s].copy() for s in tests}
measures=key+['common_bf1','common_absrel','common_visible','depth_coverage','bf1_present']
cached=pd.read_csv(run/'summary.csv')
for name,df in sets.items():
    verify_set(df.to_dict('records'),[r['id'] for r in samples[name]],cfg['seeds'],'ABCD')
    print(name,len(df),'изображений, квартир',df.house_id.nunique())
    means=summarize(df,measures)
    saved=cached[(cached.split==name)&(cached.group=='all')].set_index('mode')
    np.testing.assert_allclose(means[measures],saved.loc[means.index,measures],atol=1e-8,equal_nan=True)
    display(means[measures].round(4))
    display(means[[k+'_houses' for k in ['bf1','absrel','common_bf1','common_absrel']]])
print('Ошибки генерации',len(json.loads((system/'errors.json').read_text())))
""")
code("""
columns=['bf1','absrel','furnished','quality','common_bf1','common_absrel']
contrasts=pd.concat([paired(df,[k for k in fields+['seconds','peak_mib'] if k in df]).assign(split=s) for s,df in sets.items()])
stored=pd.read_csv(run/'contrasts.csv')
pairs=['split','metric','contrast']
compare=contrasts.merge(stored[stored.group=='all'],on=pairs,suffixes=('','_saved'),validate='one_to_one')
assert len(compare)==len(contrasts)==len(stored[stored.group=='all'])
for k in ['delta','low','high','houses','quartets']:
    np.testing.assert_allclose(compare[k],compare[k+'_saved'],atol=1e-8)
display(contrasts[(contrasts.contrast=='D-A')&contrasts.metric.isin(columns)].round(4))
fig,axs=plt.subplots(2,3,figsize=(12,5.6),layout='constrained')
for row,name in enumerate(tests):
    for ax,k in zip(axs[row],columns[:3]):
        d=contrasts[(contrasts.split==name)&(contrasts.metric==k)]
        ax.axvline(0,color='#94a3b8',lw=1)
        ax.hlines(d.contrast,d.low,d.high,color=colors[1],lw=2)
        ax.scatter(d.delta,d.contrast,color=colors[3],s=22)
        ax.invert_yaxis()
        ax.set_title(name+' · '+k)
plt.show()
""")
md("""
Взаимодействие D−B−C+A показывает, насколько эффект двух карт отличается от суммы одиночных эффектов. Для AbsRel лучше отрицательные разницы. Для Boundary F1 и доли меблировки лучше положительные. Интервалы дополнительных сравнений не корректировались на множественные проверки.
""")
code("""
for name,df in sets.items():
    print(name)
    display(df.groupby('mode')[['bf1','absrel','common_bf1','common_absrel']].count())
    display(df.groupby(['house_id','mode'])[['floor_f1','wall_f1','window_f1','door_f1','door_occlusion']].mean().groupby('mode').mean().round(3))
    for k in ['window','door']:
        display(pd.crosstab(df['mode'],df[k+'_status']))
groups=cached[~cached.group.eq('all')&cached.split.isin(tests)]
display(groups.pivot(index=['split','group'],columns='mode',values=['bf1','furnished']).round(3))
""")
md("""
В таблицах visible означает, что измеритель выделил границу, missing — пропуск видимой границы, hidden — полное перекрытие по оценке маски. Extra показывает лишний класс, absent — его отсутствие с обеих сторон. Определение перекрытия зависит от сегментатора. По одному статусу нельзя надёжно отличить пропуск детектора от пропавшего в генерации окна.
""")
from notebook_end import finish
finish(md,code)
path=Path('interior_controlnet.ipynb')
nb.validate(book)
NotebookClient(book,timeout=240,kernel_name='python3',allow_errors=False).execute()
nb.validate(book)
nb.write(book,path)
html,_=HTMLExporter(exclude_input_prompt=True,exclude_output_prompt=True).from_notebook_node(book)
path.with_suffix('.html').write_text(html)
