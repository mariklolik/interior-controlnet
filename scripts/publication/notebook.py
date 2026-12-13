from pathlib import Path
import json
import nbformat as nb
from nbclient import NotebookClient
from nbconvert import HTMLExporter
from scripts.publication.stats import paper


def check(book):
    nb.validate(book)
    code=[c for c in book.cells if c.cell_type=='code']
    assert len(code)>7 and all(c.execution_count and c.outputs for c in code)
    assert all(o.output_type!='error' for c in code for o in c.outputs)
    assert sum('image/png' in o.get('data',{}) or 'image/jpeg' in o.get('data',{}) for c in code for o in c.outputs)>=6


def build():
    meta={'kernelspec':dict(name='python3',language='python',display_name='Python 3')}
    book=nb.v4.new_notebook(metadata=meta)
    def md(s):
        book.cells.append(nb.v4.new_markdown_cell(s.strip()))
    def code(s):
        book.cells.append(nb.v4.new_code_cell(s.strip()))
    md("""# Как добавить мебель и сохранить планировку
Группа 6 · Mark Kashirskiy · эксперимент XL01

По пустой комнате X и типу помещения строим визуализацию Ŷ. Эталон Y показывает одну возможную обстановку. Диван может стоять в другом месте. Поэтому сравниваем видимые поверхности с X и отдельно проверяем появление мебели. Основной вопрос — помогают ли глубина и контуры вместе. Второй вопрос — что дала парная адаптация.

Выполнение по умолчанию использует только файлы научного комплекта и CPU. Для запуска с нуля команды приведены ниже.""")
    code("""from pathlib import Path
from hashlib import sha256
import sys, json, yaml
import pandas as pd
import numpy as np
from IPython.display import display, Image
root=next(p for p in (Path.cwd(),*Path.cwd().parents) if (p/'scripts/publication/stats.py').is_file())
sys.path.insert(0,str(root))
from scripts.publication.stats import check, summary, estimates
from scripts.publication.charts import draw
p=root/'reports/xl01/paper'
def read(name):
    return pd.read_csv(p/(name+'.csv'))
def show(name):
    display(Image(filename=str(p/name),width=1040))
def doc(name):
    return json.loads((p/name).read_text())
cfg=yaml.safe_load((p/'final_config.yaml').read_text())
assert sha256((p/'protocol.yaml').read_bytes()).hexdigest()==cfg['protocol']
print('SHA-256 весов',cfg['weights'])
print('Контрольный пример воспроизведён',all(r['out_equal'] and r['raw_equal'] for r in doc('isolation.json')['rows']))""")
    md("""## Как устроены пары
3D-FRONT даёт планировку, 3D-FUTURE — текстурированную мебель. Трассировка из одной камеры даёт два RGB, глубину вдоль оптической оси и маски видимости. Исходная независимая сборка содержит 3 900 пар. Прежние тестовые квартиры исключены из проверки. Новый тест состоит из 100 квартир, на каждую приходится один ракурс.

Из 2 880 видов 960 квартир оставлены только группы без явных перекрытий и обрезки главного предмета. В калибровке 120 пар из 40 отдельных квартир, в validation 200 пар из 100. На первом рисунке показаны исходная пара, маска и условия, на втором три локальные обучающие цели.""")
    code("""pairs=pd.read_json(p/'training_pairs.jsonl',lines=True)
excluded=pd.read_json(p/'excluded.jsonl',lines=True)
assert len(pairs)+len(excluded)==2880 and pairs.house_id.nunique()==518
print(len(pairs),'пар,',pairs.house_id.nunique(),'квартир после фильтра')
display(pairs.room_type.value_counts(),excluded.reason.value_counts())
show('inputs.jpg')
show('pairs.jpg')""")
    md(r"""## Редактор и обучение
Для каждой выбранной группы предметов расширяем выпуклую оболочку и переносим их видимые пиксели с локальной тенью в X. На инференсе M строится из X по сегментации пола и расположению проёмов. Защищаем проходы и отказываемся при нехватке места.

В VAE кодируются локальная цель T и X со скрытой M. В девять каналов U-Net входят четыре канала $z_t=\sqrt{\bar\alpha_t}z_T+\sqrt{1-\bar\alpha_t}\epsilon$, один канал M и четыре канала скрытого входа. Для $e=(\epsilon-\epsilon_\theta)^2$ оптимизируем $L=\mathrm{mean}_M(e)+0.1\,\mathrm{mean}_{1-M}(e)$. SDXL Inpainting, LoRA внимания ранга 16, AdamW, эффективный батч 8. Базовые веса заморожены.

### Как выбирали веса
На 12 фиксированных комнатах сравнивали исходный вариант с двумя коэффициентами адаптера. При средней AbsRel до 0,10 выбирали по успеху, затем по классу и меньшей ошибке глубины. При полном равенстве сохраняли ранний шаг. После двух ухудшений остановились.""")
    code("""from tempfile import TemporaryDirectory
from shutil import copyfile
with TemporaryDirectory() as temp:
    temp=Path(temp)
    for name in ['history.jsonl','tuning.csv','test_contrasts.csv']:
        copyfile(p/name,temp/name)
    draw(temp)
    display(Image(filename=str(temp/'training.png'),width=960))
print(doc('summary.json')['total'])
print(doc('best.json'))
display(read('tuning').groupby('tag')[['furnished','success','absrel','seconds']].mean().round(4))""")
    md("""## Протокол и калибровка
Целевой класс должен занимать не менее 2% изменённого кадра при среднем изменении RGB выше 12/255. Автоматический успех дополнительно проверяет защищённые зоны и глубину. Предметы и шестипиксельный запас исключаем из сравнения фона. Boundary F1 объединяет точность и полноту семантических границ с допуском 5 пикселей. Для AbsRel масштабируем независимую глубину ZoeDepth по медиане отношений на половине фона, на другой усредняем абсолютную относительную ошибку.

Даже на Y при известной маске F1 ниже 0,85. Он остаётся диагностикой. Успех требует AbsRel до 0,10. Цель меблировки 90% включает и отказы. Сигнал класса может соответствовать креслу вместо дивана.""")
    code("""display(read('calibration_summary')[['mode','bf1_mean','absrel_mean','furnished_mean']].round(4))
print('Пять фолдов настройки карт')
display(pd.DataFrame(doc('grid.json')['heldout']))
print(cfg['editor'])""")
    md("""## Основной тест
A₀ — исходная модель, A — с единым адаптером. B использует глубину DPT, C использует Canny, D обе карты. До второго этапа денойзинга карты выключены. При включении каждая имеет вес 0,4 и принимает текущие четыре шумных канала. На входе одинаковые X, текст и шум. Широкая маска проверяется только на validation. У всех пяти режимов на тесте локальная маска одинакова.

Усредняем повторы внутри квартиры. Парные интервалы строим по 5 000 выборкам квартир с возвращением. Интервал для D−A должен лежать выше нуля по F1 и ниже нуля по AbsRel. Для меблировки нижняя граница должна быть не ниже −0,05, для оценок людей выше −0,2.""")
    code("""test=read('test')
assert not set(test.house_id)&set(pairs.house_id)
for part,n in [('compare',30),('test',100)]:
    rows=read(part)
    check(rows,n,part)
    table=summary(rows)
    delta=estimates(rows)
    for actual,name in [(table,'summary'),(delta,'contrasts')]:
        pd.testing.assert_frame_equal(actual,read(part+'_'+name),check_dtype=False,atol=1e-8)
    print(part,n,'квартир')
    display(table['mode attempts generated refusals errors hits passes furnished success bf1 absrel seconds'.split()].round(4))
display(delta[delta.metric.isin(['furnished','bf1','absrel','success'])].round(5))
show('effects.png')""")
    md("""### Ограничение маски и покрытия
За пределами M склейка копирует исходные пиксели. Для диагностики сравниваем сырой и итоговый кадры, видимую часть самой маски и общий фон. На отдельной проверке 30 квартир локальная маска снижает частоту попаданий детектора на 40 п.п. по сравнению с широкой. Дополнительная проверка изменённого текста и площади выполняется на первом повторе, в основной тест не входит.""")
    code("""display(table['mode raw_bf1 bf1 visible common_bf1 common_visible common_absrel inside_lpips seam quality'.split()].round(4))
display(read('extra_summary')[['mode','mask_area','furnished','success','bf1','absrel']].round(4))
display(read('subgroups').query("mode in ['A','D']").round(3))
show('ablation.jpg')
show('overlay.jpg')
show('gallery.jpg')""")
    md("""Сверху вниз идут пример по хешу, ближайший к медиане F1, провал и удачный случай. Показан повтор 0. Примеры иллюстрируют расхождения с распознаванием мебели. Выбор иллюстрации не влияет на статистику.""")
    code("""fixture=doc('examples.json')['strong']
row=test.query("house_id==@fixture and mode=='A' and repeat==0").iloc[0]
seed=int(sha256(f'interior-v1|{fixture}|{row.view}|0'.encode()).hexdigest()[:8],16)
assert seed==row.seed and row.outside_equal==1
display(row[['room_type','seed','sha256','bf1','absrel','success']])
show('strong.jpg')""")
    md(r"""## Габариты и размещение
Луч камеры $r=R[(u-c_x)/f_x,(v-c_y)/f_y,1]^T$ пересекает плоскость пола в точке $o+((h-o_y)/r_y)r$. Расстояние между опорами может отличаться от ширины изделия. Оценка 2,61 м и визуальная оценка 1,95 м на одном диване демонстрируют чувствительность к выбору точек. Порог ошибки 15% не пройден на калибровке. Без основания и траектории двери минимальный проход неизвестен.""")
    code("""display(read('calibration_dimensions').round(3),read('calibration_validation_dimensions').round(3))
display(pd.crosstab(read('test_objects')['mode'],read('test_objects').status))
show('support.png')""")
    md("""## Реалистичность и ограничения
Визуальная модель сравнивает пары X и Ŷ первого повтора по форме, опоре и проходу. Это дополнительная автоматическая проверка. Голосов людей при выпуске нет. После получения ответов `python -m scripts.xl.blind import ответы/*.json` на машине организатора обновляет сводку без повторной генерации. Для независимого повторения создаётся своя форма с новым ключом.""")
    code("""visual=pd.read_json(p/'visual.jsonl',lines=True)
display(visual.groupby('mode').pass_visual.agg(['sum','size']))
votes=p.parent/'blind_summary.json'
print(json.loads(votes.read_text()) if votes.exists() else doc('blind_summary.json'))""")
    discussion=json.loads((paper/"discussion.json").read_text())
    md('## Выводы\n'+discussion['RESULT']+'\n\n'+discussion['MAPS']+
       '\n\n'+discussion['GALLERYTEXT']+'\n\nРезультаты на реальных фотографиях остаются за пределами открытого анализа.')
    md('## Воспроизведение\n'+(paper/'RUN.md').read_text())
    return book


if __name__=='__main__':
    book=build()
    NotebookClient(book,timeout=240,kernel_name='python3').execute(cwd=str(paper.resolve()))
    check(book)
    nb.write(book,paper/'interior_controlnet.ipynb')
    html,_=HTMLExporter().from_notebook_node(book)
    assert 'data:image/png;base64,' in html
    (paper/'interior_controlnet.html').write_text(html)
