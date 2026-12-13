def finish(md,code):
    md("""
## 6. Что видно на изображениях

Первые два листа взяты из заранее отобранных по хешу квартир для слепого просмотра. Номера строк заданы без ранжирования по метрике, seed 17. Слева направо — пустая комната, одна эталонная расстановка, редактор без карт, с глубиной, с контурами и с обеими картами.
""")
    code("""
from gallery import gallery

needed=set()
def show_rows(name,rows,seed=17):
    for r in rows:
        needed.update(data/r[k] for k in ['x','y'])
        needed.update(run/name/r['id']/str(seed)/(m+'.png') for m in 'ABCD')
    display(gallery(rows,name,seed,side=182))

for name,positions in zip(tests,[[1,2,3],[0,2,3,5]]):
    chosen=read(system/(name+'_blind.jsonl'))
    print(name)
    show_rows(name,[chosen[i] for i in positions])
""")
    md("""
В первой спальне режима A появилась кровать, но плоскость стены изменилась и возникло остекление слева. Во второй спальне C и D удерживают окно слева и линию пола, а кровати нет. В гостиной у A стол с неясными опорами. На специальном тесте в третьей строке окно у дальней стены стало похоже на дверь. Один и тот же seed в A даёт похожие синие стены и оранжевые двери в разных квартирах. Это признак слабой зависимости от X. Эти наблюдения принадлежат агенту и не заменяют слепую оценку.

Следующие две четвёрки выбраны уже после расчёта метрик. В первой ищем максимальный F1 у D среди кадров со срабатыванием детектора мебели. Во второй берём самое сильное падение F1 у D относительно A. Оба примера иллюстративны.
""")
    code("""
ordinary=sets['test']
wide=ordinary.pivot(index=['id','seed'],columns='mode',values='bf1')
ok=ordinary[(ordinary['mode']=='D')&ordinary.furnished].sort_values('bf1',ascending=False)
cases=[(ok.iloc[0].id,int(ok.iloc[0].seed)),(wide.D-wide.A).idxmin()]
for sid,seed in cases:
    show_rows('test',[index[sid]],seed)
    display(ordinary[(ordinary.id==sid)&(ordinary.seed==seed)].set_index('mode')[key[:5]].round(3))
""")
    md("""
Во втором примере исчезла светлая область окна. На первом изображении D с высоким F1 поверхность внизу кадра можно принять за покрывало. Проверим, насколько часто встречаются такие случаи.
""")
    code("""
test_rows=raw[raw.split.isin(tests)]
hits=test_rows[test_rows.furnished & (test_rows.bf1>=.85)]
print('Порог мебели и границ одновременно',len(hits),'из',len(test_rows),'· квартир',hits.house_id.nunique())
for _,r in hits.iterrows():
    print(r['mode'],r.seed,'· F1',round(r.bf1,3),'· AbsRel',round(r.absrel,3))
    diagnostic_path=system/'metrics'/r.split/r.diagnostics
    needed.add(diagnostic_path)
    display(Image.open(diagnostic_path).resize((1088,272),Image.Resampling.LANCZOS))
positive=test_rows[test_rows.furnished & (test_rows['mode']=='D')]
sheet=Image.new('RGB',(960,240*((len(positive)+3)//4)),'#122537')
for i,path in enumerate(positive.path):
    needed.add(Path(path))
    sheet.paste(Image.open(path).resize((240,240)),(i%4*240,i//4*240))
print('Все положительные решения детектора в D на двух тестах')
display(sheet)
""")
    md("""
Два срабатывания с высоким F1 получены в одной квартире в C и D. На второй панели видна предсказанная маска предметов. В обоих случаях рисунок внизу продолжается до стен. Уверенно различить кровать нельзя. На листе из 11 срабатываний D различимы два похожих на диваны объекта справа в верхнем ряду. На нескольких других изображениях детектор, вероятно, реагирует на фактуру пола. Поэтому даже положительное решение не гарантирует, что задача решена. Результаты просмотра агентом не меняют численные метрики.
""")
    md(r"""
## 7. Можно ли судить о размерах мебели?

Для проверки камеры нужно не менее 96 видимых пикселей границы каждого из классов пола и стен и recall от 0,4 по обоим классам. На связных компонентах кроватей, диванов и столов ищем нижние контакты с полом. Убираем мелкие, обрезанные и неустойчивые компоненты. Измеряется расстояние между двумя кандидатами на опоры. Оно может отличаться от полного размера вещи.

Для пикселя $(u,v)$ вычисляем направление $r=R[(u-c_x)/f_x,(v-c_y)/f_x,1]^T$ и точку $P=E+r(h_{floor}-E_y)/r_y$. Камера E должна быть выше пола, $r_y$ не больше −0,1. Смещаем точки на 3 пикселя и отклоняем результат при изменении длины более чем на 20%. На Y сопоставляем компоненту с экземпляром того же класса при IoU от 0,35 и сравниваем с проекцией габаритного параллелепипеда на ось измерения.

Проверяем попадание отрезка в полигон пола с допуском 5 см, пересечение отрезков и близость к дверям менее 40 см. Опорный диапазон категории идёт от пятого процентиля короткой стороны до 95-го процентиля диагонали калибровочных предметов. Размеры расстановки Y не используются как размеры предметов Ŷ.
""")
    code("""
objects=pd.read_csv(run/'dimensions.csv')
candidates=objects[objects.split.isin(tests)&objects.kind.notna()]
accepted=candidates[candidates.status=='ok']
gt=pd.DataFrame(read(system/'metrics/calibration/objects.jsonl'))
matched=gt[(gt['mode']=='Y')&gt.rel_error.notna()]
print('Контроль на Y, измерено и сопоставлено',len(matched),'из 333, медианная ошибка',f'{matched.rel_error.median():.1%}')
display(matched.groupby('kind').agg(смещение_м=('span_m','mean'),эталон_м=('gt_span_m','mean')).assign(
    смещение_м=lambda x:x.смещение_м-x.эталон_м).round(3))
print('Тесты, измерено',len(accepted),'из',len(candidates),'компонент')
display(pd.crosstab([candidates.split,candidates['mode']],candidates.status))
display(raw[raw.split.isin(tests)].groupby(['split','mode'])[['detected_n','measured_n','outside_n','out_of_range_n','near_door_n','support_crossing_n']].sum())
display(accepted[['split','mode','kind','span_m','sensitivity_m','inside','door_distance_m','out_of_range','scale_source']].head(12).round(3))
""")
    md("""
На обоих тестах измерены 15 из 1 859 компонент. Десять отрезков вышли за границы пола с учётом допуска. По одному разу сработали признаки близости к двери и выхода за диапазон размеров. Это поводы для проверки, а не установленные нарушения. Объект, закрывающий дверь на изображении, может находиться далеко от неё. На калибровке ошибки диванов и столов превышают допуск 15%. Даже для кроватей совпадение двух точек с основанием не гарантировано. Восстановить полный полигон по двум точкам нельзя. Вывод о физической совместимости мебели с помещением остаётся неопределённым.

На изображениях ниже слева видны оранжевые линии эталона и голубые линии предсказания, белым отмечены совпадения. Зелёный отрезок соединяет найденные опоры. Далее идут маска предметов, обратная глубина и относительная ошибка от синего к красному с насыщением при 50%. Чёрный означает пропуск. Карта ошибок показывает весь валидный фон, численная оценка использует только отложенные участки.
""")
    code("""
def diagnostic(stage,sid,seed,m):
    path=system/'metrics'/stage/'diagnostics'/sid/str(seed)/(m+'.png')
    needed.add(path)
    print(stage,m)
    display(Image.open(path).resize((1088,272),Image.Resampling.LANCZOS))

diagnostic('calibration',matched.iloc[0].id,0,'Y')
obj=accepted.iloc[0]
diagnostic(obj.split,obj.id,int(obj.seed),obj['mode'])
for m in 'AD':
    diagnostic('test',*cases[0],m)
""")
    md("""
## 8. Реалистичность и вычислительная стоимость

Для 12 квартир из каждого теста отобраны четыре результата с seed 17. В офлайн-анкете 96 изображений со скрытыми режимами, порядок перемешан. Два вопроса касаются фотореализма по шкале 1–5 и выполнения инструкции. Откройте `runs/main/blind/index.html`, сохраните заполненный `ratings.csv` рядом с ним и повторно выполните ячейку. Ключ хранится отдельно. Ниже автоматическая оценка DDPO на признаках CLIP отражает эстетические предпочтения модели. Это другая шкала, к ней нельзя применять границу −0,2.
""")
    code("""
path=run/'blind/ratings.csv'
if path.exists():
    answers=ratings(pd.read_csv(system/'blind_key.csv',dtype={'token':str}),pd.read_csv(path,dtype={'token':str}))
    for s,grp in answers.groupby('split'):
        print(s)
        display(paired(grp,['realism','instruction']).round(3))
else:
    print('Человеческих оценок нет. Неухудшение реалистичности не проверено.')
fig,axes=plt.subplots(1,3,figsize=(12,3),layout='constrained')
for ax,k,title in zip(axes,['quality','seconds','peak_mib'],['Эстетика DDPO','Секунды на кадр','Память, МиБ']):
    d=ordinary.groupby('mode')[k].mean()
    ax.bar(d.index,d,color=colors)
    ax.set_title(title)
    ax.bar_label(ax.containers[0],fmt='%.3f' if k=='seconds' else '%.2f')
    ax.set_ylim(0,d.max()*1.2)
plt.show()
""")
    md("""
## 9. Вывод

Оцениваем разницу с редактором без карт на тех же квартирах. Указанные интервалы относятся к автоматическим измерителям.
""")
    code("""
for name,df in sets.items():
    result=contrasts[(contrasts.split==name)&(contrasts.contrast=='D-A')].set_index('metric')
    print(name)
    for k in ['bf1','absrel','common_bf1','common_absrel','furnished']:
        v=result.loc[k]
        print(f'{k:16} {v.delta:+.3f}  95% ДИ [{v.low:+.3f}, {v.high:+.3f}]')
    print('Меблировка по режимам',df.groupby('mode').furnished.mean().map('{:.1%}'.format).to_dict())
    print('Доля кадров с мебелью и F1 ≥ 0,85', (df.furnished & (df.bf1>=.85)).groupby(df['mode']).mean().to_dict())
""")
    md("""
**Сохраняется ли геометрия?** На тесте проёмов у D средний F1 для группы окон 0,589, для группы дверей 0,501. Это среднее по всем семантическим классам в этих комнатах. Две карты лучше всего удерживают границы и глубину по автоматическим метрикам. Выигрыш виден и при сравнении на общем фоне. Семантический измеритель пропускает даже настоящие проёмы, поэтому величину выигрыша нельзя напрямую переводить в вероятность сохранения окна или двери.

**Получилась ли меблировка?** На основном тесте детектор сработал в 286 из 600 случаев A и всего в 6 из 600 случаев D. Ни один режим не прошёл порог. В A мебель появляется чаще, но редактор нередко перестраивает саму комнату. Карты помогают воспроизвести пустую геометрию и одновременно подавляют появление предметов. Наблюдаемый выигрыш не подтверждает гипотезу о сохранении планировки при сопоставимой успешности меблировки.

**Реалистичность, размеры и перенос.** Человеческих оценок в исходном запуске нет. Данных для вывода о физическом размещении и проверенного набора реальных фото нет. Тест относится к одному редактору, синтетическому домену и трём общим seed. Следующая проверка — на validation варьировать момент отключения контроля и зависимость от X. Подбирать параметры по этим тестам нельзя.

## 10. Повторный запуск

Команды от загрузки данных до пересчёта приведены в README. Ниже дополнительный GPU-пример с LoRA и входной проекцией. Он проверен отдельно на полном окружении с весами моделей. Обычный запуск отчёта только проверяет сохранённый результат. Пример использует тот же батч, что и при генерации.
""")
    code("""
RUN_GPU=False
if RUN_GPU:
    from scripts.study.package_editor import example
    image=example()
    assert np.array_equal(np.array(image),np.array(Image.open(reference)))
    display(image)
else:
    print('Пересчёт отчёта завершён. Использованы сохранённые результаты.')
import os
if os.getenv('RECORD_REPORT')=='1':
    (system/'report_files.json').write_text(json.dumps(sorted(map(str,needed))))
""")
