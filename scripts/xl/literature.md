## Связанные работы

**Меблировка по фотографии.** Pang и соавторы [1] ставят задачу обставить пустую комнату по одному снимку. Пользователь задаёт список предметов и их расположение. В нашем сценарии к снимку прилагается только задание по типу комнаты. Поэтому выбор места для дивана или кровати сам становится частью задачи. Ошибка на этом этапе может перекрыть проход даже при правдоподобном изображении мебели.

**Локальное редактирование.** Rombach и соавторы [2] переносят диффузионный процесс в сжатое представление изображения. В SDXL [3] увеличена сеть U-Net и добавлен второй текстовый энкодер. Версия SDXL Inpainting [4] получает девять каналов. Четыре описывают зашумлённое изображение, ещё четыре кодируют исходный кадр со скрытой областью правки, один задаёт маску. Мы используем эту маску, чтобы ограничить изменение комнаты. Для дообучения переносим идею LoRA [5] на слои внимания U-Net. Для каждой выбранной проекции при фиксированных исходных весах обучаются две матрицы, произведение которых задаёт поправку малого ранга.

**Геометрия комнаты.** ControlNet [6] передаёт генератору пространственные подсказки, например контуры сцены или карту глубины. Для меблировки возникает конфликт. Например, на снимке видна граница стены и пола. Диван должен закрыть её в пределах своего силуэта, сохранив по бокам. Если потребовать воспроизвести всю линию, редактору может оказаться проще оставить стену пустой. Поэтому мы отдельно проверяем появление мебели и сохранение видимых границ. Сравнение режимов с глубиной, контурами и обеими картами показывает вклад каждого условия при одном редакторе.

**Парные данные.** В 3D-FRONT [7] заданы планировки и размещение предметов. Из 3D-FUTURE [8] берём модели мебели с текстурами. При повторном рендере фиксируем камеру и меняем состав сцены. Так можно измерить, насколько сама процедура оценки чувствительна к появлению предметов при заведомо неизменной архитектуре.

**Измерители.** OneFormer [9] с классами ADE20K [10] выделяет пол, стены, проёмы и мебель. Ошибка сегментации окна влияет и на выбор места, и на измерение сохранности окна. DPT [11] даёт относительную глубину для управления. ZoeDepth [12] объединяет обучение относительной и метрической глубины. Его оценка масштаба на новых сценах требует проверки по рендеру. LPIPS [13] сравнивает изображения по признакам нейросети. Низкое расстояние до пустого кадра возможно и при полном отсутствии правки. SigLIP [14] сопоставляет изображение с текстом. Соответствие описанию дивана само по себе не подтверждает реалистичность его ножек или тени.

**Условия использования.** Соглашения Tao Bao для 3D-FRONT и 3D-FUTURE [15], [16] ограничивают использование научными исследованиями. Запрещены передача самих наборов третьим лицам, коммерческое применение данных, производных работ и результатов, а также предоставление на их основе внешних сервисов. При сообщении результатов требуется атрибуция, при передаче производных работ нужно сохранить соглашения и обеспечить соблюдение их условий. В карточке SDXL Inpainting [4] указано исследовательское назначение. При распространении модели и её модификаций CreativeML Open RAIL++-M [17] требует передать лицензию, сохранить применимые уведомления и ограничения использования, отметить изменения.

## Литература

[1] H.-W. Pang и др. Neural Scene Decoration from a Single Photograph. Препринт, 2021. [arXiv:2108.01806](https://arxiv.org/abs/2108.01806).

[2] R. Rombach и др. High-Resolution Image Synthesis with Latent Diffusion Models. Препринт, 2021. [arXiv:2112.10752](https://arxiv.org/abs/2112.10752).

[3] D. Podell и др. SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis. Препринт, 2023. [arXiv:2307.01952](https://arxiv.org/abs/2307.01952).

[4] Diffusers. [SD-XL Inpainting 0.1 Model Card](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1).

[5] E. J. Hu и др. LoRA: Low-Rank Adaptation of Large Language Models. Препринт, 2021. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685).

[6] L. Zhang, A. Rao, M. Agrawala. Adding Conditional Control to Text-to-Image Diffusion Models. Препринт, 2023. [arXiv:2302.05543](https://arxiv.org/abs/2302.05543).

[7] H. Fu и др. 3D-FRONT: 3D Furnished Rooms with layOuts and semaNTics. Препринт, 2020. [arXiv:2011.09127](https://arxiv.org/abs/2011.09127).

[8] H. Fu и др. 3D-FUTURE: 3D Furniture shape with TextURE. Препринт, 2020. [arXiv:2009.09633](https://arxiv.org/abs/2009.09633).

[9] J. Jain и др. OneFormer: One Transformer to Rule Universal Image Segmentation. Препринт, 2022. [arXiv:2211.06220](https://arxiv.org/abs/2211.06220).

[10] B. Zhou и др. Semantic Understanding of Scenes through the ADE20K Dataset. Препринт, 2016. [arXiv:1608.05442](https://arxiv.org/abs/1608.05442).

[11] R. Ranftl, A. Bochkovskiy, V. Koltun. Vision Transformers for Dense Prediction. Препринт, 2021. [arXiv:2103.13413](https://arxiv.org/abs/2103.13413).

[12] S. F. Bhat и др. ZoeDepth: Zero-shot Transfer by Combining Relative and Metric Depth. Препринт, 2023. [arXiv:2302.12288](https://arxiv.org/abs/2302.12288).

[13] R. Zhang и др. The Unreasonable Effectiveness of Deep Features as a Perceptual Metric. Препринт, 2018. [arXiv:1801.03924](https://arxiv.org/abs/1801.03924).

[14] X. Zhai и др. Sigmoid Loss for Language Image Pre-Training. Препринт, 2023. [arXiv:2303.15343](https://arxiv.org/abs/2303.15343).

[15] Tao Bao (China) Software. [3D-FRONT Data Sets Use License Agreement](https://kaldir.vc.in.tum.de/panoptic_reconstruction/front3d-tos.pdf), §§ 3.2–3.3.

[16] Tao Bao (China) Software. [3D-FUTURE Data Sets Use License Agreement](https://terms.aliyun.com/legal-agreement/terms/suit_bu1_ali_cloud/suit_bu1_ali_cloud202004171628_60052.html), §§ 3.2–3.3.

[17] Stability AI. [CreativeML Open RAIL++-M License](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md), 26.07.2023, раздел III.
