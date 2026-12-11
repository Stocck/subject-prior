# Code

Код чтения исходных данных SingleWordProductionDutch-iBIDS / NEMAR находится в
`subject_recording.py`. Фильтрация, ресэмплинг и вычисление признаков в него не входят.

Jupyter notebooks используются для примеров и просмотра результатов; логика остаётся в Python-модулях.

Из каталога `code/`:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python inspect_recording.py --output reading_validation.json
jupyter notebook reading.ipynb
```

Для notebook нужен установленный Jupyter Notebook или JupyterLab.
В проверенном окружении использован `/home/stocck/stocck/.venv/bin/python`.

```python
from subject_recording import SubjectRecording

with SubjectRecording.from_folder("data.nemar.org/nm000371/v1.0.2/sub-01") as subject:
    eeg = subject.get_eeg(start_s=10.0, end_s=12.0)
    audio = subject.get_audio(start_s=10.0, end_s=12.0)
    event = next(e for e in subject.events if e.event_type == "word" and e.onset_s > 1)
    trial = subject.get_eeg_by_event(event.event_id, latency_s=-0.1)
```

- `recording="sub-01_task-wordProduction"` явно выбирает запись при неоднозначности.
- `audio_nwb_path=...` задаёт оригинальный NWB при отдельном хранении аудио.
  Для NEMAR автоматически проверяется точный путь в `sourcedata/osf-nrgx6/SingleWordProductionDutch-iBIDS`.
- Независимые методы `get_eeg` / `get_audio` возвращают `SignalSlice(data, timestamps_s, sampling_rate_hz, unit)`.
  EEG: `[channels, time]`, моноаудио: `[time]`, многоканальное аудио: `[channels, time]`.
- Время относительно первого iEEG-сэмпла. Условие среза: `start_s <= t < end_s`.
  Исходные timestamps имеют приоритет над номинальной частотой; LSL-время может быть немонотонным.
  Тогда сохраняется порядок исходных сэмплов, а выбор выполняется по timestamp каждого сэмпла.
- События сохраняют исходные `onset_s`, `duration_s`, `label`, `event_type`, `sample`.
  При отсутствии ID ключ: `<recording>:row-<индекс строки данных от 0>`.
  Повторные слова имеют разные ID. Если длительность неизвестна или нулевая, нужен `window_s=(left, right)`.
- Окно события по умолчанию `[onset, onset + duration)`; `window_s` задаёт границы относительно onset.
  `latency_s` сдвигает обе границы; его значение по умолчанию — 0 для каждого потока независимо.
- `electrodes` следует порядку `channel_names`, контакты сопоставляются по имени.
  Координаты биполярных каналов не выдумываются; пара имён доступна в `contacts`.
  `missing` отмечает отсутствие хотя бы одной координаты, `status` сохраняет качество,
  `metadata` содержит исходные поля контакта и канала, включая анатомические описания.
- `clock_diagnostics`, `time_ranges_s`, `sample_onset_checks` показывают ограничения синхронизации.
  Расхождения sample/onset диагностируются без автоматического изменения меток.
- При открытии читаются метаданные и timestamps блоками. При подключении отдельного NWB
  дополнительно сверяются **все** значения EEG блоками, имена каналов, участник, запись, форма,
  частота и единицы; только после этого используется исходная LSL-шкала.
  Методы срезов затем читают только выбранный сигнал и нужные фрагменты.
- Для явных timestamps без сохранённого rate частота iEEG берётся из sidecar;
  аудио — из опубликованного описания данного датасета (48000 Гц).
  Для другого релиза можно задать `audio_sampling_rate_hz`.
  Это номинальные частоты, LSL timestamps сохраняются без регуляризации.
  При отсутствии sidecar/rate EEG частота оценивается по первому и последнему timestamps.
- Дескрипторы NWB и memory map закрываются контекстным менеджером; срезы остаются доступны.

Поддержаны NWB `acquisition/iEEG` и `acquisition/Audio` с временем по первой оси;
BrainVision BINARY/MULTIPLEXED с INT_16, INT_32, IEEE_FLOAT_32 и одной общей единицей каналов.
Неоднозначные записи/системы координат, неподдержанные форматы и несовпадающие источники дают ошибку.
Без подходящего аудио EEG доступен, а запрос аудио выдаёт сообщение с требованием `audio_nwb_path`.

Проверенный формат, результаты и ограничения: [reading_report.md](reading_report.md).
Выполненный пример: [reading.ipynb](reading.ipynb). Машинный отчёт: [reading_validation.json](reading_validation.json).

## Несколько участников и предобучение

`ieeg_dataset.py` содержит `IEEGDataset`, `IEEGDataLoader` и `collate_ieeg`.
Поддержаны обычное обучение, `pretraining=True, pretrain_sampling="labeled"`
и непрерывное предобучение `pretrain_sampling="continuous"` только на train.
В `SubjectRecording.from_folder` добавлен `load_audio=False` для EEG-only чтения;
`event_window(...)` разрешает границы события без чтения сигнала.

```python
from ieeg_dataset import IEEGDataset, IEEGDataLoader

with IEEGDataset(["data.nemar.org/nm000371/v1.0.2/sub-01",
                  "data.nemar.org/nm000371/v1.0.2/sub-06"],
                 include_audio=False, pretraining=True,
                 pretrain_sampling="continuous", samples_per_epoch=128,
                 seed=42) as dataset:
    loader = IEEGDataLoader(dataset, batch_size=4, num_workers=0)
    batch = next(iter(loader))
    print(batch["eeg"].shape, batch["subject_id"])
```

Без манифеста все переданные записи относятся к train. Для validation/test задайте
`split_intervals` или `recording_splits` явно. Координаты привязываются по именам;
разные монтажи и длины дополняются с отдельными масками. Чтение аудио выключено
по умолчанию, его данные и временная шкала возвращаются отдельно при `include_audio=True`.
Новая итерация loader меняет эпоху; для воспроизведения используйте `loader.set_epoch(n)`.

Все три режима на реальных данных:

```bash
python dataset_example.py --num-workers 2 --output dataset_validation.json
```

Полный интерфейс, примеры разбиений и координат, соглашения о выборке и результаты:
[dataset_report.md](dataset_report.md). Результат запуска: [dataset_validation.json](dataset_validation.json).
