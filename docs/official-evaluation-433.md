# FAR-Trans: официальный финальный протокол на 433 пользователях

Проверено 11 декабря 2026. Пакет пользователя: [FAR_Trans_GSB_FKN_Final_433_v2](../../FAR_Trans_GSB_FKN_Final_433_v2/). Основные источники: [FKN instructions](../../FAR_Trans_GSB_FKN_Final_433_v2/FKN_Final_Defence_Instructions.md), [protocol.json](../../FAR_Trans_GSB_FKN_Final_433_v2/protocol.json), [evaluator](../../FAR_Trans_GSB_FKN_Final_433_v2/fkn_final_evaluate.py), [reference metrics](../../FAR_Trans_GSB_FKN_Final_433_v2/reference_metrics/result.json), [сообщения преподавателя](instructor-updates-2026-12-11.md).

**Актуальная сдача ФКН: 15 декабря 2026, 01:00 МСК.** Заголовок FKN instructions внутри пакета содержит прежнее 14 декабря, 23:59; его заменяет более позднее сообщение о продлении. Защита — 15 декабря, прежний график, 10 минут на команду вместе с вопросами. Нужна короткая презентация по финальному отчёту.

## 1. Зафиксированные параметры

| Поле | Официальное значение |
|---|---|
| Версия пакета | `FAR_Trans_GSB_FKN_Final_433_v2` |
| `protocol_id` | `far-trans-gsb-fkn-final-433-v1` |
| Пользователи | Все **433** строковых ID из `users.txt`, без собственной пересборки/подвыборки |
| Cutoff | **2021-09-01**, inputs, features и training labels доступны строго раньше |
| Окно оценки | **[2021-09-01, 2021-10-31)**, 60 дней, последнее включённое число — 30 октября |
| Eligible universe | **785** активов с metadata и хотя бы одной положительной ценой закрытия до cutoff |
| История | Разрешена доступная до cutoff история; ограничение только июнем–августом для обучения не установлено |
| Transactions | Исключить точные дубликаты и reconstructed initial positions с отрицательным transaction ID |
| Repeat buys | Разрешены; relevance — множество различных eligible купленных ISIN |
| Output | Один метод, Top-10, **4 330 строк данных** без заголовка |
| Метрика | Unrounded mean nDCG@10 по всем 433 пользователям |
| Nonempty truth | **433 из 433**, empty truth = 0 пользователей; all-user и nonempty means совпадают |
| Потоки | Данные общие для GSB/ФКН, места команд считаются **раздельно** |

Имя ZIP v2 при protocol ID v1 не является ошибкой: v2 добавляет reference predictions/scores, не меняя протокол первого 433-user ZIP. Ранний пакет на 500 пользователей не использовать. Если уже были его предсказания, инструкция требует заново выполнить финальную конфигурацию на новом `users.txt`, а не оставить только пересечение.

### Условный отбор пользователей и границы вывода

Преподаватель включил пользователей, у которых есть eligible Buy с 1 июня по 31 августа 2021 и минимум **три различных eligible покупки в evaluation window**. Отбор использует будущую активность, поэтому это **buyer-conditioned benchmark**, а не скрытый тест и не репрезентативная выборка всех клиентов. Он не подтверждает качество для неактивных покупателей или всей клиентской базы.

Использовать выданный список целиком разрешено и требуется. Самостоятельно изучать per-user будущие покупки для выбора варианта, подбирать метод по official scores или дообучаться на сентябре–октябре запрещено. Будущие labels остаются у evaluator. Не переносить запрет на собственный отбор по truth на сам официальный список: правило его построения явно раскрыто преподавателем.

### Отличия от прежних development-экспериментов

| Параметр | D100/D300/D1000 команды | Official 433 |
|---|---|---|
| Cutoff | 1 июня 2021 | 1 сентября 2021 |
| Horizon | 30 дней | 60 дней |
| Eligible assets | 767 в сохранённых runs | 785 |
| Отбор | Детерминированные warm-prefixes | Выданный buyer-conditioned список |
| Nonempty | Например, 11/100, 38/300 | 433/433 |

Рост абсолютного nDCG между этими наборами нельзя приписывать улучшению модели: изменились дата, окно и популяция. Не выбирать финальный вариант по official reference scores; для разработки нужны отдельные данные и зафиксированная процедура выбора.

## 2. Сравнения и reference-методы

В финальной статье сохранить все четыре классических baseline; **разрешено использовать bundled scores**, самостоятельно пересоздавать их не обязательно. BPR-MF и другие методы добавляются по вопросу команды.

Для Encoder-исследования сравниваться с bundled Encoder, а эффект переписывания выделять относительно `original_text_cbf` либо соответствующего no-rewrite control собственного метода. Неизменённый Encoder использует Qwen-перефразирование as-of metadata и одинаково взвешенные нормированные TF-IDF views исходного/сгенерированного текста; buy-count-weighted profile ранжирует **весь eligible universe**. Это не recency fusion и не news-RAG.

Для reranking сравнивать с **первой десяткой исходного порядка тех же кандидатов**, сохраняя membership и initial order. Для default CBF pool это `cbf`; для собственного pool нужно оценить его собственный prefix. Пакет допускает собственный candidate generator из 785 eligible assets; **50 не является общим обязательным лимитом**. Это default предоставленного Ranker.

**Предоставленный Ranker — опциональный пример, не обязательный reference. Проверенного официального Ranker score в пакете нет.** Это уточнение новых FKN instructions к более общему требованию старых слайдов. Для hybrid нужны controls, отделяющие заявленные вклады. Не требуется использовать supplied model в качестве финального метода или обязательно обогнать reference.

### Проверенные reference scores

| Метод | Mean nDCG@10, 433 пользователя |
|---|---:|
| Popularity | 0.216381 |
| CBF | 0.191892 |
| Latest Buy | 0.501732 |
| Latest Buy or Sell | 0.487530 |
| Original-text TF-IDF CBF | 0.349868 |
| Qwen3-1.7B Encoder | 0.353697 |

Это результаты преподавателя, не новые эксперименты FAR-Rank. Для статьи допустимо округление до четырёх знаков, полная точность остаётся в JSON. Эти шесть наборов рекомендаций объединены в reference CSV: **25 980 строк = 6 × 4 330**. Такой файл нельзя сдавать как финальный командный CSV.

Encoder checkpoint: `Qwen/Qwen3-1.7B`, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. В reference metadata указаны 785 cached asset responses, 0 новых inference calls и 0 invalid outputs. Это provenance сборки reference, не доказательство нулевой стоимости генерации или проверенной factual fidelity всех paraphrases. Сравнение Encoder и original-text control не даёт общего вывода о всех способах использования LLM.

## 3. CSV и evaluator

Header должен быть точно:

```csv
method,user_id,rank,ISIN
```

Один method name на всех строках; все 433 официальных user ID; ранги ровно 1–10; десять разных eligible ISIN на пользователя. IDs сохранять строками. Не сдавать old-500 файл, его пересечение, несколько методов или неполный output.

Evaluator проверяет SHA-256 четырёх raw CSV и `users.txt`, размер universe, cutoff/window, полноту пользователей, header, единственность метода, ranks и distinct eligible ISIN. Затем считает aggregate metrics и проверяет, что nonempty пользователей 433. Он печатает SHA-256 протокола и predictions, excluded-row counts и metrics. Это **не тот же объект**, что `protocol_hash` из development starter: оба идентификатора сохранять с правильными названиями.

Evaluator не доказывает отсутствие leakage в вашей модели, честность runtime или качество исследования. Этим нужны отдельные доказательства. Он также не проверяет совпадение shortlist между условиями reranking — это обязанность экспериментального кода.

Команды выполняются из корня пакета; `/path/to/FAR-Trans` заменить на папку четырёх CSV. Python 3.10+ и standard library достаточны для evaluator.

```sh
# Проверка предоставленного Encoder без загрузки модели.
python3 -B fkn_final_evaluate.py --data-dir /path/to/FAR-Trans \
  --predictions reference_metrics/predictions.csv --method llmrec_encoder

# Проверка фактического финального файла команды.
python3 -B fkn_final_evaluate.py --data-dir /path/to/FAR-Trans \
  --predictions /path/to/team/predictions.csv
```

`--method` нужен для локального multi-method анализа; он не разрешает сдавать multi-method CSV. Генерационные команды находятся в [FKN instructions, §3](../../FAR_Trans_GSB_FKN_Final_433_v2/FKN_Final_Defence_Instructions.md#3-run-the-package). Всегда передавать официальный `users.txt`, cutoff и 60 дней: defaults starter относятся к demo. В этом пакете `--users-file` выбирает весь файл и не обрезается default `--max-users 100`.

## 4. Что проверено локально

Зафиксированы SHA-256 протокола, списка и reference CSV; они совпали с package metadata. Все четыре локальных CSV в `FAR-Trans/` совпали с `source_sha256` официального протокола. В `users.txt` действительно 433 уникальных ID.

Результат повторного запуска официального evaluator на всех шести reference-методах сохранён отдельно: [final-package-433-reference-check.json](evidence/final-package-433-reference-check.json). Там указаны точные команды, exit codes, hashes и полные агрегаты. Это пересчёт готовых предсказаний; обучение, генерация новой командной модели, чтение индивидуальных test labels для анализа и сдача работы не выполнялись.

## 5. Осталось получить из организационного канала

- Hand-in link и booking form, точное время слота команды.
- Общие timing conditions для tie-break, в частности preprocessing/cache.
- Отдельный page limit/шаблон team paper, если его объявляли дополнительно.
- Доступную ссылку на AI Review для отчёта; Target Venue — `Other - Recommender Systems Workshop`.

Пакет, официальный список и evaluator больше не являются недостающими входами. Исходные материалы пакета сохранены без редактирования, включая устаревший заголовок о дедлайне; актуальное правило зафиксировано в конспекте и сообщениях выше.
