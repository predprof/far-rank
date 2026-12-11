# Дополнения преподавателя, переданные 11 декабря 2026

Источник: сообщения преподавателя, процитированные пользователем в этом чате. Дата получения в рабочий контекст — 11 декабря 2026; точные даты исходных сообщений и ссылки на сообщения не предоставлены. Ниже сохранён их текст. Это материалы курса, а не разрешение агенту самостоятельно обучать модель, публиковать статью или отправлять работу.

## Как учитывать дополнения

- **Дедлайн заменён:** 15 декабря 2026, 01:00 МСК, то есть в ночь с понедельника на вторник. Защита остаётся 15 декабря. Старый срок в PDF и заголовке `FKN_Final_Defence_Instructions.md` больше не использовать.
- **Официальный пакет:** `FAR_Trans_GSB_FKN_Final_433_v2`, 433 пользователя. Его технический протокол разобран в [official-evaluation-433.md](official-evaluation-433.md).
- **Исследовательская стратегия:** сначала обзор разных подходов и небольшие development-сравнения, затем один узкий claim и контролируемый тест. Не распространять неудачу одной реализации на все LLM.
- **Практический вывод:** где LLM может помочь инвестиционной фирме, какой группе клиентов, с какой стоимостью и ограничениями. Это не требование доказывать доходность по nDCG.
- **Методы:** рассмотреть CF, association rules, MF, two-tower, PageRank и разные роли LLM; сообщение не задаёт квоту экспериментов и не требует обязательно реализовать весь список.
- **Fine-tuning:** опционален; обучение на будущем test period запрещено. Пример RAG на GitHub нужно изучить, но новостной RAG не является неизменённым официальным Encoder reference.
- **Encoder reference сохранён:** Qwen перефразирует as-of описания, TF-IDF использует исходный и переписанный тексты. Не смешивать пользу переписывания с одновременной заменой retrieval/ranking.
- **AI Review:** выбрать точное значение `Other - Recommender Systems Workshop`. В report должна быть открываемая ссылка. По непосредственному контексту это, вероятнее всего, ссылка на AI Review; само предложение не называет объект ссылки. Сохранить доступную ссылку на review и на репозиторий; если канал сдачи уточняет иной объект, следовать уточнению. Реальная ссылка на review пока не предоставлена.
- **Защита:** подготовить короткую презентацию — визуальное изложение финального отчёта. Число слайдов не установлено.

## Исходный текст: исследовательская работа

> Hi everyone, I’d like to share a few thoughts after reading your works in **general**.
>
> **Please explore broadly, then test one specific claim carefully.**
>
> Some teams were too quick to conclude that LLMs don’t help. Your results may simply show that the specific approaches you tried didn’t work. Before ruling out LLMs, look at what other researchers have tried and test a few different ways of using them.
>
> Think of yourselves as consultants to an investment firm. The firm clearly wants to try LLMs and needs your advice: Where could an LLM help? Which customers might benefit? What would it cost?
>
> First, look at what other researchers have tried. Where did they use LLMs? What did they compare them with? What worked, and what didn’t?
>
> Then look beyond CBF. Consider methods you already know: collaborative filtering, association rules, matrix factorization, two-tower models, and PageRank. Run small comparisons on the same development data. Use what you learn to choose one clear claim and test it in a fair comparison.
>
> Some of your ideas won’t work. That doesn’t mean the research failed. What matters is that you can show the firm what questions you explored, what you tested, and how the results led to your recommendation.
>
> Please also note that, as I mentioned, **fine-tuning** is optional—you can use it if you think it’s necessary, **but you must not fine-tune the model using the future test period dataset.** Also, our baseline may use **RAG for encoders (such as with the news dataset). This example is already provided on GitHub, so please check it out carefully.**

## Исходный текст: AI Review и ссылка

> Please select "Other - Recommender Systems Workshop" as the Target Venue for the AI Review. The other options are top-tier conferences, so you likely won't receive a favorable score there.
>
> Please note that you need to put the link inside your report so that I can open.

## Исходный текст: официальный пакет и перенос срока

> Hi everyone, the FKN final evaluation package is attached. Please use this ZIP for your final submission. It contains the official list of 433 users, the evaluator, and reference predictions and scores.
>
> Sorry for releasing the package bit later than planned. To give everyone the full 100 hours, the team submission deadline is extended to Tuesday, 15 December, at 01:00 Moscow time (just after midnight on Monday night). The defence schedule is unchanged.
>
> We kept the original Encoder baseline: Qwen rewrites the asset descriptions, and the recommender uses TF-IDF on both the original and rewritten descriptions. We considered alternatives, but they changed candidate selection or ranking rules as well, so we did not use them as the Encoder reference.

## Исходный текст: презентация

> Please prepare a short presentation for the defense. Sharing a visual summary based on your final report will definitely help the session go more smoothly.
