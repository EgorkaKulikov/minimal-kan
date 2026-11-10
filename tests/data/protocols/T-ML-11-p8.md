# T-ML-11, часть 8: резервный шаг (iii) — трансформеры только «reported», порядок очереди (r8)

Роль 04. Дополняет `T-ML-11-p7.md` (и p2, p3, p5, p6 по ссылке); всё, что ниже не заменено, действует
дословно. Записано 2026-10-23 после остановки прохода с PatchTST (16:22) и до чтения каких-либо исходов
по точности.

## Решение автора и причина
- Автор, 2026-10-23, на выбор вариантов сокращения ответил: **«1+2: переставить очередь и заменить
  трансформеры опубликованными числами (поправка протокола с критикой)»**.
- Это шаг (iii) резерва p6 («пересмотр протокола и повторная критика»); шаг (i) уже применён (TimeKAN ×
  ETTm1, round-log 2026-10-22), шаг (ii) (GPU) не применяется.
- Причина — только стоимость на CPU. После возобновления 2026-10-23 15:46 PatchTST × ETTh1 × H96 (сиды
  1–4) шёл 18,5 мин на эпоху (≈ 3,8–4,9 с на итерацию, load ≈ 13); до 10 эпох (patience 3) — 1,2–3 ч на
  прогон. Оценка остатка полного прогона по `wall_s` готовых строк — 2–3 сут стены, из них на PatchTST,
  iTransformer и TimeKAN ≈ 2,5 сут; на плечи A–D, DLinear и supp — ≈ 0,5 сут.
- **Исходы по точности не читались.** Для решения использованы только `wall_s`, время эпох из живых
  логов и число строк. После 110 строк (на 12:17) новых строк трансформеров нет. Раскрытие: в хвостах
  строк журнала драйвера при перезапуске были видны по одному числу у iTransformer и DLinear × ETTh1 × H96;
  с плечами A–D они не сопоставлялись и в решении не участвовали.

## Что меняется
1. *[для iTransformer и TimeKAN × ETTh1 отменено p8b]* **PatchTST, iTransformer, TimeKAN — на обоих наборах не перезапускаются** (драйвер:
   `--exclude ETTm1:TimeKAN,ETTh1:TimeKAN,ETTh1:iTransformer,ETTm1:iTransformer,ETTh1:PatchTST,ETTm1:PatchTST`,
   обёртка `.tasks/pause/tml11_wrapper_p8.sh`). В таблице контекста (tab:signals) они представлены
   **только опубликованными числами** из первоисточников при окне 96 — столбец «reported» с указанием
   статьи, таблицы и версии arXiv (раздел «Опубликованные числа» ниже).
2. *[отменено p8b]* **Уже готовые перепрогоны** ETTh1 × H96 — iTransformer (сиды 1–10) и TimeKAN (сиды 1–10) — печатаются
   **только в supplementary** как сопоставление с reported (без допуска, критерия, p и вывода; см. p8b):
   медиана и разброс по сидам рядом с опубликованным числом той же клетки.
3. **DLinear перезапускается на всех 8 клетках, сиды 1–10** (как в p6). Назначение двоякое: (а) сопоставление
   с опубликованными числами DLinear при окне 96 (наш TSLib, коммит 4e938a1 + патч сида) — печатается
   рядом с reported, без допуска и без вывода; (б) вторичное сравнение **A против DLinear** — как в p2:
   знаковый критерий по 8 клеткам, p без поправки, вывод только «вторичное наблюдение».
4. *[p8b: только для PatchTST и TimeKAN × ETTm1]* **A против трансформеров** — только описательно: медиана MSE/MAE плеча A по клетке рядом с reported;
   без знакового критерия и p. Перепрогона нет, поэтому сиды, гиперпараметры и протокол обучения у
   reported чужие, что указывается в подписи.
5. **Порядок очереди.** Без трансформеров: ETTh1 раньше ETTm1; внутри набора H по возрастанию; внутри
   клетки DLinear → A–D (type1 и supp-cosine чередуются по сиду). 560 запланировано; из 110 строк на старте
   (16:23) в план входят 90 (20 строк iTransformer/TimeKAN × ETTh1 × H96 — только supplementary, п. 2;
   *[отменено p8b: эти 20 строк входят в основную таблицу, план 680]*).
   Порядок на исходы не влияет (сиды, эпохи, расписания — те же).

## Что не меняется (проверено по p2, p6, p7)
- **H11** — дословно p2: A против B и A против C по MSE, единица — клетка (набор × H), 8 клеток,
  **10 сидов** (p6, M6), двусторонний знаковый критерий, Holm на 2, выигрыш = 8/8; эквивалентность —
  [0.8; 1.25]; тексты исходов p2 и фраза С-2 (A ≈ D) — без изменений. Плечи A–D, их P, эпохи, lradj
  type1, ранний останов, домены рёбер, supp-блок (cosine, 20 эпох, ETTh1 × 4 H × A–D × 10) — без изменений.
- Трансформеры в H11 не входили (p7); вторичное A против D — без изменений. **Ни одно утверждение H11 не
  ослабляется.** Ослабляется только вторичное A против PatchTST/iTransformer/TimeKAN (в p2 — знаковый
  критерий без поправки): теперь только описательно; это раскрывается в подписи. *[p8b: ослабление
  остаётся только для PatchTST и TimeKAN × ETTm1; A против iTransformer — как в p2; A против TimeKAN × ETTh1 —
  описательно, см. p8b п. 2]*
- Правило 3 `rules/ml-experiment-rules.md`: все сравнения с выводом (A–D, DLinear; L = 1) — на 10 сидах;
  модели с L ≥ 2 в сравнениях с выводом не участвуют. *[отменено p8b: iTransformer (L ≥ 2) входит во вторичное
  сравнение на 10 сидах — правило 3 выполнено]*

## Что заменяется
- `T-ML-11.md`, «Базовые линии в тех же условиях»: в тех же условиях перепрогоняется **только DLinear**;
  PatchTST, iTransformer, TimeKAN — «reported». *[отменено p8b: в тех же условиях — DLinear, iTransformer
  (оба набора), TimeKAN (ETTh1); «reported» — PatchTST и TimeKAN × ETTm1]* *[отменено p8d: действует исходная редакция — только DLinear]* p3, риск (6) («same conditions») — относится к DLinear.
- p3, «Куда»: tab:signals = A–D + DLinear (перепрогон) + столбец «reported»; перепрогоны ETTh1 × H96
  iTransformer/TimeKAN — supplementary. *[отменено p8b: tab:signals = A–D + DLinear + iTransformer + TimeKAN
  (ETTh1) — перепрогон; «reported» — PatchTST, TimeKAN × ETTm1 и сопоставительные числа]* *[отменено p8d: действует исходная редакция p8]*
- p2, «Сравнение с базами — таблица без вывода о SOTA» — остаётся по смыслу, уточнено подписью ниже.
- *[в части «в одинаковых условиях» отменено p8d: только DLinear; PatchTST, iTransformer, TimeKAN — «as reported»]* Рукопись `manuscript/sec6-results.tex:178–183`, подраздел «Baselines in the same conditions» (сейчас:
  PatchTST и iTransformer «on the same … seeds», TimeKAN — по условию): при переписке результатов (после
  решения автора о тезисе; сейчас текст не правится) — в одинаковых условиях DLinear, iTransformer (оба
  набора) и TimeKAN (ETTh1); PatchTST (оба набора) и TimeKAN × ETTm1 — «as reported»; \TBD снимается.
- p7, замороженная фраза «PatchTST on ETTm1: 3 seeds (1–3) …» — **снята** (PatchTST не перепрогоняется
  ни на одном наборе); исключение из правила 3 в `reports/rule-conflicts.md` (запись p7) становится
  неприменимым — отметить там ссылкой на p8. Числа p7 (Nie Table 9, L = 96; Liu Table 10) — переиспользуются.

## p8b (по критике `reviews/T-ML-11-p8-critique.md`, вердикт revise), 2026-10-23 16:50
**Решение автора по находке 1** (выбор варианта): «Да, вернуть их в конец; PatchTST — только
опубликованные числа».
1. *[отменено p8d]* **iTransformer (ETTh1, ETTm1) и TimeKAN × ETTh1 возвращены** в хвост очереди после A–D, DLinear и supp,
   на тех же сидах 1–10 и с теми же скриптами, что в p2/p6. Это снимает риск остановки по исходу (число
   iTransformer × ETTh1 × H96 было видно до решения p8). Отменяются (строки p8 помечены «*отменено p8b*»):
   «Что меняется» п. 1 (для этих моделей), п. 2, п. 4 (для этих моделей), п. 5 (скобка о 20 строках);
   «Что не меняется» — фраза «модели с L ≥ 2 в сравнениях с выводом не участвуют» и объём ослабления;
   «Что заменяется» — «в тех же условиях только DLinear» и «перепрогоны ETTh1 × H96 — supplementary».
   Следствия: уже готовые перепрогоны ETTh1 × H96 входят в основную таблицу, а не в supplementary;
   A против iTransformer — вторичное, как в p2 (знаковый критерий по 8 клеткам, p без поправки, вывод —
   только «вторичное наблюдение»). **A против TimeKAN × ETTh1 — только описательно** (4 клетки: минимальный
   двусторонний p = 0,125, критерий неинформативен; прецедент p7). Правило 3 выполнено (L ≥ 2, 10 сидов).
2. *[отменено p8d: «reported only» — PatchTST, iTransformer, TimeKAN на обоих наборах]* **«Reported only» остаются:** PatchTST (оба набора) и TimeKAN × ETTm1 (последний — уже p6, шаг (i)).
   A против них — только описательно (п. 4 p8 — только для PatchTST и TimeKAN × ETTm1).
3. *[отменено p8d: цепочка остановлена до старта хвоста]* **Реализация:** `.tasks/pause/tml11_chain_p8b.sh` ждёт конца первого прохода (драйвер p8) и запускает
   драйвер с `--exclude ETTm1:TimeKAN,ETTh1:PatchTST,ETTm1:PatchTST --supp`; план 680 (= 560 + iTransformer
   80 + TimeKAN × ETTh1 40), готовые пропускаются. Код драйвера не менялся.
4. **Сверки с reported** (DLinear, iTransformer, TimeKAN) — «сопоставление»: без допуска, критерия и
   вывода (находка 6); в п. 2–3 p8 формулировка исправлена.
5. **Поправка к основанию p8 (находка 1).** Оценка «≈ 2,5 сут на трансформеры» не была разложена по
   моделям; дорог только PatchTST. Стоимость по `wall_s` готовых строк (поля точности не читались):

| Модель | Клетка, источник | `wall_s` (медиана / макс.) |
|---|---|---|
| A–D, type1 | ETTh1 × H96–336, full | 28–52 / 57 с |
| A–D, cosine 20 эп. | ETTh1 × H96–336, full | 48–100 / 112 с |
| DLinear | ETTh1 × H96–336, full | 9–13 / 14 с |
| iTransformer | ETTh1 × H96, full | 325 / 429 с |
| iTransformer | ETTm1 × H720, пилот (load 100–200) | 2251 с |
| TimeKAN | ETTh1 × H96, full | 1922 / 2771 с |
| PatchTST | ETTh1 × H96, пилот (load 100–200) | 26768 с (1 прогон) |
| PatchTST | ETTh1 × H96, проход 15:46 (живой лог) | 1-я эпоха ≈ 1107 с, до 10 эпох |
| PatchTST | ETTm1 × H720, пилот | > 25 ч без 1-й строки (launch, 14:45) |

   *[отменено p8d]* Хвост p8b: iTransformer 70 + TimeKAN × ETTh1 30 прогонов ≈ 35–55 прогоно-ч ≈ 9–14 ч стены при 4
   процессах (оценка критика ≈ 45 прогоно-ч; длинные H и ETTm1 дороже ETTh1 × H96).
   PatchTST: 40 (ETTh1) × 1,2–3 ч + 12 (ETTm1) × ≥ 24 ч ≳ 340 прогоно-ч ≳ 3,5 сут — основание «reported
   only» для него в силе.
6. **Находки 2–5, 7, 8** закрыты текстом: «Что заменяется» (рукопись `sec6-results.tex:178–183`), подпись
   (редакция p8b), `reports/rule-conflicts.md` (запись p7 помечена), `results/T-ML-11-launch.md` (раздел
   2026-10-23 p8/p8b).

## Подпись таблицы (редакция p8b — *отменено p8d*; действует редакция p8d в разделе p8d)
«Arms A–D, DLinear, iTransformer (ETTh1, ETTm1) and TimeKAN (ETTh1): our runs with the TSLib data
pipeline (commit 4e938a1), the same split, test windows, metrics and seeds 1–10; median (IQR) over seeds.
TimeKAN: authors' code (commit 3a7c366) with the same seed and test-window patches; baselines use their
official hyperparameters and schedules without tuning.
PatchTST (both datasets) and TimeKAN on ETTm1 were not rerun because of their CPU cost; their numbers are
as reported in the original papers for look-back window 96 [Nie et al. 2023, Table 9, L = 96; Huang et
al. 2025, Table 1] and, for PatchTST, also in [Liu et al. 2024, Table 10]. Numbers reported for DLinear,
iTransformer and TimeKAN at window 96 [Liu et al. 2024, Table 10; Huang et al. 2025, Table 1] are given
next to our runs for comparison. Reported numbers come from other training protocols and seeds; the
comparison of arm A with them is descriptive and enters no hypothesis. No state-of-the-art claim is made.»

## Опубликованные числа, окно 96 (MSE / MAE; прочитано 2026-10-23 по PDF arXiv, из памяти ничего)
Источники: **[N]** Nie et al., PatchTST, ICLR 2023, arXiv:2211.14730**v2**, Table 9 (supervised PatchTST/42,
столбец L = 96, заголовок «96(48)»); **[L]** Liu et al., iTransformer, ICLR 2024, arXiv:2310.06625**v4**,
Table 10 («input sequence length is set to 96 for all baselines»); **[H]** Huang et al., TimeKAN, ICLR 2025,
arXiv:2502.06910**v2**, Table 1 («input sequence length is set to 96 for all baselines»; §4 «look-back
window length T = 96»). Строки наборов в PDF подписаны повёрнутыми метками; привязка проверена по
совпадению с известными клетками (ETTm1 PatchTST [N]/[L] — как в p7; ETTh1 Avg TimeKAN 0.417/0.427 [H]).

| Набор | H | PatchTST [N] | PatchTST [L] | PatchTST [H] | iTransformer [L] | TimeKAN [H] | DLinear [L] | DLinear [H] |
|---|---|---|---|---|---|---|---|---|
| ETTh1 | 96 | 0.393/0.408 | 0.414/0.419 | 0.460/0.447 | 0.386/0.405 | 0.367/0.395 | 0.386/0.400 | 0.397/0.412 |
| ETTh1 | 192 | 0.445/0.434 | 0.460/0.445 | 0.512/0.477 | 0.441/0.436 | 0.414/0.420 | 0.437/0.432 | 0.446/0.441 |
| ETTh1 | 336 | 0.484/0.451 | 0.501/0.466 | 0.546/0.496 | 0.487/0.458 | 0.445/0.434 | 0.481/0.459 | 0.489/0.467 |
| ETTh1 | 720 | 0.480/0.471 | 0.500/0.488 | 0.544/0.517 | 0.503/0.491 | 0.444/0.459 | 0.519/0.516 | 0.513/0.510 |
| ETTm1 | 96 | 0.321/0.360 | 0.329/0.367 | 0.352/0.374 | 0.334/0.368 | 0.322/0.361 | 0.345/0.372 | 0.346/0.374 |
| ETTm1 | 192 | 0.362/0.384 | 0.367/0.385 | 0.390/0.393 | 0.377/0.391 | 0.357/0.383 | 0.380/0.389 | 0.382/0.391 |
| ETTm1 | 336 | 0.392/0.402 | 0.399/0.410 | 0.421/0.414 | 0.426/0.420 | 0.382/0.401 | 0.413/0.413 | 0.415/0.415 |
| ETTm1 | 720 | 0.450/0.435 | 0.454/0.439 | 0.462/0.449 | 0.491/0.459 | 0.445/0.435 | 0.474/0.453 | 0.473/0.451 |

Что печатается в статье: первоисточник модели — PatchTST [N], iTransformer [L], TimeKAN [H]; PatchTST [L]
печатается рядом (как в p7). DLinear при окне 96 — **первоисточника нет** (Zeng et al. 2023 используют
окно 336; таблица с окном 96 в их статье не проверялась) — печатаются оба переотчёта [L] и [H] с «as
reported in». PatchTST [H] — только в supplementary (третий набор чисел одной модели).
Наблюдения о числах (не выводы): iTransformer в [H] совпадает с [L] во всех 8 клетках (переотчёт);
DLinear [L] и [H] различаются (до 0,011 MSE); PatchTST [N], [L], [H] различаются до 0,07 MSE — разные
гиперпараметры и протоколы обучения при одном окне.

## Бюджет
Без трансформеров: 560 прогонов в плане (A–D type1 320, supp 160, DLinear 80), 90 готовы на 16:23;
оценка остатка ≈ 12–15 ч стены при 4 процессах и load ≈ 10–13. p8b: + хвост iTransformer 70 + TimeKAN ×
ETTh1 30 (≈ 9–14 ч стены; план 680).
*[оценка с хвостом отменена p8d: без хвоста ≈ 120–140 CPU-ч, см. p8d п. 3]* **Оценка T-ML-11 в CPU-ч (редакция p8c, по повторной критике):** сделано ≈ 21 (≈ 10,3 ч `wall_s` × 2 потока);
остаток p8 ≈ 96–120; хвост p8b ≈ 70–110; **итого ≈ 190–250 CPU-ч**. Это **превышает** стоп-критерий p6
(143 CPU-ч) и план r6 для T-ML-11 (≈ 95 CPU-ч, `round-log.md`, r6); верхняя граница превышает и общий
бюджет всех экспериментов (≈ 215–234 CPU-ч). Прежняя фраза «стоп-критерий не превышается» — неверна и снята.
Основание продолжать — решение человека 2026-10-21 (`round-log.md`, дословно): «Стоп-критерий по бюджету
(×1,5) для T-ML-11 снят решением человека» и «Общий бюджет ≈ 215–234 CPU-ч принят»; правила действий при
превышении общего бюджета там нет, поэтому **превышение докладывается человеку до продолжения** хвоста p8b.
Раскрытие: та же запись 2026-10-21 гласит «„TimeKAN reported“ — только если модель не запускается, не из-за
времени» и «Сокращения сидов/клеток ради времени больше не рассматриваются»; «reported only» для PatchTST
(оба набора) — по более позднему решению автора 2026-10-23 (p8, p8b), TimeKAN × ETTm1 — шаг (i) p6
(round-log 2026-10-22).

## p8d — хвост отменён автором (2026-10-23 17:09)
**Решение автора** (на вопрос о бюджете хвоста p8b, дословно): «давай все-таки без хвоста, хочу побыстрее
закончить».
1. **p8b п. 1 отменён** (возврат iTransformer на обоих наборах и TimeKAN × ETTh1). Пометки «*отменено p8b*» в
   разделах выше утрачивают силу; действует исходная схема p8: в одинаковых условиях — **плечи A–D и
   DLinear** (8 клеток, сиды 1–10); **PatchTST, iTransformer, TimeKAN — «as reported»** на обоих наборах;
   готовые перепрогоны ETTh1 × H96 (iTransformer и TimeKAN, по 10 сидов) — **сопоставление в supplementary**
   (без допуска, критерия, p и вывода). A против трансформеров — только описательно (п. 4 p8 — для всех трёх).
   Цепочка `.tasks/pause/tml11_chain_p8b.sh` (pid 47796) остановлена до старта хвоста — ни одного прогона
   хвоста не было; наблюдатель push 47800 остановлен, новый (49118) ждёт драйвер первого прохода (44943).
2. **Раскрытие (находка 1 первой критики).** iTransformer снят после того, как в хвосте журнала драйвера при
   перезапуске были видны отдельные значения MSE iTransformer × ETTh1 × H96; с плечами A–D они не
   сопоставлялись. Основание отмены — время (решение автора), не исход. Сравнение A против трансформеров
   не входит ни в одну гипотезу при любом раскладе (H11 — только A против B и A против C, p2).
3. **Бюджет (закрывает minor 1 r3 и вопрос доклада человеку).** Без хвоста: сделано ≈ 21 + остаток p8 ≈ 96–120
   ⇒ **≈ 120–140 CPU-ч**. Это ≈ 1,3–1,5 × принятой доли T-ML-11 ≈ 95 CPU-ч (`round-log.md`, r6: «T-ML-11 ≈ 95
   CPU-ч, в основном iTransformer d = 512 на CPU») и ниже стоп-критерия p6 (143 CPU-ч; сам критерий снят
   человеком 2026-10-21). Доклад человеку о превышении состоялся: автор выбрал вариант без хвоста.
4. **Подпись таблицы (заморожено, англ.; редакция p8d — заменяет редакции p8 и p8b).**
   «Arms A–D and DLinear: our runs with the TSLib data pipeline (commit 4e938a1), the same split, test
   windows, metrics and seeds 1–10; median (IQR) over seeds. PatchTST, iTransformer and TimeKAN were not
   rerun on the full grid because of their CPU cost (for a rerun on ETTh1 at horizon 96 see the
   supplementary); their numbers are as reported for look-back window 96 [Nie et al. 2023,
   Table 9, L = 96; Liu et al. 2024, Table 10 (also PatchTST); Huang et al. 2025, Table 1]. DLinear at
   window 96 is also given as reported in [Liu et al. 2024, Table 10; Huang et al. 2025, Table 1]. Reported
   numbers come from other training protocols, hyperparameters and seeds; the comparison of arm A with them
   is descriptive and enters no hypothesis. No state-of-the-art claim is made.»
   **Supplementary (сопоставление ETTh1 × H96), англ.:** «iTransformer (official scripts, official
   hyperparameters) and TimeKAN (authors' code, commit 3a7c366, with the same seed and test-window patches)
   were rerun on ETTh1 at horizon 96 with seeds 1–10; median (IQR) is shown next to the reported numbers.
   No tolerance or test is applied.»
5. **«Что заменяется»:** `manuscript/sec6-results.tex:178–183` («Baselines in the same conditions») — при
   переписке результатов в одинаковых условиях **только DLinear**; PatchTST, iTransformer, TimeKAN — «as
   reported» (сейчас текст не правится).
6. Правило 3: модели с L ≥ 2 в сравнениях с выводом не участвуют (исходная формулировка p8 действует).

## Связанные записи
`round-log.md` (2026-10-23 16:22–16:23); драйвер `full_tml11.py` (без изменений кода — исключения
через `--exclude`); обёртка `.tasks/pause/tml11_wrapper_p8.sh`; цепочка хвоста p8b `.tasks/pause/tml11_chain_p8b.sh` (отменена p8d); замки
остановленных PatchTST —
`raw/claims/stale-2026-10-23-p8/`.

**Статус:** принято с правками p8d (автор, 2026-10-23); критика r3 (роль 09, `reviews/T-ML-11-p8-critique.md`) — accept with minor; minor 1 r3 закрыт разделом p8d «Бюджет», minor 2 снят отменой хвоста, minor 3 — запись в `reports/rule-conflicts.md`. История: p8 — revise; p8b — revise; p8c — accept with minor (r3).
Проход p8 уже идёт (исключения обратимы: при отклонении p8 драйвер
перезапускается без них и пропускает готовые прогоны).
