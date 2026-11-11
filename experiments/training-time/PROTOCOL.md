# Protocol: training-time (former E14)

There is no separate protocol file for E14 among the author's working protocols (not published). The former script
`experiments/paper-ml/E14/scripts/run_e14_timing.py` says the plan was an internal document written before the
runs ("План: [внутр. документ] (составлен до прогонов)", docstring line 6). This file quotes the script
docstrings verbatim (Russian, as in the source). It adds no hypotheses.

## What is measured (docstring, lines 8–14)

> M1  время одной эпохи обучения (forward + backward + шаг оптимизатора);
> M2  время и число эпох до достижения допуска eps in {1e-3,1e-5,1e-7};
> M3  время построения базиса (однократная стоимость), отдельно от обучения.

## Built-in control B_ctrl (docstring, lines 16–26)

> Дефект D-13-3 (эксперимент E3): разброс относительного overhead между НЕЗАВИСИМЫМИ прогонами сопоставим с
> самим эффектом, а контроль «B против второго экземпляра B», истинное eta которого равно нулю по построению,
> давал по модулю до 0.233. Поэтому величины E3 в рукопись не вошли.
>
> Здесь контроль встроен в схему: B_ctrl — второй независимый экземпляр полиномиальной параметризации,
> проходящий весь путь измерения наравне с остальными. Наблюдаемое |eta_ctrl| есть РАЗРЕШАЮЩАЯ СПОСОБНОСТЬ
> метода: всякий эффект, не превосходящий её с запасом, объявляется неразличимым.

## Common conditions (A7) (docstring, lines 28–36)

> float64, CPU, полный батч, одни и те же данные и seeds, Adam с шагом 1e-2, бюджет параметров n+2 на ребро у
> всех параметризаций. Внутри реплики параметризации обходятся по кругу, поэтому тепловой дрейф действует на все
> одинаково. Дорогие runtime-assertions отключены: они не входят в предмет замера и не меняют численный
> результат.
>
> Прогон должен выполняться ИЗОЛИРОВАННО, без параллельной нагрузки.

## Design constants (script lines 68–84)

M1: `R_REPLICATES = 40` independent replicates, `EPOCH_BLOCK = 100` epochs in the timed block,
`WARMUP_EPOCHS = 20` discarded warm-up epochs, `N_VALUES = (10, 20, 40)`. M2: `N_TOL = 20`,
`EPS_LEVELS = (1e-3, 1e-5, 1e-7)` ("те же уровни, что в table-E2-nodes.tex"), `MAX_EPOCHS = 60000`,
`CHECK_EVERY = 50`. M3: `BUILD_REPEATS = 30` (after 3 untimed builds). Family order
`FAMILIES = ("B", "T", "H", "cheb", "B_ctrl")`: "контроль идёт последним, чтобы он не оказывался систематически
в более выгодной позиции по тепловому режиму, чем B". Shape parameters: `GAMMA_BASIS = 4`, `KAPPA_BASIS = 3`,
"те же, что в основных экспериментах статьи … чтобы замер относился к той же конфигурации, в которой измерена
точность" (`basis_cfg`). Targets: M1 `harm1d`; M2 `harm1d` ("$\sin 8x$ (согласована с T)") and `poly1d`
("$1+u/2-4u^2/5$ (согласована с B)"), both normalised to sup|f| = 1.

## Replicates and order (`m1_replicate`, lines 168–181)

> Модели и оптимизаторы создаются ЗАНОВО: иначе реплики делили бы прогретые кэши и состояние Adam и не были бы
> независимыми. … Порядок обхода ЦИКЛИЧЕСКИ СДВИГАЕТСЯ по номеру реплики, поэтому каждая параметризация
> одинаково часто оказывается на каждой позиции.

## Decision rule (`sign_test`, lines 146–153; `m1` output)

> Знаковый критерий … Применяется к ПАРНОЙ разности eta_G - eta_ctrl в одних и тех же репликах. В отличие от
> сравнения среднего с 3SE не опирается на оценку дисперсии и на нормальность, поэтому вердикт устойчив между
> прогонами: при эффекте порядка СКО шума контроля порог 3SE даёт переворот вердикта.

> (вердикт о знаке — по знаковому критерию; поклеточное сравнение среднего с 3SE не используется: оно
> неустойчиво между прогонами)

Note (from the stored runs, not from the plan): the first run (c61f005) printed the 3SE verdict ("РАЗЛИЧИМ") and
stored no `sign` field. The sign-test rule above was added to the script before rerun2. The analysis here applies
the sign test to every stored run. The level `alpha = 0.05` is the analysis default; the script fixes no level.

## Time to tolerance (`m2_run`, lines 271–277; `m2`, lines 323–325)

> Допуск считается достигнутым на первой проверке, где RMSE на НЕЗАВИСИМОЙ тестовой выборке впервые оказывается
> не больше eps. Время проверок ИЗ ЗАМЕРА ИСКЛЮЧАЕТСЯ: оно есть служебная стоимость наблюдения, а не обучения.

> «—» в строке: допуск не достигнут; если допуск ниже потолка E0 при данном n, он НЕДОСТИЖИМ при данном n (D-14-2).

## Run record

rerun2 ran E14 twice: first with `OMP/MKL/VECLIB_NUM_THREADS=1`, which the driver
`archive/experiments/rerun2/run_rerun2.sh:44` declared primary ("OMP=1 (primary, as rerun 1)"), then with the
default threads (6, as in c61f005). See `MIGRATION.md` for which run the stored table and the manuscript use.
