# minimal-kan

English version: [README.md](README.md)

Исследовательский прототип **слоёв сети Колмогорова–Арнольда (KAN), у которых функции на рёбрах — квадратичные минимальные сплайны**. Репозиторий содержит два набора кода с общим каталогом `src/`:

**(а) Слой KAN на минимальных сплайнах** (плоские модули `src/`):

* Функция на ребре — линейная комбинация минимально-сплайнового базиса ω_j на равномерной сетке, построенного по **порождающей вектор-функции** (1, ρ, σ).
* Реализованы три семейства порождающих:
  * полиномиальное `B`: (1, t, t²) — частный случай, дающий классические квадратичные B-сплайны;
  * тригонометрическое `T`: (1, sin γt, cos γt);
  * гиперболическое `H`: (1, sh κt, ch κt) (общий вид (1, sh pt, ch qt)).
* На рёбрах одного слоя допускаются разные порождающие (своя для каждой входной координаты).
* Для однослойной сети коэффициенты можно получить **прямым МНК-решением** вместо градиентного обучения.
* Параметр формы (γ или κ) можно **оценить по данным** (обучаемый параметр или двухэтапная оценка).
* Все вычисления — в `float64` на PyTorch; базис дифференцируем (autograd) по входам и параметрам формы.

**(б) Пакет `kan2`** (`src/kan2/`) — специальные минимальные сплайны и квазиинтерполяционная параметризация функций на рёбрах:

* **Произвольная порождающая** (1, ρ, σ) (`Custom`) с численной проверкой вронскиана W = ρ′σ″ − σ′ρ″ на расширенной сетке.
* **Неравномерные сетки**: равномерная, Шишкина (сгущение к одному или обоим концам), геометрическая, случайно возмущённая.
* Шесть встроенных семейств: `B` (1, t, t²), `T` (1, sin γt, cos γt), `H` (1, sh pt, ch qt), `EP` (1, e^{−pt}, e^{−qt}), `TE` (1, t, e^{−λt}), `ET` (1, e^{−αt} cos βt, e^{−αt} sin βt).
* **Устойчивые формулы при больших λh** (без сокращения e^{+λh} для `TE` и `EP`) и независимый **эталон на mpmath** (`reference_mp`), используемый тестами.
* **Квазиинтерполяционные операторы** c = Λv: проекционного типа `theta`, `schoenberg`, `interp`, `nodes`.
* Слои KAN с параметризацией рёбер **коэффициентами или узловыми значениями** (`EdgeSpec(param='coef' | 'nodal')`, для `nodal` c = Λv); на рёбрах одного слоя допускаются разные порождающие и сетки.
* Конкуренты в том же интерфейсе «базис ребра»: кубические B-сплайны, многочлены Чебышёва, ряды Фурье, гауссовы RBF, а также MLP с шириной, подобранной под бюджет параметров.
* **Прямой МНК** для функции ребра и для линейных ОДУ второго порядка (коллокация на базисе ребра).

## Установка

Требуется **Python 3.12** (проверено на 3.12.4).

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Модули `src/` импортируют друг друга по короткому имени (`from minimal_spline_basis import ...`); устанавливаемого пакета нет — достаточно добавить `src/` в `sys.path` (тесты и скрипты экспериментов делают это сами). Пакет `kan2` импортируется из того же каталога (`from kan2 import ...`); его модули импортируют друг друга относительно.

## Минимальный пример

`examples/quickstart.py`, запуск из корня репозитория:

```python
import sys; sys.path.insert(0, "src")
import torch
from minimal_spline_basis import BasisConfig, MinimalSplineBasis
from kan_layer import MinimalSplineKANLayer
from lsq_fit import lsq_fit_edge

trig = BasisConfig(family="T", n=10, gamma=4.0)        # generator (1, sin 4t, cos 4t)
hyp = BasisConfig(family="H", n=10, p=3.0, q=3.0)      # generator (1, sh 3t, ch 3t)
t = torch.linspace(-1, 1, 5, dtype=torch.float64)
w = MinimalSplineBasis(trig).basis(t)                  # (5, n+2) basis values
print("basis:", tuple(w.shape), "partition of unity:", w.sum(-1).tolist())

layer = MinimalSplineKANLayer(n_in=2, n_out=3, cfg=[trig, hyp])  # one generator per input
x = torch.rand(4, 2, dtype=torch.float64) * 2 - 1
print("layer output:", tuple(layer(x).shape), "trainable:", layer.n_trainable())

f = lambda t: 1 + torch.sin(4 * t) - 0.5 * torch.cos(4 * t)     # lies in the T-space
print(lsq_fit_edge(trig, f))                                    # direct least squares
print(lsq_fit_edge(BasisConfig(family="B", n=10), f))           # quadratic B-splines
```

Фактический вывод:

```text
basis: (5, 12) partition of unity: [1.0, 0.9999999999999999, 1.0, 0.9999999999999999, 1.0000000000000004]
layer output: (4, 3) trainable: 72
[E0] T(gamma=4) n=10 [-1,1] h=0.2 shift=True eval=auto dtype=torch.float64  n_basis= 12  rmse=8.5805e-16  linf=3.5527e-15  cond=6.88e+00
[E0] B n=10 [-1,1] h=0.2 shift=True eval=auto dtype=torch.float64  n_basis= 12  rmse=2.6649e-03  linf=5.5497e-03  cond=6.86e+00
```

Цель лежит в линейной оболочке порождающей `T`, поэтому прямое МНК-решение точно до округления (≈1e-15), а квадратичные B-сплайны с тем же числом коэффициентов дают ошибку ≈3e-3.

## Быстрый старт kan2

`examples/quickstart_kan2.py`, запуск из корня репозитория:

```python
import sys; sys.path.insert(0, "src")
import torch
from kan2 import (MinimalSplineBasis, TExp, ExpTrig, Trig, Poly, make_qi, EdgeSpec, KAN2,
                  CubicBSplineBasis, fit_edge, grids)

x = grids.shishkin_left(16, 1e-3)                      # Shishkin grid on [0,1], refined at x=0
te = TExp(1000.0)                                      # generator (1, t, e^{-1000 t})
B = MinimalSplineBasis(x, te)                          # Wronskian is checked on construction
t = torch.linspace(0, 1, 2001, dtype=torch.float64)
print("TE basis:", tuple(B.eval(t).shape), "max|sum-1|:", float((B.eval(t).sum(-1) - 1).abs().max()))

f = lambda s: 1 + s - torch.exp(-1000 * s)            # boundary layer of width 1e-3 at x=0
for name, basis in [("TE(1000)", MinimalSplineBasis(x, TExp(1000.0))),
                    ("B on Shishkin", MinimalSplineBasis(x, Poly())),
                    ("cubic B-spline", CubicBSplineBasis(15, 0.0, 1.0))]:
    c, _ = fit_edge(basis, t, f(t))                    # direct least squares for one edge
    err = (basis.eval(t) @ c - f(t)).abs().max()
    print(f"{name:15s} n_basis={basis.n_basis:2d}  max error={float(err):.2e}")

Q = make_qi("theta", MinimalSplineBasis(grids.uniform(10, -1.0, 1.0), ExpTrig(0.5, 3.0)))
print("theta QI:", tuple(Q.matrix().shape), "points:", Q.points().numel())

spec = EdgeSpec(Trig(2.0), n=8, param="nodal", qi_kind="theta")   # edges stored as nodal values
net = KAN2([2, 3, 1], spec)
z = torch.rand(5, 2, dtype=torch.float64) * 2 - 1
print("KAN2 output:", tuple(net(z).shape), "trainable:", sum(p.numel() for p in net.parameters()))
```

Фактический вывод:

```text
TE basis: (2001, 18) max|sum-1|: 1.1102230246251565e-16
TE(1000)        n_basis=18  max error=7.99e-15
B on Shishkin   n_basis=18  max error=3.31e-03
cubic B-spline  n_basis=18  max error=8.19e-01
theta QI: (12, 21) points: 21
KAN2 output: (5, 1) trainable: 153
```

Цель 1 + t − e^{−1000t} имеет пограничный слой ширины 10⁻³ в точке t = 0 и лежит в линейной оболочке порождающей `TE(1000)`, поэтому на одной и той же сетке Шишкина приближение базисом `TE` точно до округления, квадратичные B-сплайны (`Poly`) дают ≈3e-3, а кубические B-сплайны на равномерной сетке с тем же числом коэффициентов слой не разрешают. Последние две строки строят матрицу Λ квазиинтерполяционного оператора `theta` (12 коэффициентов по 21 значению в точках) для базиса `ET` и двухслойную сеть `KAN2`, рёбра которой хранятся узловыми значениями.

## Модули

| Модуль | Назначение |
|---|---|
| `src/minimal_spline_basis.py` | `BasisConfig`, порождающие B/T/H и `MinimalSplineBasis`: значения и производные базиса ω_j (плотное и разреженное вычисление) |
| `src/gate.py` | Численный gate, отбраковывающий вырожденные конфигурации базиса (например, γh вблизи кратного π) |
| `src/kan_layer.py` | `MinimalSplineKANLayer`: слой KAN с минимально-сплайновыми функциями на рёбрах; допускается своя порождающая на каждую входную координату |
| `src/kan_model.py` | `MinimalSplineKAN`: многослойная сеть Φ = Φ_{L-1} ∘ … ∘ Φ_0 |
| `src/lsq_fit.py` | `lsq_fit_edge`, `lsq_sweep`: прямое МНК-решение для функции ребра, без градиентного обучения |
| `src/init_schemes.py` | `InitConfig`: инициализация в пространстве коэффициентов или в пространстве функций |
| `src/training.py` | Общий тренировочный харнесс (одинаковые условия для всех базисов), выборки, `set_determinism` |
| `src/targets.py` | Контролируемый набор модельных целевых функций (одномерные, аддитивные, сепарабельные, композиционные) |
| `src/shape_estimation.py` | Параметр формы по данным: обучаемые γ/κ и двухэтапная оценка |
| `src/baseline_kan.py` | Внешний ориентир: кубическая B-сплайновая KAN (в духе efficient-kan) |
| `src/competing_bases.py` | Конкурирующие структурированные базисы на рёбрах: Fourier, Sine, Chebyshev |
| `src/kan2/generating.py` | Интерфейс `GeneratingFunction`; `Poly` (B), `Trig` (T), `Custom` (пользовательские ρ, σ и их производные); ядра интервалов |
| `src/kan2/families.py` | Экспоненциальные семейства `Hyp` (H), `ExpPair` (EP), `TExp` (TE), `ExpTrig` (ET) с ядрами без переполнения |
| `src/kan2/_phi.py` | Масштабированные функции E_k(z, s) = e^{−s}φ_k(z) для экспоненциальных ядер |
| `src/kan2/wronskian.py` | Проверка вронскиана на расширенной сетке (аналитическая оценка для встроенных семейств, численная для `Custom`) |
| `src/kan2/grids.py` | Сетки: равномерная, Шишкина, геометрическая, случайно возмущённая; внешние узлы |
| `src/kan2/basis.py` | `MinimalSplineBasis(nodes, generating)` на произвольной сетке: значения и производные (плотно и разреженно), устойчивые столбцы цепочки |
| `src/kan2/reference_mp.py` | Эталон базиса на mpmath (формулы уровня определения, оракул тестов) |
| `src/kan2/qi.py` | `make_qi(kind, basis)`: квазиинтерполяционные операторы `theta`, `schoenberg`, `interp`, `nodes` (матрица Λ, точки, шаблон) |
| `src/kan2/edge_spec.py` | `EdgeSpec`: порождающая, сетка и параметризация (`coef` / `nodal`) ребра; группировка рёбер с общим базисом |
| `src/kan2/layers.py`, `src/kan2/layer_ops.py` | `KANLayer2`, `KAN2`: слои и сети KAN на минимальных сплайнах со спецификацией каждого ребра |
| `src/kan2/competitors.py` | Конкурирующие базисы ребра: `CubicBSplineBasis`, `ChebyshevBasis`, `FourierBasis`, `GaussianRBFBasis` |
| `src/kan2/competitor_nets.py` | `BasisKANLayer` на любом базисе ребра; `MLP` и подбор ширины под бюджет параметров |
| `src/kan2/lsq.py` | `fit_edge` (прямой МНК для ребра), `solve_linear_ode` (МНК-коллокация для линейных ОДУ 2-го порядка), метрики ошибки |
| `src/kan2/implementation-notes.md` | Заметки о реализации `kan2`; спецификации — в `docs/kan2/algorithms/` |
| `reference/core_basis.py` | Независимая эталонная реализация базиса на NumPy (используется только перекрёстными тестами) |
| `src/implementation-notes.md` | Заметки о реализации |

## Тесты

```bash
cd tests
python -m pytest -q
```
Результат на эталонной машине (Apple silicon, 8 ядер, Python 3.12.4, torch 2.13.0): **790 passed, 1 skipped, 3 warnings, ~70 с** (202 теста первого набора и 588 тестов `kan2`, файлы `tests/test_kan2_*.py`). Пропущенный тест (`test_kan2_fixes_r2.py`) проверяет интерфейс решателя, который с тех пор изменился; свойство покрыто повторным прогоном ES1.
Тесты пишут вспомогательный вывод в `tests/raw/` (исключён из git). Файлы `tests/diag_*.py` и `tests/v2_baseline_gap.py` — самостоятельные диагностики, pytest их не собирает (полный прогон `v2_baseline_gap.py` ≈ 12 мин).

Обозначения в комментариях и именах тестов: **TP-N** — номера проверяемых свойств базиса (TP-1 разбиение единицы, TP-2 носитель, TP-3 воспроизведение порождающей, TP-4 C¹-гладкость, TP-5 производные против autograd / конечных разностей, TP-6 совпадение с B-сплайнами, TP-7 неотрицательность, TP-8 dense ≡ sparse, TP-9 (не)инвариантность к сдвигу, TP-10 бюджет параметров, TP-11 воспроизводимость, TP-12 логирование клиппинга, TP-13/14 gate отвергает / пропускает). Прочие короткие метки (A1–A10 рабочие предположения, D1–D11 определения, P/Q пред- и постусловия, W-/F- предупреждения и режимы отказа реализации, L-N известные ограничения) — якоря внутренней спецификации; ограничения перечислены в `src/implementation-notes.md`.

## Эксперименты

### Эксперименты слоя KAN на минимальных сплайнах

Скрипты — в `experiments/scripts/`, сырые результаты — в `experiments/raw/`, таблицы LaTeX — в `experiments/tables/`, рисунки — в `experiments/figures/`. Пошаговое воспроизведение и сверка с сохранёнными результатами: [REPRODUCE.md](REPRODUCE.md) (на английском).

| Эксп. | Что измеряет | Скрипт(ы) | Сырые результаты (`experiments/raw/`) | Таблицы / рисунки | Время |
|---|---|---|---|---|---|
| E0 | Потолок аппроксимации без обучения: прямой МНК в каждой клетке «цель × базис»; окно по γ | `run_E0.py`, `make_tables.py`, `make_figures.py` | `E0-matrix.json`, `E0-run.txt` | `table-E0-diagonal.tex`, `table-E0-gamma-window.tex`, `table-E0-matrix.tex`, `fig-gamma-window.pdf` | ~20 s |
| E1 | Та же матрица «цель × базис» при градиентном обучении; сравнение с потолком E0 | `run_E1.py`, `make_tables.py`, `make_figures.py` | `E1-matrix.json`, `E1-run.txt` | `table-E1-matrix.tex`, `fig-e1-vs-e0.pdf` | minutes¹ |
| E2 | Ошибка в зависимости от числа узлов (без обучения и с обучением); проверка двух аномалий E1/E2 | `run_E2.py`, `check_anomalies.py`, `make_tables.py`, `make_figures.py` | `E2-curves.json`, `E2-run.txt`, `anomalies.txt` | `table-E2-nodes.tex`, `fig-error-vs-nodes.pdf` | minutes¹ |
| E3 | Вычислительная стоимость базисов T/H относительно B (прямой/обратный проход) с контролем шума и порядка измерений | `run_e3_cost.py`, `run_e3_cost_v2.py`, `run_e3_cost_v3.py`, `run_e3_order_control.py`, `make_tables_figures.py` | `e3-cost-v2.json`, `e3-cost-v2.txt`, `e3-cost-v3.json`, `e3-cost-v3.txt`, `e3-cost.json`, `e3-cost.txt`, `e3-order-control.json`, `e3-order-control.txt` | `table-e3-basis-overhead.tex`, `table-e3-external.tex`, `table-e3-order-control.tex`, `table-e3-width.tex`, `fig-e3-overhead.pdf` | ~4–6 min per script |
| E4 | Чувствительность к параметру формы: расстройка, требуемая точность γ/κ, двухрежимное падение выигрыша с ростом n | `run_e4_shape.py`, `run_e4_tolerance.py`, `run_e4_two_regimes.py`, `make_tables_figures.py` | `e4-shape.json`, `e4-shape.txt`, `e4-tolerance-lower.json`, `e4-tolerance.json`, `e4-tolerance.txt`, `e4-two-regimes.json`, `e4-two-regimes.txt` | `table-e4-detune.tex`, `table-e4-tolerance.tex`, `table-e4-two-regimes.tex`, `table-e4-width.tex`, `fig-e4-detune.pdf`, `fig-e4-tolerance.pdf` | ~4–6 min per script |
| E4b | Абляция схемы инициализации и класса начальной функции g₀ | `run_e4b_init.py`, `make_tables_figures.py` | `e4b-init.json`, `e4b-init.txt` | `table-e4b-init.tex` | ~4–6 min |
| E5 | Многомерные цели: аддитивные, сепарабельные, композиционные | `run_e5_multidim.py`, `make_tables_figures_e56.py` | `E5-multidim.json`, `E5-multidim.txt` | `table-E5-ceiling.tex`, `table-E5-gain.tex` | n/r |
| E5b | Глубина как фактор; цена непредставимости тождественной функции в пространствах T/H | `run_e5b_depth.py`, `run_e5b_identity.py`, `make_tables_figures_e56.py` | `E5b-depth.json`, `E5b-depth.txt`, `E5b-identity.txt` | `table-E5b-identity.tex`, `fig-E5b-depth.pdf`, `fig-E5b-identity-cost.pdf` | identity: ~3 s; depth: n/r |
| E6 | Интерпретируемость: восстановление структуры цели в обученных функциях на рёбрах | `run_e6_interpret.py`, `make_tables_figures_e56.py` | `E6-curves.json`, `E6-interpret-final.txt`, `E6-interpret.json`, `E6-interpret.txt` | `table-E6-interpret.tex`, `fig-E6-edges.pdf` | n/r |
| E7 | Устойчивость вывода к правилу агрегирования; эффект амплитуды цели; почему рост бюджета обучения вредит при малой амплитуде | `run_e7_aggregation.py`, `run_e7_amplitude.py`, `run_e7_diag.py`, `make_tables_figures.py` | `e7-aggregation.json`, `e7-aggregation.txt`, `e7-amplitude.json`, `e7-amplitude.txt`, `e7-diag.json`, `e7-diag.txt` | `table-e7-amplitude.tex`, `fig-e7-amplitude.pdf` | ~4–6 min per script |
| E8 | Оценка параметра формы по данным: обучаемый γ/κ, двухэтапная оценка, режимы отказа | `run_e8_shape.py`, `run_e810_fixups.py`, `make_tables_figures_e810.py` | `E8-shape.json`, `E8-shape.txt`, `E810-fixups.json`, `E810-fixups.txt` | `table-e8-estimate.tex`, `table-e8-failure.tex`, `table-e8-practicality.tex`, `fig-e8-grad-decay.pdf`, `fig-e8-joint.pdf`, `fig-e8-window.pdf` | n/r |
| E9 | Конкурирующие структурированные базисы на рёбрах (Fourier, Sine, Chebyshev) | `run_e9_competing.py`, `make_tables_figures_e810.py` | `E9-competing.json`, `E9-competing.txt` | `table-e9-cat-A.tex`, `table-e9-cat-B.tex`, `table-e9-cat-C.tex`, `table-e9-cat-D.tex`, `table-e9-layer-scan.tex`, `fig-e9-categories.pdf`, `fig-e9-heatmap.pdf`, `fig-e9-layer-scan.pdf` | n/r |
| E10 | Разбор аномалии на цели `add2d_harm` | `run_e10_anomaly.py`, `make_tables_figures_e810.py` | `E10-anomaly.json`, `E10-anomaly.txt` | `table-e10-anomaly.tex`, `table-e10-budget.tex`, `table-e10-h1-multiseed.tex`, `fig-e10-anomaly.pdf` | n/r |
| E11 | Модельная краевая задача, решаемая минимально-сплайновой KAN (коллокация; МНК против обучения; расстройка) | `run_e11_bvp.py`, `run_e11_revision.py`, `run_e11_revision2.py` | `E11-bvp.json`, `E11-bvp.txt`, `E11-revision.json`, `E11-revision.txt`, `E11-revision2.json`, `E11-revision2.txt` | `table-e11-budget.tex`, `table-e11-bvp.tex` | a few minutes (main run) |
| E12 | Разные порождающие на рёбрах одного слоя (n до 320, плотный скан по параметру, устойчивость) | `run_e12_hetero.py`, `run_e12_revision.py` | `E12-hetero.json`, `E12-hetero.txt`, `E12-revision.json`, `E12-revision.txt`, `E12-scan-all-n.json` | `table-e12-hetero.tex`, `table-e12-scan.tex`, `table-e12-select.tex` | n/r |
| E13 | Прямое МНК-решение против градиентного обучения для однослойной сети (L = 1), включая точно согласованную конфигурацию | `run_e13_direct.py`, `run_e13_matched.py` | `E13-direct.json`, `E13-direct.txt`, `E13-matched.json`, `E13-matched.log`, `E13-matched.txt`, `E13-run.log` | `table-e13-direct.tex` | ~40 min + ~6 min |
| E14 | Время обучения (зависит от машины) | `run_e14_timing.py` | `E14-timing.json`, `E14-timing.txt` | `table-e14-timing.tex` | ~4 min |
| E15 | Численная устойчивость: обусловленность против безразмерного параметра формы, перенос начала, рабочие диапазоны, контроль mpmath | `run_e15_stability.py`, `run_e15_scale.py` | `E15-scale.json`, `E15-scale.txt`, `E15-stability.json`, `E15-stability.txt` | `table-e15-range.tex`, `table-e15-scale.tex`, `table-e15-shift.tex`, `table-e15-stability.tex` | ~3 min + ~2 min |
| E16 | Структурные классы целевых функций; строки L = 2 на расширенном наборе сидов | `run_e16_structure.py`, `run_e16_l2_seeds.py`, `make_tables_e16.py` | `E16-l2-seeds.json`, `E16-l2-seeds.txt`, `E16-structure.json`, `E16-structure.txt` | `table-e16-l2.tex`, `table-e16-mixed.tex`, `table-e16-structure.tex` | n/r |

¹ Блок E0–E2 целиком занимает ≈ 19 мин на эталонной машине. n/r — не зафиксировано. Время указано для эталонной машины (8 ядер, только CPU). `raw/probe*.txt` — журналы поисковых прогонов, скрипты которых не включены.

### Эксперименты `kan2`

Скрипты — в `experiments/scripts/kan2/`, сырые результаты — в `experiments/raw/kan2/`, таблицы Markdown — в `experiments/tables/kan2/`; замороженные планы, отчёты о результатах и заметки о воспроизводимости — в `docs/kan2/`. Отчёты ссылаются на пути исходной рабочей структуры: `raw/…` = `experiments/raw/kan2/…`, `scripts/…` = `experiments/scripts/kan2/…`, `plans/…` = `docs/kan2/plans/…`. Время — по часам для одиночных прогонов или сумма времён частей для пакетов (4 части параллельно, по 2 потока).

| Эксп. | Что измеряет | Скрипт(ы) (`experiments/scripts/kan2/`) | Сырые результаты (`experiments/raw/kan2/`) | Время |
|---|---|---|---|---|
| ES1 | Пограничный слой −εu″ + u′ = f: коллокация на TE/EP против B, кубических B-сплайнов и Чебышёва на равномерной, Шишкина и геометрической сетках | `run_es1.py`, `es_common.py`, `es_exact.py`, `make_tables_es.py`, `summarize_es*.py` | `ES1-bl-a.json`, `ES1-bl-b.json`, `ES-summary.txt`, `ES-summary-r4.txt` (таблицы `experiments/tables/kan2/ES1-*.md`) | ~16 с |
| ES2 | Восстановление явного аналитического вида по данным: поиск параметра формы θ̂ и базовая линия STLSQ | `run_es2.py`, `es24_common.py`, `search_theta.py`, `es2_stlsq.py`, `stlsq_*.py`, `rerun_es24.sh`, `summarize_es24.py` | `ES2-*.json`, `ES24-summary-A22.txt`, `ES24-integrity-A22.txt` | ~83 мин (12 частей) |
| ES3 | Линейные ОДУ с замкнутыми решениями, МНК-коллокация | `run_es3.py`, `es_exact.py` | `ES3-odes.json` (таблица `ES3-odes.md`) | ~2 с |
| ES4 | Режимы параметра формы: фиксированный, расстроенный, оценённый по данным | `run_es4.py`, `es4_lib.py`, `rerun_es24.sh` | `ES4-f1.json`, `ES4-f2.json`, `ES4-ET.json` | ~4 мин (3 части) |
| ES5 | Модельные УЧП с точными решениями; сепарабельные суммы Σ f_r(x) g_r(y) в сетях [2, 2R, 1]; специальные порождающие против B, кубических, MLP | `run_es5.py`, `es5_problems.py`, `es5_models.py`, `es5_train.py`, `es5_deterministic.py`, `rerun_es5.sh`, `summarize_es5.py` | `ES5-*.json`, `ES5-summary.txt` | ~79 мин (58 частей) |
| EQ1 | Параметризация коэффициентами и узловыми значениями (`coef` / `nodal`): обусловленность, обучение, регуляризация | `run_eq1.py`, `eq_common.py`, `eq1_reg.py`, `summarize_eq1.py` | `EQ1-*.json`, `EQ1-summary.txt` | a: ~16 с на n; b: ~72 с; c: ~81 с |
| EC1 | Число параметров до допуска (прямой МНК): специальные порождающие против B, кубических B-сплайнов, Чебышёва, Фурье, RBF | `run_ec1.py`, `ec1_*.py`, `rerun_ec.sh`, `summarize_ec1.py` | `EC1-*.json`, `EC1-all.json`, `EC1-cache/`, `EC1-summary.txt` | ~5 мин (20 частей) |
| EC2 | Время и устойчивость обучения против конкурентов (включая MLP); отдельные замеры времени | `run_ec2.py`, `ec2_*.py`, `rerun_ec.sh`, `summarize_ec2.py` | `EC2-*.json`, `EC2t-*.json`, `EC2-summary.txt` | ~28 мин (45 частей) + ~1 мин замеры |
| EC3 | Структура цели в обученных функциях на рёбрах сетей [2, 2, 1] / [2, 4, 1] | `run_ec3.py`, `ec3_*.py`, `rerun_ec.sh`, `summarize_ec3.py`, `ec3_sep_extended.py` | `EC3-*.json`, `EC3x-*.json`, `EC3x-*.npz`, `EC3-summary.txt`, `EC3-sep-extended.txt` | ~2,8 ч (37 частей) + ~7 мин (EC3x) |
| EC4 | Классификация задач и режимов по замороженному правилу на основе EC1–EC3, ES (новых прогонов нет) | — | — (`docs/kan2/reports/classification-EC4*.md`) | — |
| EX1 | Гауссов RBF с подбираемой шириной (RBF-w) как дополнительный конкурент в клетках EC1 | `run_ex1.py`, `ex1_*.py`, `rerun_ex.sh` | `EX1-all.json` | ~41 с |
| EX2 | Полный класс EC5: МНК и обучение [1, 1], интерпретируемость восстановленной формулы, замер времени | `run_ex2.py`, `ex2_*.py`, `rerun_ex.sh` | `EX2-*.json` | ~5,5 мин (4 части) + 10 с замер |
| EX3 | Расширенные семейства точных представлений для сохранённых рёбер первого слоя | `run_ec3.py --save-edges`, `ex3_*.py`, `rerun_ex.sh`, `summarize_ex.py` | `EC3x-EX3_*.json`, `EC3x-EX3_*.npz`, `EX3-extended.txt`, `EX-summary.txt` | ~12 мин (16 частей) |
| xcheck | Идентифицирует ли невязка коллокации J(λ) = min_c ‖Rc − y‖² параметр формы λ (без данных) | `xcheck_vika.py`, `xcheck_vika_p2.py` | `xcheck-vika.txt` | n/r |

Численные проверки к доказательствам второго набора — в `experiments/scripts/kan2/proofs/` (mpmath и sympy; выводы — в `experiments/raw/kan2/proofs/`). Как перезапустить пакеты и сверить с сохранёнными результатами: [REPRODUCE.md](REPRODUCE.md#7-kan2-experiments) (на английском).

### Эксперименты ML-статьи (grant-kan)

Код и данные к статье `<authors>`, *`<title of the ML paper>`*, Pattern Analysis and Applications, `<year>`, DOI `<...>`. Протоколы заморожены до полных прогонов; статья ссылается на их версии. Все эксперименты — в `experiments/grant_kan/<id>/` (скрипты, `raw/`, `PROVENANCE*`, сгенерированные таблицы); общие драйверы — в `experiments/grant_kan/common/`, генераторы LaTeX — в `experiments/grant_kan/paper_gen/`.

**Установка.** То же окружение, что выше (`requirements.txt`). Эксперименту прогнозирования T-ML-11 дополнительно нужны Time-Series-Library и TimeKAN на закреплённых коммитах с нашими патчами и пакеты из `requirements-tslib.txt`:

```bash
.venv/bin/pip install -r requirements-tslib.txt   # только T-ML-11 (версии окружения полного прогона)
bash tools/setup_tslib.sh                         # third_party/: TSLib @ 4e938a1, TimeKAN @ 3a7c366 + патчи
# без сети / из зеркала: TSLIB_URL=<clone> TIMEKAN_URL=<clone> bash tools/setup_tslib.sh
```

`tools/setup_tslib.sh` применяет `experiments/grant_kan/T-ML-11/patches/` (патч сидов, `models/CalendarKAN.py` с аргументами `run.py`, журнал хода обучения; для TimeKAN — то же правило сидов и сохранение последнего неполного тестового батча; см. `patches/README.md`). Данные не скачиваются: положите `ETTh1.csv` и `ETTm1.csv` в `third_party/Time-Series-Library/dataset/ETT-small/`.

**Пересборка таблиц и рисунков по сохранённым сырым данным** (без обучения; всё вместе — около 12 с):

```bash
.venv/bin/python tools/reproduce_paper.py --list              # элемент статьи -> прогон, raw, provenance, анализ, генератор
.venv/bin/python tools/reproduce_paper.py --target T-ML-12c   # один эксперимент
.venv/bin/python tools/reproduce_paper.py --target all        # все; --manuscript DIR — ещё и сверка с DIR
```

`--target` заново выполняет анализ и генератор эксперимента по закоммиченным сырым данным, пишет во временный каталог и сверяет каждый результат с сохранённой копией; полный прогон он не запускает (печатает команду). Исходы (выигрыш / проигрыш / эквивалентность / не установлено) берутся из JSON анализа; генераторы их не пересчитывают.

| Эксп. | Каталог (`experiments/grant_kan/`) | Полный прогон (пути скриптов — относительно `experiments/grant_kan/`; `tools/` — в корне репозитория) | Анализ → генератор | В статье |
|---|---|---|---|---|
| T-ML-3 | `T-ML-3/`, `T-ML-3-rest/` | `python T-ML-3/tml3_p6.py --mode pilot --ladder 1\|2\|3 --init random-scaled …`; `sh T-ML-3-rest/run_rest.sh` (задайте `PY` в начале файла) | `analyse_ladder.py raw/p6-pilot-L*-scaled.jsonl` → `raw/ladder-analysis.json` | структура обученных рёбер (допуск целей) |
| T-ML-6 | `T-ML-6/` | `python T-ML-6/run_tml6_deriv.py --mode full --nproc 3`; доп.: `run_tml6_supp.py --mode supp` | `analyse_tml6.py` → `raw/analysis.json`, `tables/`; `gen_tml6_paper.py OUT` | производные по входу (рисунок, таблица приложения) |
| T-ML-8 | `T-ML-8/` | `python T-ML-8/run_tml8_ep_et.py --mode full`; контроли: `--mode controls` | `analyse_tml8.py` (корень вывода — переменная `PAPER_ML`) → `raw/analysis.json`, `tab_tml8.tex`, `fig_tml8.pdf` | пространство, выбранное по данным (EP/ET); семейство сплайнов в одном слое |
| T-ML-11 | `T-ML-11/` | `bash tools/setup_tslib.sh`; `python T-ML-11/full_tml11.py --tag full --workers 3 --threads 2 --supp` | `analyse_tml11.py --mode full --tag full` (сначала проверка полноты), `stats11.py` | календарные рёбра в долгосрочном прогнозировании (ETTh1/ETTm1) |
| T-ML-12 | `T-ML-12/` | `python T-ML-12/scripts/run_tml12.py --mode full --nproc 3 --region-errors` | `analyse_tml12_L.py --mode full --hypotheses` → `raw/L/full-analysis.json`; `paper_gen/gen_tml12.py` | число параметров до заданной точности (против B-сплайнов и глобальных базисов) |
| T-ML-12L | `T-ML-12/` (тот же прогон) | — | `analyse_region12.py raw/L/full.jsonl --json OUT` → `raw/L/full-region12.json`; `paper_gen/gen_tml12L.py` → `tables/tml12L_{hl,local,sens}.tex` | ошибка вблизи изломов и пиков |
| T-ML-12c | `T-ML-12c/` | `python T-ML-12c/time12c.py --modes 1:f64,4:f64,1:f32,4:f32 --reps 30` (замеры времени, план `plan12c.py`; машина без посторонней нагрузки) | `analyse12c.py` → `raw/analyse12c.json`; `paper_gen/gen_tml12c.py` → `tables/tml12c_cost.tex`, `tml12c_curves.{tex,pdf}` | стоимость вычисления при равной точности |
| T-ML-13 | `T-ML-13/` | `bash T-ML-13/run_full.sh` (две очереди; задайте `PY` и `PYTHONPATH` в начале файла) | `analyse_t13.py` → `raw/analysis_t13.json`; `make_tables_t13.py` → `tables/` | последовательности задач без хранения данных |
| E0, E4, E12 | `experiments/scripts/`, `experiments/raw/` | `run_E0.py`, `run_e4_tolerance.py`, `run_e4_tolerance_lower.py`, `run_e12_hetero.py`, `run_e12_scan_all_n.py` ([REPRODUCE.md](REPRODUCE.md)) | `make_tables*.py` | приложение (потолок приближения, окно допуска); разные порождающие функции на рёбрах |
| E5, E5b, E8, E13–E16 | как E0 | как в таблице выше | как выше | `<будет дополнено после перепрогона на текущем коде>` |

**Сырые данные и provenance.** Сырые JSONL/JSON каждого прогона — в `<id>/raw/` (T-ML-12: `raw/L/`). У каждого полного прогона есть запись о происхождении, создаваемая при запуске командой `python tools/write_provenance.py --run-dir <dir> --cmd "<command>"`: `PROVENANCE.md`/`.json` (коммит, ветка, флаг грязного дерева, `git status`, sha256 неотслеживаемого кода, версии пакетов, платформа, переменные потоков) и, для грязного дерева, `PROVENANCE.diff`. Файлы: `T-ML-6/PROVENANCE*.{md,diff}`, `T-ML-8/PROVENANCE.md`, `T-ML-11/raw/PROVENANCE-full.*`, `T-ML-12/PROVENANCE-*`, `T-ML-12c/raw/PROVENANCE*`, `T-ML-13/PROVENANCE-full.*`, `T-ML-3-rest/PROVENANCE.md`; у более ранних прогонов есть также `raw/*-meta.json`. Прогоны, сделанные до появления инструмента, имеют восстановленные записи (T-ML-6: diff восстановлен; T-ML-8: diff не восстановим). Плановые оценки процессорного времени (Apple silicon, 8 ядер): T-ML-12 ≈ 185 ч, T-ML-11 ≈ 110–130 ч, T-ML-13 ≈ 22 ч, T-ML-12c ≈ 5 ч.

## Статья

В подготовке две рукописи (специальные минимальные сплайны на рёбрах KAN; квазиинтерполяционная параметризация функций на рёбрах).

ML-статья (grant-kan): `<authors>`, *`<title of the ML paper>`*, Pattern Analysis and Applications, `<year>`, DOI `<...>`; архивная версия репозитория: `<Zenodo DOI>`.

## Цитирование

Сведения для цитирования будут добавлены после публикации.

## Лицензия

MIT, см. [LICENSE](LICENSE). Сторонний код, который загружает `tools/setup_tslib.sh` (Time-Series-Library, TimeKAN), и патчи к нему остаются под лицензиями этих проектов.
