# minimal-kan

English version: [README.md](README.md)

Исследовательский прототип **слоя сети Колмогорова–Арнольда (KAN), у которого функции на рёбрах — квадратичные минимальные сплайны**.

* Функция на ребре — линейная комбинация минимально-сплайнового базиса ω_j на равномерной сетке, построенного по **порождающей вектор-функции** (1, ρ, σ).
* Реализованы три семейства порождающих:
  * полиномиальное `B`: (1, t, t²) — частный случай, дающий классические квадратичные B-сплайны;
  * тригонометрическое `T`: (1, sin γt, cos γt);
  * гиперболическое `H`: (1, sh κt, ch κt) (общий вид (1, sh pt, ch qt)).
* На рёбрах одного слоя допускаются разные порождающие (своя для каждой входной координаты).
* Для однослойной сети коэффициенты можно получить **прямым МНК-решением** вместо градиентного обучения.
* Параметр формы (γ или κ) можно **оценить по данным** (обучаемый параметр или двухэтапная оценка).
* Все вычисления — в `float64` на PyTorch; базис дифференцируем (autograd) по входам и параметрам формы.

## Установка

Требуется **Python 3.12** (проверено на 3.12.4).

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Модули `src/` импортируют друг друга по короткому имени (`from minimal_spline_basis import ...`); устанавливаемого пакета нет — достаточно добавить `src/` в `sys.path` (тесты и скрипты экспериментов делают это сами).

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
| `reference/core_basis.py` | Независимая эталонная реализация базиса на NumPy (используется только перекрёстными тестами) |
| `src/implementation-notes.md` | Заметки о реализации |

## Тесты

```bash
cd tests
python -m pytest -q
```
Результат на эталонной машине (Apple silicon, 8 ядер, Python 3.12.4, torch 2.13.0): **202 passed, 3 warnings, ~80 с**.
Тесты пишут вспомогательный вывод в `tests/raw/` (исключён из git). Файлы `tests/diag_*.py` и `tests/v2_baseline_gap.py` — самостоятельные диагностики, pytest их не собирает (полный прогон `v2_baseline_gap.py` ≈ 12 мин).

Обозначения в комментариях и именах тестов: **TP-N** — номера проверяемых свойств базиса (TP-1 разбиение единицы, TP-2 носитель, TP-3 воспроизведение порождающей, TP-4 C¹-гладкость, TP-5 производные против autograd / конечных разностей, TP-6 совпадение с B-сплайнами, TP-7 неотрицательность, TP-8 dense ≡ sparse, TP-9 (не)инвариантность к сдвигу, TP-10 бюджет параметров, TP-11 воспроизводимость, TP-12 логирование клиппинга, TP-13/14 gate отвергает / пропускает). Прочие короткие метки (A1–A10 рабочие предположения, D1–D11 определения, P/Q пред- и постусловия, W-/F- предупреждения и режимы отказа реализации, L-N известные ограничения) — якоря внутренней спецификации; ограничения перечислены в `src/implementation-notes.md`.

## Эксперименты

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

## Статья

Рукопись в подготовке.

## Цитирование

Сведения для цитирования будут добавлены после публикации.

## Лицензия

Будет определена позже (приватный репозиторий).
