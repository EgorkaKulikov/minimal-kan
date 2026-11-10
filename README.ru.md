# minimal-kan

English version: [README.md](README.md)

Сети Колмогорова–Арнольда (KAN), у которых функции рёбер — **квадратичные минимальные сплайны**.
Ребро — линейная комбинация базиса минимальных сплайнов, построенного по порождающей вектор-функции
(1, ρ, σ). Пространство кусков ребра (полиномиальное, тригонометрическое, гиперболическое,
экспоненциальное, затухающее колебательное) выбирается по данным, а базис сохраняет локальный носитель.
Значение ребра и его производные по входу и по параметру формы стоят в одной точке одинаково при любом
числе интервалов сетки. Все вычисления — в `float64` на PyTorch.

## Установка

Python 3.12 (проверено на 3.12.4), только CPU.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e .                 # библиотека
.venv/bin/pip install -e ".[dev,bench]"    # + pytest, ruff и стенд, нужные тестам
```

Для эксперимента с прогнозированием из ML-статьи нужны ещё Time-Series-Library и TimeKAN на
зафиксированных коммитах с нашими патчами — см. [docs/installation.md](docs/installation.md).

## Пример

[`examples/quickstart.py`](examples/quickstart.py) строит базис с порождающей (1, sin 4t, cos 4t),
слой с разными порождающими на двух входах и решает задачу наименьших квадратов для одного ребра.
Цель 1 + sin 4t − 0.5 cos 4t лежит в пространстве кусков, поэтому ошибка — на уровне округления
(`linf=3.6e-15`); у квадратичных B-сплайнов с теми же 12 коэффициентами она равна `linf=5.5e-03`.
Второй пример, [`examples/quickstart_kan2.py`](examples/quickstart_kan2.py), показывает пакет `kan2`.

```bash
.venv/bin/python examples/quickstart.py
```

## Устройство репозитория

| Путь | Что там |
|---|---|
| `src/minimal_kan/core/` | базис минимальных сплайнов, слой и сеть KAN, метод наименьших квадратов, выбор параметра формы и производная по нему, обучение, целевые функции, глобальные базисы для сравнения |
| `src/minimal_kan/bench/` | стенды ML-статьи: B-сплайновая KAN, календарная KAN для прогнозирования, `grant_bench` |
| `src/minimal_kan/kan2/` | специальные минимальные сплайны: произвольные порождающие, неравномерные сетки, квазиинтерполяция |
| `experiments/paper-ml/` | эксперименты ML-статьи, по папке на эксперимент: `scripts/`, `raw/`, `tables/`, записи о происхождении данных |
| `experiments/kan2/` | эксперименты пакета `kan2` |
| `experiments/PATHS-MOVED.md` | старый путь → новый после перестройки в октябре 2026 г. |
| `tests/`, `tools/`, `docs/` | тесты, служебные скрипты (`reproduce_paper.py`, `setup_tslib.sh`), документация |
| `archive/` | черновые и устаревшие материалы ([archive/README.md](archive/README.md)) |

## Документация и результаты

* [docs/math.md](docs/math.md) — порождающие пространства, носитель, допустимые параметры формы,
  измельчение сетки; [docs/api.md](docs/api.md) — публичный API (включая совместимый с efficient-kan
  `KANLinear`).
* Результаты ML-статьи — таблицы и рисунки в `experiments/paper-ml/<id>/tables/` и `figures/`;
  как их получить из сохранённых данных — [docs/reproduce-paper-ml.md](docs/reproduce-paper-ml.md),
  проверка — `tools/reproduce_paper.py --target all`.
* Тесты: `.venv/bin/pip install -e ".[dev,bench]"`, затем `.venv/bin/python -m pytest -q`.

## Статьи

* Е. К. Куликов, А. А. Макаров. *Kolmogorov–Arnold networks with minimal-spline edges: matching the
  edge space to the target* — рукопись готовится к подаче. Как воспроизвести
  каждую таблицу и рисунок: [docs/reproduce-paper-ml.md](docs/reproduce-paper-ml.md).
* Свойства базиса, на которые опирается код, доказаны в сопутствующей работе тех же авторов.

## Лицензия

MIT, см. [LICENSE](LICENSE). Сторонний код, который загружает `tools/setup_tslib.sh`
(Time-Series-Library, TimeKAN), и патчи к нему остаются под лицензиями этих проектов.
