# minimal-kan

English version: [README.md](README.md)

Сети Колмогорова–Арнольда (KAN), у которых функции рёбер — **квадратичные минимальные сплайны**.
Ребро — линейная комбинация базиса минимальных сплайнов, построенного по порождающей вектор-функции
(1, ρ, σ). Порождающее пространство ребра (полиномиальное, тригонометрическое, гиперболическое,
экспоненциальное, затухающее колебательное или заданное пользователем) выбирается под данные, а базис
сохраняет локальный носитель (в каждой точке отличны от нуля три функции) на равномерных и неравномерных
сетках. Значение ребра и его производные по входу и по параметру формы стоят в одной точке одинаково при
любом числе интервалов сетки. Все вычисления — в `float64` на PyTorch.

## Установка

Python 3.12 (проверено на 3.12.4), только CPU.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev,bench]"    # библиотека + pytest, ruff и внешние базовые модели
.venv/bin/pip install -e bench             # база экспериментов (пакет minimal_kan_bench, команда mkbench)
```

Одна команда `pip install -e .` ставит только библиотеку с её зависимостями (torch, numpy, mpmath); scipy
и matplotlib приходят с базой экспериментов. Ни один из двух пакетов не опубликован на PyPI: база
экспериментов требует `minimal-kan>=2.0,<3`, поэтому оба пакета ставятся из одного клона, как выше (колесо
одного `bench/` библиотеку не найдёт). Дополнительные наборы зависимостей, точное окружение сохранённых прогонов и сторонний код
эксперимента с прогнозированием — [docs/installation.md](docs/installation.md).

## Пример

[`examples/quickstart.py`](examples/quickstart.py) строит базис с порождающей (1, sin 4t, cos 4t), слой
KAN с разными порождающими на двух входах и прямую подгонку методом наименьших квадратов. Цель лежит в
линейной оболочке порождающей `T`, поэтому подгонка точна до округления (`linf=3.6e-15`), а квадратичные
B-сплайны с теми же 12 коэффициентами дают `linf=5.5e-03`.
[`examples/quickstart_layers.py`](examples/quickstart_layers.py) — неравномерная сетка Шишкина с порождающей
(1, t, e^{-λt}), квазиинтерполяция и KAN, рёбра которого хранятся узловыми значениями.

## Устройство репозитория

| Путь | Содержимое |
|---|---|
| `src/minimal_kan/basis/` | порождающие пространства, сетки, `MinimalSplineBasis`, проверки допустимости, эталон mpmath |
| `src/minimal_kan/nn/` | `EdgeSpec`, `KANLayer`, `KAN`, `KANLinear` (сигнатура efficient-kan), инициализация |
| `src/minimal_kan/fit/` | прямой МНК, квазиинтерполяция, точное измельчение сетки, обучаемый параметр формы |
| `src/minimal_kan/baselines/` | конкурирующие базисы и слои (B-сплайн, Чебышёв, Фурье, RBF), MLP, обёртки pykan / efficient-kan |
| `bench/` | база экспериментов `minimal_kan_bench`: конфиги, реестры, один цикл обучения, запуск, статистика, таблицы, `mkbench`; `common/` — общие численные блоки; `suites/` — типы задач семейств экспериментов |
| `experiments/<имя>/` | один эксперимент — один каталог: протокол, конфиг, описание анализа, сохранённые результаты ([список](experiments/INDEX.md)) |
| `tests/` | `library/` (библиотека), `bench_pkg/` (база и все эксперименты), `math/` (символьные и высокоточные проверки теории) |
| `tools/` | `setup_tslib.sh` (сторонний код прогнозирования), `data_manifest.py` (sha256 сохранённых данных), штампы происхождения |

## Эксперименты

```bash
mkbench list                                      # типы задач, методы, цели, метрики, эксперименты
mkbench verify experiments/lsq-accuracy-ceiling   # повторить анализ на сохранённых данных и сравнить
mkbench verify --all                              # то же для всех экспериментов (числа и вердикты)
mkbench run <имя> --workers 4                     # запустить (или продолжить) эксперимент
mkbench resample <имя> --cells 4 --seeds 1        # переобучить выборку сохранённых заданий, сравнить
```

Результаты — `experiments/<имя>/results/analysis.json` и `results/tables/`; за их пределами репозиторий
ничего не утверждает. Устройство эксперимента — [docs/experiments.md](docs/experiments.md),
воспроизведение — [docs/reproduce.md](docs/reproduce.md).

## Тесты

```bash
.venv/bin/python -m pytest -q -m "not slow and not reference_platform"   # как в CI
.venv/bin/python -m pytest -q                                            # полный набор (эталонная платформа)
```

## Документация

[docs/architecture.md](docs/architecture.md), [docs/api.md](docs/api.md), [docs/math.md](docs/math.md),
[docs/experiments.md](docs/experiments.md), [docs/reproduce.md](docs/reproduce.md),
[docs/installation.md](docs/installation.md), [CHANGELOG.md](CHANGELOG.md).

## Статьи

* Е. К. Куликов, А. А. Макаров. *Kolmogorov–Arnold networks with minimal-spline edges: matching the
  edge space to the target* — рукопись готовится к подаче.
* Свойства базиса, на которые опирается код, доказаны в сопутствующих работах тех же авторов.

## Лицензия

MIT, см. [LICENSE](LICENSE). Сторонний код, который загружает `tools/setup_tslib.sh`
(Time-Series-Library, TimeKAN), и патчи к нему остаются под лицензиями этих проектов.
