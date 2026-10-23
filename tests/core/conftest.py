#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Настройка путей импорта для тестов валидационные тесты (tests/) (независимая валидация).

Модули `src/` импортируют друг друга по короткому имени (`from
minimal_spline_basis import ...`), поэтому каталог `src/` добавляется в
`sys.path`. Отдельно добавляется `reference/`, откуда берётся
НЕЗАВИСИМАЯ эталонная реализация `core_basis.py` (написана независимо
и не переиспользует код реализации).
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(os.path.dirname(HERE))  # repository root (tests/core -> root)
REF = os.path.join(PAPER, "reference")
RAW = os.path.join(os.path.dirname(HERE), "raw")  # tests/raw (gitignored)

for _p in (REF,):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.makedirs(RAW, exist_ok=True)
