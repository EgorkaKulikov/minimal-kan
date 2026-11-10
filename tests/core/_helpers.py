#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared test setup for tests/core (a plain module, imported explicitly).

Adds the repository's ``reference/`` directory to ``sys.path``: it holds the
INDEPENDENT reference implementation ``core_basis.py`` (written separately and
not reusing the library code). The library itself is imported as the installed
package ``minimal_kan`` and needs no path change. Also creates ``tests/raw``
(gitignored) for diagnostic output.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # repository root (tests/core -> root)
REF = os.path.join(ROOT, "reference")
RAW = os.path.join(os.path.dirname(HERE), "raw")  # tests/raw (gitignored)

if REF not in sys.path:
    sys.path.insert(0, REF)

os.makedirs(RAW, exist_ok=True)
