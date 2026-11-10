#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""pytest configuration for tests/core.

Path setup lives in the plain module ``_helpers`` (adds ``reference/`` to
``sys.path`` for the independent reference ``core_basis.py``; the library is the
installed package ``minimal_kan``). Test modules import ``_helpers`` explicitly;
importing it here as well makes the setup apply to every test in this folder.
"""

import _helpers  # noqa: F401
