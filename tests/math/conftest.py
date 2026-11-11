"""pytest configuration for tests/math.

Adds ``tests/math/_ref`` to ``sys.path``: it holds the two INDEPENDENT references
``q_common.py`` (float / mpmath / Fraction basis by thm:repr (ia)) and ``s_core.py``
(mpmath, global formulas eq:aN / thm:repr). They deliberately do not reuse the library
and must not be replaced by ``minimal_kan.basis.reference``.

``tests/math/data`` holds the outputs of the former scripts
``experiments/kan2/scripts/proofs/*.py`` (``experiments/kan2/raw/proofs/``) that the
tests compare against.
"""
import sys
from pathlib import Path

REF = Path(__file__).resolve().parent / "_ref"

if str(REF) not in sys.path:
    sys.path.insert(0, str(REF))
