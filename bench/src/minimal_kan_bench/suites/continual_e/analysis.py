"""Analysis kind ``continual-t13``: hypotheses H1, H1-lok, H2, rule 12, retain rule N2 and descriptive
summaries of T-ML-13 (former analyse_t13.py, verbatim in ``_t13analysis``) on the records of the task
``continual``.  ``analysis.json`` = the former raw/analysis_t13.json plus the keys ``kind`` and
``experiment``; tables = the former tab_t13_{hyp,cells,bwt}.tex.
"""
from __future__ import annotations

from typing import Any, Dict, List

from . import _t13analysis as A
from . import tables as TB


def analyse_continual(records: List[Dict[str, Any]], spec: Dict[str, Any]) -> Dict[str, Any]:
    from . import cells_from_records
    res = A.to_jsonable(A.analyse_cells(cells_from_records(records), spec.get("tag", "full")))
    res["kind"] = "continual-t13"
    return res


def _register() -> None:
    from ...analysis import register_analysis
    register_analysis("continual-t13", analyse_continual, TB.tables)


_register()
