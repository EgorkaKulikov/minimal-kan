"""Tables from analysis.json: Markdown (for README / reports) and LaTeX (booktabs, for papers)."""
from __future__ import annotations

import math
from typing import Any, Dict, List

__all__ = ["comparison_rows", "markdown_comparisons", "latex_comparisons", "markdown_cells",
           "fmt", "sci"]


def sci(x: Any, digits: int = 2, *, missing: str = "---", zero: str = None, space: bool = False,
        math_mode: bool = True) -> str:
    """The single m·10^e formatter for LaTeX tables: ``$1.00\\cdot10^{-4}$``.

    The mantissa is rounded by Python's ``e`` format, so it is always in [1, 10) after rounding
    (9.996e-5 -> 1.00·10^{-4}, never 10.00·10^{-5}).  None, nan and +-inf -> ``missing``; 0 -> ``zero`` if
    given, else ``0.00·10^{0}``.  ``space``: ``\\cdot 10`` instead of ``\\cdot10``; ``math_mode``: wrap in $...$.
    """
    if x is None:
        return missing
    x = float(x)
    if not math.isfinite(x):
        return missing
    if x == 0 and zero is not None:
        return zero
    m, e = f"{x:.{int(digits)}e}".split("e")
    body = rf"{m}\cdot{' ' if space else ''}10^{{{int(e)}}}"
    return f"${body}$" if math_mode else body


def fmt(x: Any, digits: int = 3) -> str:
    if x is None:
        return "--"
    if isinstance(x, float):
        if not math.isfinite(x):
            return "--"
        return f"{x:.{digits}g}" if (abs(x) >= 1e-3 or x == 0) else f"{x:.{max(1, digits - 1)}e}"
    return str(x)


def comparison_rows(analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for rival, c in (analysis.get("comparisons") or {}).items():
        st, ci = c["sign"], c["median_ci"]
        rows.append({"rival": rival, "cells": st["n"], "wins": st["pos"],
                     "median": ci.get("median"), "lo": ci.get("lo"), "hi": ci.get("hi"),
                     "p": st["p"], "verdict": c["verdict"]})
    return rows


def markdown_comparisons(analysis: Dict[str, Any]) -> str:
    ours = analysis.get("ours", "?")
    head = (f"| rival | cells | {ours} better | median E_rival/E_{ours} [95% CI] | p (sign) | verdict |\n"
            "|---|---|---|---|---|---|")
    lines = [head]
    for r in comparison_rows(analysis):
        lines.append(f"| {r['rival']} | {r['cells']} | {r['wins']} | {fmt(r['median'])} "
                     f"[{fmt(r['lo'])}, {fmt(r['hi'])}] | {fmt(r['p'])} | {r['verdict']} |")
    return "\n".join(lines) + "\n"


def _tex(s: str) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def latex_comparisons(analysis: Dict[str, Any], caption: str = "", label: str = "") -> str:
    ours = _tex(analysis.get("ours", "?"))
    out = [r"\begin{table}[ht]", r"\centering"]
    if caption:
        out.append(rf"\caption{{{caption}}}")
    if label:
        out.append(rf"\label{{{label}}}")
    out += [r"\begin{tabular}{lrrlrl}", r"\toprule",
            rf"Rival & cells & {ours} better & median $E_\mathrm{{rival}}/E_\mathrm{{{ours}}}$ [95\% CI]"
            r" & $p$ & verdict \\", r"\midrule"]
    for r in comparison_rows(analysis):
        out.append(rf"{_tex(r['rival'])} & {r['cells']} & {r['wins']} & {fmt(r['median'])} "
                   rf"[{fmt(r['lo'])}, {fmt(r['hi'])}] & {fmt(r['p'])} & {_tex(r['verdict'])} \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out) + "\n"


def markdown_cells(analysis: Dict[str, Any]) -> str:
    per = analysis.get("per_cell") or {}
    methods = sorted(per)
    cells = analysis.get("cells") or []
    lines = ["| cell | " + " | ".join(methods) + " |", "|---" * (len(methods) + 1) + "|"]
    for c in cells:
        lines.append(f"| {c} | " + " | ".join(fmt(per[m].get(c)) for m in methods) + " |")
    return "\n".join(lines) + "\n"
