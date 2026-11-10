#!/usr/bin/env python3
"""Single entry point: tables and figures of the grant-kan ML paper (PAA) from the stored raw data.

  python tools/reproduce_paper.py --list               # every paper item -> experiment, full-run command,
                                                       #   analysis, generator, raw, provenance
  python tools/reproduce_paper.py --target T-ML-12c    # rerun analysis + generator on the stored raw data
  python tools/reproduce_paper.py --target all         # every target that has an analysis step
  python tools/reproduce_paper.py --target T-ML-12 --manuscript <paper>/manuscript/generated

--target never starts a full experiment run (those take hours to days); it prints the command instead.
Analyses that can write elsewhere write into --out (default: a fresh temporary directory). Analyses that
only write next to their raw data are run in place; the stored file is backed up first, compared with
the new one and restored, so the committed results never change. Every output that has a stored copy
in the repository is compared with it: byte-identical, 'same JSON' (equal after key sorting), or
'DIFFERS' (with the differing top-level keys for JSON); a missing stored copy that is expected is an
error. Outputs without a stored copy (and matplotlib PDFs, which are not byte-reproducible) are reported
as 'not compared'. The final line counts compared and not-compared outputs; targets without an analysis
step are reported as 'no analysis step', not as a success. With --manuscript DIR the generated files are
also compared with the files of the same name in DIR (this covers most 'not compared' outputs).
"""
from __future__ import annotations

import argparse
import filecmp
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GK = "experiments/paper-ml"
PY = "{py}"          # replaced by sys.executable
OUT = "{out}"        # replaced by the output directory of the target

# Each target: paper items, full-run command (printed only), raw data, provenance, steps run by --target.
# A step: cmd (list, run from the repository root), protect (files written in place: backed up,
# compared, restored), compare (list of (produced, stored) pairs; stored may be None = no stored copy
# in the repository: reported as 'not compared').
TARGETS = [
    dict(id="T-ML-6", items="sec. mech-deriv: fig:deriv; supp. sup:tab-deriv; H6b/H6c tables",
         run=f"python {GK}/T-ML-6/run_tml6_deriv.py --mode full --nproc 3   (supp.: run_tml6_supp.py --mode supp)",
         raw=f"{GK}/T-ML-6/raw/full.jsonl, full-lsq.json, full-S.json, supp-L2.jsonl",
         prov=f"{GK}/T-ML-6/PROVENANCE.md, PROVENANCE-full.diff, PROVENANCE-supp.md",
         steps=[dict(cmd=[PY, f"{GK}/T-ML-6/analyse_tml6.py", "--out", f"{OUT}/analysis.json",
                          "--tex-dir", f"{OUT}/tables"],
                     compare=[(f"{OUT}/analysis.json", f"{GK}/T-ML-6/raw/analysis.json"),
                              (f"{OUT}/tables/tab_tml6_H6b.tex", f"{GK}/T-ML-6/tables/tab_tml6_H6b.tex"),
                              (f"{OUT}/tables/tab_tml6_H6c.tex", f"{GK}/T-ML-6/tables/tab_tml6_H6c.tex")]),
                dict(cmd=[PY, f"{GK}/T-ML-6/gen_tml6_paper.py", OUT],
                     compare=[(f"{OUT}/tml6_deriv_fig.tex", None), (f"{OUT}/tml6_cells_supp.tex", None),
                              (f"{OUT}/tml6_deriv.pdf", None)])]),
    dict(id="T-ML-8", items="sec. shape-data (RQ2), sec. arch-one (RQ3); supp. tab_tml8, fig_tml8, controls",
         run=f"python {GK}/T-ML-8/run_tml8_ep_et.py --mode full   (controls: --mode controls)",
         raw=f"{GK}/T-ML-8/raw/full.jsonl, full-lsq.json, controls.jsonl, controls-lsq.json",
         prov=f"{GK}/T-ML-8/PROVENANCE.md, raw/full-meta.json, raw/controls-meta.json",
         steps=[dict(cmd=[PY, f"{GK}/T-ML-8/analyse_tml8.py"], env={"PAPER_ML": OUT},
                     protect=[f"{GK}/T-ML-8/raw/analysis.json"],
                     compare=[(f"{OUT}/manuscript/tables/tab_tml8.tex", None),
                              (f"{OUT}/manuscript/figures/fig_tml8.pdf", None)])]),
    dict(id="T-ML-3", items="sec. arch-structure (one sentence, ladder admission)",
         run=f"python {GK}/T-ML-3/tml3_p6.py --mode pilot --ladder 1|2|3 --init random-scaled ...; "
             f"sh {GK}/T-ML-3-rest/run_rest.sh",
         raw=f"{GK}/T-ML-3/raw/p6-pilot-L*-scaled.jsonl, {GK}/T-ML-3-rest/raw/",
         prov=f"{GK}/T-ML-3/raw/*-meta.json, {GK}/T-ML-3-rest/PROVENANCE.md",
         steps=[dict(cmd=[PY, f"{GK}/T-ML-3/analyse_ladder.py", f"{GK}/T-ML-3/raw/p6-pilot-L1-scaled.jsonl",
                          f"{GK}/T-ML-3/raw/p6-pilot-L2-scaled.jsonl",
                          f"{GK}/T-ML-3/raw/p6-pilot-L3-equiv-from-L2.jsonl"],
                     protect=[f"{GK}/T-ML-3/raw/ladder-analysis.json"])]),
    dict(id="T-ML-12", items="sec. mech-params: tab:params-b, tab:params-g, tab:params-cells, fig:err-params, "
                             "fig:thesis-params; supp. tab:params-superseded, Chebyshev line",
         run=f"python {GK}/T-ML-12/scripts/run_tml12.py --mode full --nproc 3 --region-errors   (~185 CPU-h)",
         raw=f"{GK}/T-ML-12/raw/L/full.jsonl",
         prov=f"{GK}/T-ML-12/PROVENANCE-pilot-r13.md, PROVENANCE-full-analysis.{{md,json,diff}}, full.md",
         steps=[dict(cmd=[PY, f"{GK}/T-ML-12/scripts/analyse_tml12_L.py", "--mode", "full", "--hypotheses"],
                     protect=[f"{GK}/T-ML-12/raw/L/full-analysis.json", f"{GK}/T-ML-12/raw/L/full-times.json"]),
                dict(cmd=[PY, f"{GK}/paper_gen/gen_tml12.py", f"{GK}/T-ML-12/raw/L/full-analysis.json",
                          "--raw", f"{GK}/T-ML-12/raw/L/full.jsonl", "--out", OUT],
                     compare=[(f"{OUT}/{n}", f"{GK}/T-ML-12/tables/{n}")
                              for n in ("tml12_hb.tex", "tml12_hg.tex", "tml12_superseded.tex")]
                             + [(f"{OUT}/{n}", None) for n in (
                                 "tml12_cells.tex", "tml12_cheb_line.tex", "tml12_curves.tex", "tml12_curves.pdf")])]),
    dict(id="T-ML-12L", items="sec. cost-local: tab:local; supp. tab:local-bases, tab:local-sens, fig:thesis-local",
         run="same run as T-ML-12 (--region-errors)",
         raw=f"{GK}/T-ML-12/raw/L/full.jsonl", prov="as T-ML-12",
         steps=[dict(cmd=[PY, f"{GK}/T-ML-12/scripts/analyse_region12.py", f"{GK}/T-ML-12/raw/L/full.jsonl",
                          "--json", f"{OUT}/full-region12.json"],
                     compare=[(f"{OUT}/full-region12.json", f"{GK}/T-ML-12/raw/L/full-region12.json")]),
                dict(cmd=[PY, f"{GK}/paper_gen/gen_tml12L.py", f"{OUT}/full-region12.json", "--out", OUT],
                     compare=[(f"{OUT}/{n}", f"{GK}/T-ML-12/tables/{n}")
                              for n in ("tml12L_hl.tex", "tml12L_local.tex", "tml12L_sens.tex")])]),
    dict(id="T-ML-12c", items="sec. cost-compute: tab:cost, tab:cost-cells, fig:cost",
         run=f"python {GK}/T-ML-12c/time12c.py --modes 1:f64,4:f64,1:f32,4:f32 --reps 30   "
             "(timing; plan from plan12c.py; ~5 h, machine without other load)",
         raw=f"{GK}/T-ML-12c/raw/time12c.jsonl", prov=f"{GK}/T-ML-12c/raw/PROVENANCE.md, PROVENANCE-analyse.md",
         steps=[dict(cmd=[PY, f"{GK}/T-ML-12c/analyse12c.py"], protect=[f"{GK}/T-ML-12c/raw/analyse12c.json"]),
                dict(cmd=[PY, f"{GK}/paper_gen/gen_tml12c.py", f"{GK}/T-ML-12c/raw/analyse12c.json",
                          "--times", f"{GK}/T-ML-12c/raw/time12c.jsonl", "--out", OUT],
                     compare=[(f"{OUT}/{n}", f"{GK}/T-ML-12c/tables/{n}")
                              for n in ("tml12c_cost.tex", "tml12c_curves.tex", "tml12c_curves.pdf")])]),
    dict(id="thesis-figs", items="fig:thesis-params, fig:thesis-local (and thesis_cost)",
         run="(no run; reads the T-ML-12, T-ML-12L and T-ML-12c outputs)", raw="as T-ML-12, T-ML-12c", prov="-",
         steps=[dict(cmd=[PY, f"{GK}/paper_gen/gen_thesis_figs.py", "--l-raw", f"{GK}/T-ML-12/raw/L/full.jsonl",
                          "--l-analysis", f"{GK}/T-ML-12/raw/L/full-analysis.json",
                          "--times", f"{GK}/T-ML-12c/raw/time12c.jsonl",
                          "--region", f"{GK}/T-ML-12/raw/L/full-region12.json", "--out", OUT],
                     compare=[(f"{OUT}/{n}", None) for n in ("thesis_params.tex", "thesis_local.tex",
                                                             "thesis_cost.tex")])]),
    dict(id="fig-bases", items="sec. 3: fig:bases", run="(no run; deterministic computation, ~2 s)",
         raw="-", prov="-",
         steps=[dict(cmd=[PY, f"{GK}/paper_gen/gen_fig_bases.py", "--out", OUT],
                     compare=[(f"{OUT}/{n}", None) for n in ("fig_bases_fig.tex", "fig_bases.json", "fig_bases.pdf")])]),
    dict(id="T-ML-13", items="sec. continual: tab:t13-hyp, tab:t13-cells, tab:t13-bwt, fig_t13",
         run=f"bash {GK}/T-ML-13/run_full.sh   (two queues, ~22 h; python: .venv or PY=...)",
         raw=f"{GK}/T-ML-13/raw/full_*.jsonl, full_*_state.json", prov=f"{GK}/T-ML-13/PROVENANCE-full.md",
         steps=[dict(cmd=[PY, f"{GK}/T-ML-13/analyse_t13.py", "--out", f"{OUT}/analysis_t13.json"],
                     compare=[(f"{OUT}/analysis_t13.json", f"{GK}/T-ML-13/raw/analysis_t13.json")]),
                dict(cmd=[PY, f"{GK}/T-ML-13/make_tables_t13.py", "--json", f"{OUT}/analysis_t13.json",
                          "--outdir", f"{OUT}/tables"],
                     compare=[(f"{OUT}/tables/{n}", f"{GK}/T-ML-13/tables/{n}") for n in (
                         "tab_t13_hyp.tex", "tab_t13_cells.tex", "tab_t13_bwt.tex", "fig_t13.pdf")])]),
    dict(id="T-ML-11", items="sec. signals: tab:signals (arms A-D, bases), fig:signal; supp. forecasting block",
         run="bash tools/setup_tslib.sh; python " + GK + "/T-ML-11/full_tml11.py --tag full --workers 3 "
             "--threads 2 --supp   (~110-130 CPU-h)",
         raw=f"{GK}/T-ML-11/raw/full.jsonl", prov=f"{GK}/T-ML-11/raw/PROVENANCE-full.md",
         steps=[dict(cmd=[PY, f"{GK}/T-ML-11/analyse_tml11.py", "--mode", "full", "--tag", "full",
                          "--out", OUT, "--tables", OUT],
                     compare=[(f"{OUT}/full-analysis.json", f"{GK}/T-ML-11/raw/full-analysis.json")]
                             + [(f"{OUT}/{n}", f"{GK}/T-ML-11/tables/{n}")
                                for n in ("tab_tml11_arms.tex", "tab_tml11_bases.tex", "tab_tml11_supp.tex")])]),
    dict(id="legacy-E", items="supp. E0 ceiling, E4 tolerance window; sec. hetero (E12); E8, E5, E5b, E13-E16 "
                              "(re-run pending)",
         run="python -u experiments/paper-ml/E0/scripts/run_E0.py; experiments/paper-ml/E4/scripts/run_e4_tolerance.py, "
             "run_e4_tolerance_lower.py; experiments/paper-ml/E12/scripts/run_e12_hetero.py, run_e12_scan_all_n.py   "
             "(see docs/reproduce-paper-ml.md sec. 3; they overwrite experiments/paper-ml/<E>/raw/)",
         raw="experiments/paper-ml/E0/raw/E0-run.txt, E4/raw/e4-tolerance*.json, E12/raw/E12-hetero.json, "
             "E12/raw/E12-scan-all-n.json",
         prov="docs/reproduce-paper-ml.md sec. 4 (comparison with the stored results)", steps=[]),
]


def _sub(x, out):
    return x.replace(PY, sys.executable).replace(OUT, out)


def _canon_json(path):
    with open(path) as f:
        return json.dumps(json.load(f), sort_keys=True)          # NaN -> "NaN": comparable as text


NOT_COMPARED = "not compared"


def compare(new, old, required=True):
    """'identical' | 'same JSON' | 'not compared ...' | 'DIFFERS ...' | 'MISSING ...'.

    old=None: no stored copy in the repository -> 'not compared'. A stored copy that is named but absent
    is an error ('MISSING stored copy') when required, otherwise 'not compared' (used for --manuscript)."""
    if not os.path.exists(new):
        return "MISSING output"
    if old is None:
        return NOT_COMPARED + " (no stored copy)"
    if not os.path.exists(old):
        return ("MISSING stored copy " + os.path.relpath(old, ROOT)) if required \
            else NOT_COMPARED + " (no file of that name)"
    if filecmp.cmp(new, old, shallow=False):
        return "identical"
    if new.endswith(".pdf"):
        return NOT_COMPARED + " (PDF differs byte-wise; matplotlib PDFs are not byte-reproducible)"
    if new.endswith(".json"):
        try:
            if _canon_json(new) == _canon_json(old):
                return "same JSON (key order differs)"
            a, b = json.load(open(new)), json.load(open(old))
            keys = sorted(k for k in set(a) | set(b)
                          if json.dumps(a.get(k), sort_keys=True) != json.dumps(b.get(k), sort_keys=True))
            return "DIFFERS in keys " + ", ".join(keys[:8])
        except (ValueError, AttributeError):
            pass
    return "DIFFERS"


def run_target(t, out, manuscript=None, tally=None):
    """Run the steps of one target. Returns True (ok), False (problems) or None (no analysis step)."""
    tally = tally if tally is not None else {"compared": 0, "not compared": 0}
    print(f"== {t['id']}: {t['items']}")
    print(f"   full run (not started): {t['run']}")
    if not t["steps"]:
        print("   no analysis step here: NOT CHECKED (see the full-run command)")
        return None
    ok = True
    for st in t["steps"]:
        cmd = [_sub(c, out) for c in st["cmd"]]
        env = dict(os.environ, OMP_NUM_THREADS="1", MPLBACKEND="Agg")
        env.update({k: _sub(v, out) for k, v in st.get("env", {}).items()})
        backups = []
        for p in st.get("protect", []):
            b = os.path.join(out, "stored", p.replace("/", "__"))
            os.makedirs(os.path.dirname(b), exist_ok=True)
            shutil.copy2(os.path.join(ROOT, p), b)
            backups.append((p, b))
        print("   $ " + " ".join(os.path.relpath(c, ROOT) if c.startswith(ROOT) else c for c in cmd))
        r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
        log = os.path.join(out, f"{t['id']}-step{t['steps'].index(st)}.log")
        open(log, "w").write(r.stdout + r.stderr)
        if r.returncode != 0:
            ok = False
            tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
            print(f"     rc={r.returncode} (log {log}): " + " | ".join(tail))
        for p, b in backups:                                   # in-place output: compare, then restore
            res = compare(os.path.join(ROOT, p), b)
            print(f"     {p}: {res} (stored copy restored)")
            shutil.copy2(b, os.path.join(ROOT, p))
            tally["not compared" if res.startswith(NOT_COMPARED) else "compared"] += 1
            ok = ok and not res.startswith(("DIFFERS", "MISSING"))
        for new, old in st.get("compare", []):
            new = _sub(new, out)
            res = compare(new, os.path.join(ROOT, old) if old else None)
            line = f"     {os.path.relpath(new, out)}: {res}"
            if manuscript:
                line += f"; manuscript: {compare(new, os.path.join(manuscript, os.path.basename(new)), required=False)}"
            print(line)
            tally["not compared" if res.startswith(NOT_COMPARED) else "compared"] += 1
            ok = ok and not res.startswith(("DIFFERS", "MISSING"))
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true", help="print every paper item and its pipeline")
    g.add_argument("--target", help="target id (see --list) or 'all'")
    ap.add_argument("--out", default=None, help="output directory (default: new temporary directory)")
    ap.add_argument("--manuscript", default=None, help="also compare with this generated/ directory")
    a = ap.parse_args(argv)
    if a.list:
        for t in TARGETS:
            print(f"{t['id']}\n  paper:      {t['items']}\n  full run:   {t['run']}\n  raw:        {t['raw']}\n"
                  f"  provenance: {t['prov']}")
            for st in t["steps"]:
                print("  analysis:   " + " ".join(c.replace(PY, "python") for c in st["cmd"]))
        return 0
    ids = [t["id"] for t in TARGETS]
    sel = TARGETS if a.target == "all" else [t for t in TARGETS if t["id"] == a.target]
    if not sel:
        ap.error(f"unknown target {a.target!r}; one of: all, " + ", ".join(ids))
    out = os.path.abspath(a.out or tempfile.mkdtemp(prefix="reproduce_paper-"))
    os.makedirs(out, exist_ok=True)
    print(f"output directory: {out}")
    tally = {"compared": 0, "not compared": 0}
    res = {t["id"]: run_target(t, out, a.manuscript, tally) for t in sel}
    bad = [k for k, v in res.items() if v is False]
    unchecked = [k for k, v in res.items() if v is None]
    summary = (f"{tally['compared']} outputs compared with stored copies, "
               f"{tally['not compared']} not compared (no stored copy or PDF)")
    if unchecked:
        summary += "; no analysis step (not checked): " + ", ".join(unchecked)
    print("result: " + (summary + "; no differences among compared outputs" if not bad
                        else "problems in " + ", ".join(bad) + "; " + summary))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
