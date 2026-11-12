"""Guard (phase 5): code, tests, tools and examples do not import the removed subpackages
(minimal_kan.core / kan2 / bench) and use no paths into the removed trees (experiments/paper-ml,
experiments/kan2, archive/). Docstrings and comments may mention them as history; the golden generator
(runs only at tag pre-cleanup-2026-11) and the guard tests themselves are exempt."""
import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRS = ("src", "bench", "tests", "tools", "examples")
EXEMPT = {"tests/library/data/golden/make_golden.py", "tests/test_no_removed_code.py",
          "tests/library/test_no_former_imports.py", "tests/bench_pkg/test_no_former_paths.py",
          "tests/bench_pkg/data/golden/make_golden_models.py", "tools/migrate_raw_paths.py"}
REMOVED_MODS = ("minimal_kan.core", "minimal_kan.kan2", "minimal_kan.bench")
REMOVED_PATH = re.compile(r"experiments/paper-ml|experiments/kan2(?![\w-])|(?<![\w-])archive/")


def _files():
    for d in DIRS:
        for p in (ROOT / d).rglob("*.py"):
            rel = p.relative_to(ROOT).as_posix()
            if "__pycache__" not in rel and "third_party" not in rel and rel not in EXEMPT:
                yield rel, p


def _hits(src):
    tree = ast.parse(src)
    docs = {id(n.body[0].value) for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and n.body
            and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module:
            if any(n.module == m or n.module.startswith(m + ".") for m in REMOVED_MODS) or (
                    n.module == "minimal_kan" and any(a.name in ("core", "kan2", "bench") for a in n.names)):
                yield n.lineno, f"from {n.module}"
        if isinstance(n, ast.Import):
            for a in n.names:
                if any(a.name == m or a.name.startswith(m + ".") for m in REMOVED_MODS):
                    yield n.lineno, f"import {a.name}"
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs and REMOVED_PATH.search(n.value):
            yield n.lineno, repr(n.value)[:80]


def test_no_imports_or_paths_into_removed_code():
    bad = [f"{rel}:{ln} {what}" for rel, p in _files() for ln, what in _hits(p.read_text(encoding="utf-8"))]
    assert not bad, "\n".join(bad)


def test_guard_detects():
    src = '"""archive/ ok in a docstring"""\nimport minimal_kan.core\nfrom minimal_kan import kan2\nP = "experiments/paper-ml/x"\n'
    assert len(list(_hits(src))) == 3
    assert not list(_hits('P = "experiments/kan2-step-time/results/raw/x"\n'))


DOC_REF = re.compile(r"(?<![\w/.-])(docs/[A-Za-z0-9_./-]+\.md)")


def test_doc_references_exist():
    """Every ``docs/...md`` path cited in src/ and bench/src/ (docstrings, comments, strings) exists."""
    missing = []
    for d in ("src", "bench/src"):
        for p in (ROOT / d).rglob("*.py"):
            if "__pycache__" in p.parts:
                continue
            for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                for ref in DOC_REF.findall(line):
                    if not (ROOT / ref).is_file():
                        missing.append(f"{p.relative_to(ROOT).as_posix()}:{i} {ref}")
    assert not missing, "\n".join(missing)
