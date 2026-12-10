"""Guard (phase 5): code, tests, tools and examples do not import the removed subpackages
(minimal_kan.core / kan2 / bench) and use no paths into the removed trees (experiments/paper-ml,
experiments/kan2, archive/). Docstrings and comments may mention them as history; the golden generator
(runs only at tag pre-cleanup-2026-11) and the guard tests themselves are exempt."""
import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRS = ("src", "bench", "tests", "tools", "examples", "docs/mini-kan-v23", "experiments/_support")
EXEMPT = {"tests/library/data/golden/make_golden.py", "tests/test_no_removed_code.py",
          "tests/library/test_no_former_imports.py", "bench/tests/test_no_former_paths.py",
          "bench/tests/data/golden/make_golden_models.py"}
ROOT_FILES = ("conftest.py",)
REMOVED_MODS = ("minimal_kan.core", "minimal_kan.kan2", "minimal_kan.bench")
REMOVED_PATH = re.compile(r"experiments/paper-ml|experiments/kan2(?![\w-])|(?<![\w-])archive/")


def _files():
    for name in ROOT_FILES:
        yield name, ROOT / name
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
    for ln, path in _joined_paths(tree):
        if REMOVED_PATH.search(path):
            yield ln, f"path {path[:80]}"
    for ln, mod in _import_calls(tree):
        if any(mod == m or mod.startswith(m + ".") for m in REMOVED_MODS):
            yield ln, f"import_module {mod}"


def _joined_paths(tree):
    """``(lineno, path)`` for paths assembled from string constants: ``os.path.join("experiments", "paper-ml")``,
    ``Path(".") / "archive"``, ``Path("experiments", "kan2")`` (non-constant parts become ``*``); a trailing
    ``/`` is added so that a final component is matched as a directory."""
    def parts(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            return [n.value]
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
            return parts(n.left) + parts(n.right)
        if isinstance(n, ast.Call):
            f = n.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            if name in ("join", "Path", "PurePath", "PosixPath", "joinpath"):
                base = parts(f.value) if name == "joinpath" and isinstance(f, ast.Attribute) else []
                return base + [x for a in n.args for x in parts(a)]
        return ["*"]
    for n in ast.walk(tree):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div) or isinstance(n, ast.Call):
            p = parts(n)
            if len(p) > 1 and any(x != "*" for x in p):
                yield n.lineno, "/".join(p) + "/"


def _import_calls(tree):
    """``(lineno, module)`` of ``importlib.import_module("m")`` / ``__import__("m")`` with a constant name."""
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and n.args and isinstance(n.args[0], ast.Constant) \
                and isinstance(n.args[0].value, str):
            f = n.func
            if (f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)) in ("import_module", "__import__"):
                yield n.lineno, n.args[0].value


def test_no_imports_or_paths_into_removed_code():
    bad = [f"{rel}:{ln} {what}" for rel, p in _files() for ln, what in _hits(p.read_text(encoding="utf-8"))]
    assert not bad, "\n".join(bad)


def test_guard_detects():
    src = '"""archive/ ok in a docstring"""\nimport minimal_kan.core\nfrom minimal_kan import kan2\nP = "experiments/paper-ml/x"\n'
    assert len(list(_hits(src))) == 3
    assert not list(_hits('P = "experiments/kan2-step-time/results/raw/x"\n'))


def test_guard_detects_assembled_paths_and_dynamic_imports():
    for src in ("import os\nP = os.path.join('experiments', 'paper-ml', 'x')\n",
                "from pathlib import Path\nP = Path('.') / 'archive'\n",
                "from pathlib import Path\nP = ROOT / 'experiments' / 'kan2' / name\n",
                "import importlib\nm = importlib.import_module('minimal_kan.core')\n",
                "m = __import__('minimal_kan.kan2.x')\n"):
        assert list(_hits(src)), src
    for src in ("import os\nP = os.path.join('experiments', 'kan2-step-time', 'results')\n",
                "from pathlib import Path\nP = Path('.') / 'archive.zip'\n",
                "import importlib\nm = importlib.import_module('minimal_kan.nn')\n"):
        assert not list(_hits(src)), src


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
