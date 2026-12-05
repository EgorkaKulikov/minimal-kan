"""Guard (phase 5 S2): the bench tests and the experiment configs use only experiments/<name>/results.

* no string literal in the code of tests/bench_pkg (docstrings and comments excluded: they may describe the
  history) and no value in experiments/*/config.yaml|analysis.yaml (YAML comments excluded) refers to the former
  locations ``experiments/paper-ml``, ``experiments/kan2`` (``kan2/raw``) or ``archive/``;
* every ``../<owner>/results/...`` path in a config.yaml exists.
"""
import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# ``kan2`` only as a whole path component: experiments/kan2-step-time is a current experiment
FORMER = re.compile(r"paper-ml|kan2/raw|experiments[/\\]kan2(?![\w-])|\.\./kan2(?![\w-])|(?<![\w-])archive/")


def _docstring_nodes(tree):
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) \
                    and isinstance(first.value.value, str):
                out.add(id(first.value))
    return out


def _path_parts(n):
    """String components of a path built by ``os.path.join(...)``, ``Path(...)`` or ``... / "x"``
    (non-constant components become ``*``)."""
    if isinstance(n, ast.Constant) and isinstance(n.value, str):
        return [n.value]
    if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
        return _path_parts(n.left) + _path_parts(n.right)
    if isinstance(n, ast.Call):
        f = n.func
        name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
        if name in ("join", "Path", "PurePath", "PosixPath", "joinpath"):
            base = _path_parts(f.value) if name == "joinpath" and isinstance(f, ast.Attribute) else []
            return base + [x for a in n.args for x in _path_parts(a)]
    return ["*"]


def python_hits(p: Path):
    tree = ast.parse(p.read_text(encoding="utf-8"))
    docs = _docstring_nodes(tree)
    out = [(n.lineno, n.value) for n in ast.walk(tree)
           if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs
           and FORMER.search(n.value)]
    for n in ast.walk(tree):            # assembled paths: os.path.join("..", "paper-ml"), Path(".") / "archive"
        if isinstance(n, ast.Call) or isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
            parts = _path_parts(n)
            joined = "/".join(parts) + "/"
            if len(parts) > 1 and FORMER.search(joined) and (n.lineno, joined) not in out:
                out.append((n.lineno, joined))
    return sorted(set(out))


def yaml_hits(p: Path):
    out = []
    for i, ln in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        code = ln.split("#", 1)[0]
        if FORMER.search(code):
            out.append((i, code))
    return out


def test_no_former_locations():
    bad = [f"{p.relative_to(ROOT)}:{i}" for p in sorted((ROOT / "tests" / "bench_pkg").glob("*.py"))
           if p.name != Path(__file__).name for i, _ in python_hits(p)]
    for pat in ("*/config.yaml", "*/analysis.yaml"):
        bad += [f"{p.relative_to(ROOT)}:{i}" for p in sorted((ROOT / "experiments").glob(pat))
                for i, _ in yaml_hits(p)]
    assert bad == [], bad


def test_guard_detects(tmp_path):
    # self-check of the patterns: former locations are caught, current names are not
    for s in ("historical external manuscript source (not included)/x", "../kan2/raw/EC1-all.json", "experiments/kan2/scripts", "../kan2/x",
              "archive/experiments/raw/x.json", "../../archive/y"):
        assert FORMER.search(s), s
    for s in ("experiments/kan2-step-time/results/raw/EC2t-a.json", "../kan2-step-time/results/raw/x",
              "results/raw/x", "suites/kan2_compare_e"):
        assert not FORMER.search(s), s
    py = tmp_path / "t.py"
    py.write_text('"""Mentions experiments/paper-ml in a docstring."""\n# ../kan2/raw in a comment\n'
                  'P = "historical external manuscript source (not included)/x"\n', encoding="utf-8")
    assert [i for i, _ in python_hits(py)] == [3]
    py.write_text("import os\nfrom pathlib import Path\nA = os.path.join('..', 'paper-ml', 'x')\n"
                  "B = Path('.') / 'archive'\nC = Path('experiments', 'kan2') / f\n"
                  "D = os.path.join('..', 'kan2-step-time', 'results')\nE = Path('.') / 'archive.zip'\n",
                  encoding="utf-8")
    assert sorted({i for i, _ in python_hits(py)}) == [3, 4, 5]
    y = tmp_path / "config.yaml"
    y.write_text("# read from ../kan2/raw formerly\nlegacy_raw: [historical external manuscript source (not included)/x]\n", encoding="utf-8")
    assert [i for i, _ in yaml_hits(y)] == [2]


def test_owner_paths_exist():
    bad = []
    for cfg in sorted((ROOT / "experiments").glob("*/config.yaml")):
        for i, c in yaml_hits_all(cfg):
            for m in re.finditer(r"\.\./[A-Za-z0-9_.-]+/results/[^\s\"',\]]+", c):
                if not list(cfg.parent.glob(m.group(0))):
                    bad.append(f"{cfg.relative_to(ROOT)}:{i} {m.group(0)}")
    assert bad == [], bad


def yaml_hits_all(p: Path):
    for i, ln in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        yield i, ln.split("#", 1)[0]
