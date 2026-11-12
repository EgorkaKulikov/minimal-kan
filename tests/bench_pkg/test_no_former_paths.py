"""Guard (phase 5 S2): the bench tests and the experiment configs use only experiments/<name>/results.

* no file of tests/bench_pkg (except this guard) and no experiments/*/config.yaml|analysis.yaml refers to the
  former locations ``experiments/paper-ml``, ``experiments/kan2`` (``kan2/raw``) or ``archive/``;
* every ``../<owner>/results/...`` path in a config.yaml exists.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FORMER = re.compile(r"paper-ml|kan2/raw|experiments[/\\\", ]+kan2\b|\.\./kan2\b|archive/")


def _code_lines(p: Path):
    for i, ln in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        code = ln.split("#", 1)[0] if p.suffix in (".yaml", ".yml") else ln
        yield i, code


def test_no_former_locations():
    files = [p for p in (ROOT / "tests" / "bench_pkg").glob("*.py") if p.name != Path(__file__).name]
    files += sorted((ROOT / "experiments").glob("*/config.yaml")) + sorted((ROOT / "experiments").glob("*/analysis.yaml"))
    bad = [f"{p.relative_to(ROOT)}:{i}" for p in files for i, c in _code_lines(p)
           if FORMER.search(c) and not c.lstrip().startswith(('"', "*", "#"))]
    assert bad == [], bad


def test_owner_paths_exist():
    bad = []
    for cfg in sorted((ROOT / "experiments").glob("*/config.yaml")):
        for i, c in _code_lines(cfg):
            for m in re.finditer(r"\.\./[A-Za-z0-9_.-]+/results/[^\s\"',\]]+", c):
                hits = list(cfg.parent.glob(m.group(0)))
                if not hits:
                    bad.append(f"{cfg.relative_to(ROOT)}:{i} {m.group(0)}")
    assert bad == [], bad
