"""Review v2 fix of tools/data_manifest.py --check (BG-11): missing tracked files, unlisted raw files and an
--only that matches nothing are reported with a non-zero exit code."""
import hashlib
import importlib.util
import os

import pytest

TOOL = os.path.join(os.path.dirname(__file__), "..", "..", "tools", "data_manifest.py")


@pytest.fixture
def dm(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("_data_manifest", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    raw = tmp_path / "experiments" / "e" / "results" / "raw"
    raw.mkdir(parents=True)
    lines = []
    for n in ("a.json", "b.jsonl"):
        (raw / n).write_text(n)
        lines.append(f"{hashlib.sha256(n.encode()).hexdigest()}  experiments/e/results/raw/{n}\n")
    ett = mod.ETT[0]
    lines.append(f"{'0' * 64}  {ett}\n")                    # third_party file, absent: allowed
    man = tmp_path / "experiments" / "DATA-MANIFEST.sha256"
    man.write_text("".join(sorted(lines)))
    monkeypatch.setattr(mod, "ROOT", str(tmp_path))
    monkeypatch.setattr(mod, "MANIFEST", str(man))
    mod.raw_dir = raw
    return mod


def test_clean_tree_passes(dm):
    assert dm.main(["--check"]) == 0
    assert dm.main(["--check", "--strict"]) == 0


def test_missing_tracked_file_fails(dm, capsys):
    (dm.raw_dir / "a.json").unlink()
    assert dm.main(["--check"]) == 1
    assert "MISSING: experiments/e/results/raw/a.json" in capsys.readouterr().out


def test_unlisted_raw_file_warns_or_fails_with_strict(dm, capsys):
    (dm.raw_dir / "NEW.json").write_text("{}")
    assert dm.main(["--check"]) == 0
    assert "warning: unlisted: experiments/e/results/raw/NEW.json" in capsys.readouterr().out
    assert dm.main(["--check", "--strict"]) == 1


def test_only_without_match_fails(dm, capsys):
    assert dm.main(["--check", "--only", "typo.jsonl"]) == 1
    assert "typo.jsonl" in capsys.readouterr().out
    assert dm.main(["--check", "--only", "a.json"]) == 0


def test_mismatch_fails(dm):
    (dm.raw_dir / "b.jsonl").write_text("changed")
    assert dm.main(["--check"]) == 1
