"""A successful pytest exit alone cannot certify regression execution."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("ci_test_audit", Path(__file__).resolve().parents[1] / "tools/ci_test_audit.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize("cases,ok", [
    ('<testcase file="a.py" name="a"/><testcase file="a.py" name="b"/>', True),
    ('<testcase file="a.py" name="a"/>', False),
    ('<testcase file="a.py" name="a"/><testcase file="a.py" name="b"><skipped/></testcase>', False),
    ('<testcase file="a.py" name="a"/><testcase file="a.py" name="a"/>', False),
    ('<testcase name="a"/><testcase name="b"/>', False),
    ('<testcase file="a.py" name="a"/><testcase file="a.py" name="b"><failure/></testcase>', False),
])
def test_regression_report_checks_execution(tmp_path, cases, ok):
    report = tmp_path / "report.xml"
    report.write_text(f"<testsuite>{cases}</testsuite>")
    if ok:
        module.audit(report, {"a.py": 2})
    else:
        with pytest.raises(ValueError):
            module.audit(report, {"a.py": 2})
