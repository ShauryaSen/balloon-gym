"""Every example runs as a new user would run it, on synthetic wind."""

import runpy
from pathlib import Path

import pytest

pytestmark = pytest.mark.fast  # pytest -m fast: the contributors' subset

EXAMPLES = sorted((Path(__file__).resolve().parents[1] / "examples").glob("*.py"))


@pytest.mark.parametrize("path", EXAMPLES, ids=[p.stem for p in EXAMPLES])
def test_example_runs(path, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(path), run_name="__main__")
    assert capsys.readouterr().out.strip()


def test_readme_snippet_runs(capsys):
    """The README's 25 lines, all but the line that needs the 2022 records"""
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    code = readme.split("## In 25 lines", 1)[1].split("```python", 1)[1].split("```", 1)[0]
    assert len(code.strip().splitlines()) <= 25
    exec("\n".join(line for line in code.splitlines() if "evaluate_split" not in line), {})
    assert "mean" in capsys.readouterr().out
