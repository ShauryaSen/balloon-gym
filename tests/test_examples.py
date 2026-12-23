"""Every example and every README/docs Python code block runs as a new user would run it, on synthetic wind."""

import re
import runpy
from pathlib import Path

import pytest

pytestmark = pytest.mark.fast  # pytest -m fast: the contributors' subset

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((ROOT / "examples").glob("*.py"))
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]


def _python_blocks(path: Path) -> list[str]:
    return re.findall(r"```python\n(.*?)```", path.read_text(), flags=re.DOTALL)


DOC_CASES = [
    pytest.param(doc, i, code, id=f"{doc.stem}-block{i}")
    for doc in DOCS
    for i, code in enumerate(_python_blocks(doc), start=1)
]


@pytest.mark.parametrize("path", EXAMPLES, ids=[p.stem for p in EXAMPLES])
def test_example_runs(path, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(path), run_name="__main__")
    assert capsys.readouterr().out.strip()


@pytest.mark.parametrize("doc,index,code", DOC_CASES)
def test_doc_python_blocks_run(doc, index, code, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    exec(code, {})
