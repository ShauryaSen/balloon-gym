"""build.py on FAKE rows from fake_rows.py. Every output goes to pytest's tmp_path, never into paper/.

    .venv/bin/python -m pytest paper/sources/test_build.py
"""

import csv
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build  # noqa: E402
import fake_rows as fake  # noqa: E402

LEVELS = {"limited": 300, "gp": 200, "original": 260, "tuned": 330, "archive": 380}
DRAWS = 400


def inputs(tmp: Path, sources=tuple(LEVELS), matched=True, trained=True, coast_seed=0):
    rows = tmp / "rows"
    rows.mkdir()
    for s in sources:
        fake.write(rows / f"{s}.jsonl", fake.source_rows(s, LEVELS[s], seed=0))
    m = fake.write(tmp / "m" / "matched.jsonl", fake.matched_rows(320, 290, seed=coast_seed)) if matched else None
    t = None
    if trained:
        t = fake.write(tmp / "t" / "trained.jsonl", [x for s in sources for x in fake.trained(s)])
    mt = fake.write(tmp / "m" / "truncations.jsonl", fake.trained("ble_matched", True) + fake.trained("era5_matched", True)) \
        if matched and trained else None
    return {"rows": rows, "matched": m, "trained": t, "matched_trained": mt}


def run(tmp, reference="limited", **kw):
    return build.build(**inputs(tmp, **kw), out=tmp / "out", reference=reference, draws=DRAWS, log=lambda m: None)


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def test_complete(tmp_path):
    result = run(tmp_path)
    out = tmp_path / "out"
    assert result["status"]["pending"] == [] and result["status"]["matched"] and result["status"]["fake"]
    for name in build.OUTPUTS:
        assert (out / name).stat().st_size > 0, name
    table = (out / "table.tex").read_text()
    assert r"\label{tab:transfer}" in table and "pending" not in table and "FAKE DATA" in table
    assert r"Difference vs.\ limited ERA5" in table and table.count("Reference") == 1

    stats = result["stats"]
    tuned, limited = stats["tuned"], stats["limited"]
    assert tuned["diff"]["limited"]["value"] == pytest.approx(tuned["twr50"] - limited["twr50"])
    lo, hi = tuned["diff"]["limited"]["ci"]
    assert lo < tuned["diff"]["limited"]["value"] < hi  # fake runs differ, so the paired interval has width
    assert tuned["twr50"] == pytest.approx(np.mean(tuned["seeds"]))
    assert np.mean(tuned["month"]) == pytest.approx(tuned["twr50"])  # equal windows, equal launches
    assert set(tuned["diff"]) == {"limited"} and set(limited["diff"]) == {"tuned"}

    metrics = {(r["experiment"], r["policy"]): r for r in read_csv(out / "metrics.csv")}
    assert float(metrics["global", "gp"]["hours"]) == pytest.approx(48 * stats["gp"]["twr50"])
    assert float(metrics["global", "gp"]["diff_vs_tuned"]) == pytest.approx(stats["gp"]["twr50"] - tuned["twr50"])
    assert float(metrics["global", "tuned"]["valid_twr50"]) == pytest.approx(0.23)
    assert float(metrics["matched", "ble_matched"]["train_box_exits"]) == 5 * 600 + 15
    assert len(read_csv(out / "months.csv")) == 12 * (6 + 3) and len(read_csv(out / "seeds.csv")) == 5 * (5 + 2)

    sup = (out / "supplement.tex").read_text()
    for label in ("tab:transfer-all", "tab:transfer-diff", "tab:transfer-months"):
        assert label in sup
    matched = (out / "matched.tex").read_text()
    assert "BLE minus ERA5" in matched and "pending" not in matched
    text = (out / "README.md").read_text()
    assert "complete" in text and "FAKE DATA" in text and "equal the global" in text


def test_matches_transfer_summary(tmp_path):
    """The table's numbers are transfer_summary.py's for the same draws (its reference is tuned)"""
    paths = inputs(tmp_path, sources=("limited", "tuned"), matched=False, trained=False)
    result = build.build(**paths, out=tmp_path / "out", draws=DRAWS, log=lambda m: None)
    lines = {x["source"]: x for x in build.ts.table(*build.ts.read_rows(paths["rows"]), draws=DRAWS, seed=0)}
    for s in ("limited", "tuned", "coast"):
        assert result["stats"][s]["twr50"] == pytest.approx(lines[s]["twr50"])
        assert result["stats"][s]["ci"] == pytest.approx([lines[s]["ci_low"], lines[s]["ci_high"]])
    assert result["stats"]["limited"]["diff"]["tuned"]["ci"] == pytest.approx(
        [lines["limited"]["diff_low"], lines["limited"]["diff_high"]])


def test_first_two_sources_pending_rest(tmp_path):
    result = run(tmp_path, sources=("limited", "gp"), matched=False)
    out = tmp_path / "out"
    assert result["status"]["pending"] == ["original", "tuned", "archive"]
    table = (out / "table.tex").read_text()
    assert table.count("pending & pending") == 3 and "Pending: cBottle, original; cBottle, tuned; ERA5, archive." in table
    gp_line = next(x for x in table.splitlines() if x.startswith("Random field"))
    assert "pending" not in gp_line and "[" in gp_line  # a real difference against limited
    for name in ("twr50.png", "twr50.pdf", "months.png", "months.pdf"):
        assert (out / name).exists()
    assert not (out / "matched.png").exists()
    assert r"\multicolumn{5}{c}{pending}" in (out / "matched.tex").read_text()
    text = (out / "README.md").read_text()
    assert "2 of 5 scored" in text and "pending: cBottle, original" in text and "Matched BLE vs ERA5: **pending**" in text
    metrics = {r["policy"]: r for r in read_csv(out / "metrics.csv") if r["experiment"] == "global"}
    assert metrics["tuned"]["status"] == "pending" and metrics["tuned"]["twr50"] == ""


def test_reference_pending(tmp_path):
    run(tmp_path, reference="tuned", sources=("limited", "gp"), matched=False, trained=False)
    table = (tmp_path / "out" / "table.tex").read_text()
    assert r"Difference vs.\ tuned cBottle" in table
    assert "& ---" in next(x for x in table.splitlines() if x.startswith("ERA5, limited"))


def test_nothing_yet(tmp_path):
    result = build.build(rows=tmp_path / "none", out=tmp_path / "out", log=lambda m: None)
    out = tmp_path / "out"
    assert result["status"]["pending"] == list(build.SOURCES) and not result["status"]["fake"]
    assert (out / "table.tex").read_text().count("pending & pending") == 5
    assert not any((out / f"{n}.png").exists() for n in ("twr50", "months", "matched"))
    assert "0 of 5 scored" in (out / "README.md").read_text()


def test_rebuild_drops_stale_figures(tmp_path):
    run(tmp_path, sources=("limited",), matched=True, trained=False)
    assert (tmp_path / "out" / "matched.png").exists()
    build.build(rows=tmp_path / "rows", out=tmp_path / "out", draws=DRAWS, log=lambda m: None)
    assert not (tmp_path / "out" / "matched.png").exists()


def test_matched_coast_mismatch_is_reported(tmp_path):
    result = run(tmp_path, sources=("limited",), coast_seed=1, trained=False)
    assert result["status"]["coast_same"] is False
    assert "differ from" in (tmp_path / "out" / "README.md").read_text()


def test_refuses_fake_rows_in_paper(tmp_path):
    paths = inputs(tmp_path, sources=("limited",), matched=False, trained=False)
    with pytest.raises(ValueError, match="fake"):
        build.build(**paths, out=build.HERE, draws=DRAWS, log=lambda m: None)
    with pytest.raises(ValueError, match="fake"):
        build.build(**paths, out=build.PAPER / "transfer", draws=DRAWS, log=lambda m: None)


def test_rejects_broken_matched_rows(tmp_path):
    rows = fake.matched_rows(320, 290)
    rows.pop()
    path = fake.write(tmp_path / "matched.jsonl", rows)
    with pytest.raises(ValueError, match="missing"):
        build.load_matched(path)


@pytest.mark.skipif(not shutil.which("pdflatex"), reason="no pdflatex")
def test_latex_compiles(tmp_path):
    for sources in (tuple(LEVELS), ("limited", "gp")):
        sub = tmp_path / "-".join(sources)
        sub.mkdir()
        run(sub, sources=sources, matched=len(sources) == 5)
        doc = sub / "doc.tex"
        doc.write_text("\\documentclass{article}\\usepackage{booktabs}\\usepackage{graphicx}\\begin{document}\n"
                       + "".join(f"\\input{{out/{n}.tex}}\n" for n in ("table", "supplement", "matched"))
                       + "\\end{document}\n")
        done = subprocess.run(["pdflatex", "-halt-on-error", "-interaction=nonstopmode", "doc.tex"], cwd=sub,
                              capture_output=True, text=True)
        assert done.returncode == 0, done.stdout[-2000:]
