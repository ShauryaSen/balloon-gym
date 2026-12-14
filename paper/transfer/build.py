"""Verify the 18-level rerun and compare matched training conditions on later dates."""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATES = ["2021-08-16", "2021-09-16", "2021-10-16"]
LEVELS = [2, 6, 18]
RUNS = range(1, 6)


def read(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    keyed = {(r["record"], int(r["launch_seed"])): r for r in rows}
    assert len(keyed) == len(rows)
    return keyed


def scores():
    pilot = read(HERE.parent / "pilot/flights.csv")
    panel = read(HERE / "steps.csv")
    assert set(panel) == {(d, i) for d in DATES for i in range(32)}
    data = np.empty((3, 32, 5, 3))
    differences = []
    for (d, i), row in panel.items():
        ref = pilot[d, i]
        assert row["start_hour"] == ref["start_hour"]
        for j, seed in enumerate(RUNS):
            observed = int(row[f"L18_s{seed}"])
            previous = int(ref[f"C{seed}"])
            if observed != previous:
                differences.append((d, i, seed, previous, observed))
            data[DATES.index(d), i, j] = [int(row[f"L{n}_s{seed}"]) for n in LEVELS]
    # Fail on any new divergence. The original pilot had 562 hits on this one flight.
    assert differences in ([], [("2021-10-16", 15, 4, 562, 573)]), differences
    print(f"{480 - len(differences)}/480 reference flights match exactly. Differences {differences}")
    assert np.all((data >= 0) & (data <= 960))
    return data * (100 / 960)


def build():
    data = scores()
    means = data.mean(axis=(1, 2))
    # Reuse each selected launch seed and training seed across all three dates
    # and all conditions. Each replicate contains 32 x 5 pairs per date.
    rng = np.random.default_rng(924065)
    sites = rng.integers(32, size=(10000, 32, 1))
    runs = rng.integers(5, size=(10000, 1, 5))
    boot = data.mean(axis=0)[sites, runs].mean(axis=(1, 2))
    totals = means.mean(axis=0)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering\small",
        r"\caption{Station keeping on later weather. "
        r"QR-DQN trained on July 2021 winds with two, six or 18 layers. Every policy flew with 18 layers on the same later launches. "
        r"Entries show time within 50 km (\%) over 32 launches per record and five training runs. "
        r"The final column gives the difference from training on 18 layers in percentage points "
        r"with a paired 95\% bootstrap interval over launch and training seeds. The rerun matched 479 of 480 reference flights exactly.}",
        r"\label{tab:training-layers}",
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"Training layers & Aug & Sep & Oct & Mean & Difference vs.\ 18 \\",
        r"\midrule",
    ]
    for k, n in enumerate(LEVELS):
        delta = totals[k] - totals[-1]
        low, high = np.quantile(boot[:, k] - boot[:, -1], [0.025, 0.975])
        print(f"{n} levels, mean {totals[k]:.3f}%, difference {delta:+.3f} pp "
              f"[{low:+.3f}, {high:+.3f}], {delta * 0.48:+.3f} hours")
        cells = [str(n), *(f"{x:.1f}" for x in means[:, k]), f"{totals[k]:.1f}"]
        cells.append(rf"${delta:+.1f}\;[{low:+.1f}, {high:+.1f}]$" if n != 18 else "Reference")
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (HERE / "transfer.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    build()
