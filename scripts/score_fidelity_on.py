"""Score the readings-on fidelity sweep: control lost per copy for MPC (readings off and on) and for RL

    uv run scripts/score_fidelity_on.py

Reads the flight rows and the RL test files, writes the two score files the figures are drawn from:

    results/readings-on-scores-2026-11-18.json    MPC per copy, readings off and on   (plot_readings_on.py)
    results/rl-fidelity-scores-2026-11-20.json    RL trained in each copy, by seed    (plot_rl_vs_mpc.py)

Control lost = (reference - copy) / (reference - coast) in time within 50 km (balloon_sim.fidelity.score), a ratio
of means over the 32 test launches with a paired bootstrap interval. MPC's reference is MPC on the true wind;
RL's is RL trained on the true wind (results/qrdqn/r2-C1..5, the go/no-go runs), policies averaged over seeds.
"""

import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from balloon_sim.fidelity import ON_COPIES, score, split_copy

SEEDS = range(32)


def rows(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path)]


def twr(found: list[dict], keep) -> np.ndarray:
    """Time within 50 km per test launch, in seed order, of the rows `keep` picks"""
    by_seed = {r["seed"]: r["covered_fraction"] for r in found if keep(r)}
    return np.array([by_seed[s] for s in SEEDS])


def main() -> None:
    sweep, errors = rows("results/rows-fidelity-2026-11-17.jsonl"), rows("results/rows-errors-2026-11-18.jsonl")
    readings, on = rows("results/rows-readings-2026-11-18.jsonl"), rows("results/rows-readings-on-2026-11-18.jsonl")
    base = lambda r: r["arm"] == "base" and r["climb_scale"] == 1.0 and r["horizon_hours"] == 12.0
    is_truth = lambda r: r["controller"] == "mpc" and r["copy"] == "truth"
    is_coast = lambda r: r["controller"] == "coast"

    mpc = []
    for copy in ON_COPIES:
        name, size = split_copy(copy)
        if size:  # an error model: readings off is the errors arm, scored on that arm's own truth and coast
            off_rows, pick = errors, lambda r, name=name, size=size: r["copy"] == name and abs(r["size"] - size) < 1e-9
        else:
            off_rows, pick = [r for r in sweep if base(r)], lambda r, name=name: r["controller"] == "mpc" and r["copy"] == name
        off_twr = twr(off_rows, pick)
        on_twr = twr(on, lambda r, copy=copy: r["copy"] == copy)
        mpc.append({"copy": copy,
                    "off": score(twr(off_rows, is_truth), off_twr, twr(off_rows, is_coast)),
                    "on": score(twr(readings, is_truth), on_twr, twr(readings, is_coast)),
                    "off_twr": float(off_twr.mean()), "on_twr": float(on_twr.mean())})
    Path("results/readings-on-scores-2026-11-18.json").write_text(json.dumps(mpc, indent=1, default=float))

    coast = twr(readings, is_coast)
    reference = np.mean([json.load(open(f"results/qrdqn/r2-C{i}/test.json"))["test_twr50"] for i in range(1, 6)], axis=0)
    runs = defaultdict(list)
    for path in sorted(glob.glob("results/qrdqn/sweep/*/test.json")):
        d = json.load(open(path))
        runs[d["copy"]].append(np.array(d["test_twr50"]))
    rl = {}
    for copy in ON_COPIES:
        flown = runs[copy]
        by_seed = [(reference.mean() - x.mean()) / (reference.mean() - coast.mean()) for x in flown]
        rl[copy] = {"rl": score(reference, np.mean(flown, axis=0), coast), "rl_seeds": by_seed, "n_seeds": len(flown),
                    "mpc_on": next(m["on"] for m in mpc if m["copy"] == copy)}
    Path("results/rl-fidelity-scores-2026-11-20.json").write_text(json.dumps(rl, indent=1, default=float))

    print(f"{'copy':24s} MPC off  MPC on   RL (seeds)")
    for m in mpc:
        r = rl[m["copy"]]
        print(f"{m['copy']:24s} {m['off']['score']:6.2f}  {m['on']['score']:6.2f}  {r['rl']['score']:6.2f} ({r['n_seeds']})")


if __name__ == "__main__":
    main()
