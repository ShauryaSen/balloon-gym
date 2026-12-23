"""Score a controller on every launch of a benchmark split, as the paper's tables do.

    python scripts/evaluate.py area_coverage greedy_steering
    python scripts/evaluate.py station_keeping ppo --out results                  # the five published policies
    python scripts/evaluate.py station_keeping qrdqn --params runs/a/params_best.npz --split valid2021

The split's records are read from --records, else its folder in $BALLOONGYM_RECORDS. qrdqn and ppo fly the five published
policies (balloongym.pretrained) unless --params names others. With --out, each run writes a provenance file there: the
configuration, the records' hashes and every launch's score.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from balloongym import policies, provenance, splits
from balloongym.benchmark import CONTROLLERS, summary
from balloongym.config import BENCHMARK, reference


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mission", choices=BENCHMARK)
    parser.add_argument("controller", help="; ".join(f"{m}: {', '.join(names)}" for m, names in CONTROLLERS.items()))
    parser.add_argument("--split", choices=tuple(splits.SPLITS), default="test2022")
    parser.add_argument("--records", type=Path, help="folder of the split's records")
    parser.add_argument("--params", type=Path, nargs="+", help="trained policies (.npz)")
    parser.add_argument("--out", type=Path, help="folder for one provenance file per run")
    a = parser.parse_args(argv)

    if a.params:
        runs = {f"{path.parent.name}-{path.stem}".lstrip("-"): policies.load_policy(path) for path in a.params}
    elif a.controller in ("qrdqn", "ppo"):
        runs = {f"seed{s}": policies.pretrained(a.mission, a.controller, s) for s in policies.SEEDS}
    else:
        runs = {"": None}
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)

    config, means = reference(a.mission).replace(split=a.split), []
    for run, params in runs.items():
        name = "-".join(x for x in (a.mission, a.controller, run) if x)
        out = a.out / f"{name}-{a.split}.json" if a.out else None
        score = provenance.evaluate_config(config, a.controller, records=a.records, out=out, params=params)["results"]["score"]
        s = summary(score)
        means.append(s["mean"])
        print(f"{name}: {100 * s['mean']:.2f}%, 95% interval {100 * s['low']:.2f} to {100 * s['high']:.2f}, {s['n']} launches", flush=True)
    if len(means) > 1:
        print(f"mean of {len(means)} policies: {100 * np.mean(means):.2f}% (sd {100 * np.std(means, ddof=1):.2f})")


if __name__ == "__main__":
    main()
