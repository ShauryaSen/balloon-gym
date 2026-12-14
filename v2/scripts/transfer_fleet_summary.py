"""Summarise one fleet task's wind-source transfer rows from scripts/transfer_fleet_eval.py.

    python scripts/transfer_fleet_summary.py --rows scores/v1/fleet-area --out report-v1/fleet-area

--rows holds the files for one task (area or targets). <source>.jsonl holds policies <source>-s1 to <source>-s5 for
one training source (limited, gp, archive, tuned or original). baselines.jsonl holds drift and steer. All files
cover the same 384 test launches at sigma 3.2 m/s. Sources without a file are marked missing, and so is a
missing baselines file. --out must not exist. It gets table.csv and summary.md.

The headline is coverage for area coverage and visit_fraction for targeted observation. Every other metric the
scorer gives is reported as a mean beside it. The 95% intervals are percentile bootstraps that resample training
seeds and, within each month, launches. Every source and baseline uses the same draws, with seed k paired to seed
k. They are conditional on the twelve dates flown.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

SOURCES = ("limited", "gp", "archive", "tuned", "original")
BASELINES = ("drift", "steer")
REFERENCE = "tuned"
SEEDS = range(1, 6)
MONTHS, PER_MONTH = 12, 32
PANEL = MONTHS * PER_MONTH
SIGMA_MS = 3.2
HEADLINE = {"area": "coverage", "targets": "visit_fraction"}
METRICS = {"area": ("coverage", "ever_covered", "overlap"), "targets": ("visit_fraction", "visits", "sites_seen")}
LAUNCH = ("task", "source", "grid_deg", "step_hours", "file", "year", "month", "launch", "start_hours", "start_time",
          "region_lat", "region_lon", "n_balloons", "headline")


def _need(ok, message: str) -> None:
    if not ok:
        raise ValueError(message)


def read_file(path: Path):
    """(name, {metric: (controllers, launches)}, the launches, params paths, task). name is a source or "baselines"."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    _need(rows, f"{path.name}: empty")
    task = rows[0]["task"]
    _need(task in HEADLINE and all(r["task"] == task for r in rows), f"{path.name}: rows must share one task of {tuple(HEADLINE)}")
    names = {r["policy"] for r in rows}
    if path.stem == "baselines":
        name, policies = "baselines", list(BASELINES)
        _need(names == set(BASELINES), f"{path.name}: want exactly {BASELINES}, got {sorted(names)}")
    else:
        found = [s for s in SOURCES if names == {f"{s}-s{k}" for k in SEEDS}]
        _need(found and path.stem == found[0], f"{path.name}: policies must be <stem>-s1..s5 with the stem one of {SOURCES}, got {sorted(names)}")
        name, policies = found[0], [f"{found[0]}-s{k}" for k in SEEDS]
    by = {}
    for r in rows:
        key = r["policy"], r["launch_seed"]
        _need(key not in by, f"{path.name}: duplicate row {key}")
        _need(abs(r["sigma_ms"] - SIGMA_MS) < 1e-9, f"{path.name}: sigma_ms is {r['sigma_ms']}, want {SIGMA_MS}")
        _need(r["headline"] == HEADLINE[task], f"{path.name}: headline {r['headline']} is not {HEADLINE[task]}")
        _need(all(np.isfinite(r[m]) for m in METRICS[task]), f"{path.name}: non-finite metric at {key}")
        by[key] = r
    wanted = {(p, s) for p in policies for s in range(PANEL)}
    _need(set(by) == wanted, f"{path.name}: {len(wanted - set(by))} rows missing, {len(set(by) - wanted)} outside the panel")
    launches = []
    for seed in range(PANEL):
        first = {k: by[policies[0], seed][k] for k in LAUNCH}
        _need((first["year"], first["month"], first["launch"]) == (2022, seed // PER_MONTH + 1, seed % PER_MONTH),
              f"{path.name}: launch_seed {seed} is filed under the wrong month or launch")
        _need(all({k: by[p, seed][k] for k in LAUNCH} == first for p in policies), f"{path.name}: controllers flew different launches at {seed}")
        launches.append(first)
    params = []
    if name != "baselines":
        for p in policies:
            paths = {by[p, s]["params"] for s in range(PANEL)}
            _need(len(paths) == 1, f"{path.name}: {p} has more than one params file")
            params.append(paths.pop())
    values = {m: np.array([[by[p, s][m] for s in range(PANEL)] for p in policies], float) for m in METRICS[task]}
    return name, values, launches, params, task


def read_rows(folder: Path):
    """(task, {source: {metric: (seeds, launches)}}, {baseline: {metric: (launches,)}}), checked against each other"""
    files = sorted(Path(folder).glob("*.jsonl"))
    _need(files, f"no *.jsonl in {folder}")
    sources, baselines, shared, seen, task = {}, {}, None, set(), None
    for path in files:
        name, values, launches, params, kind = read_file(path)
        _need(task in (None, kind), f"{path.name}: task {kind}, the others are {task}")
        task = kind
        _need(name not in sources and not (name == "baselines" and baselines), f"{path.name}: a second file for {name}")
        _need(len(set(params)) == len(params) and not seen & set(params), f"{path.name}: a params file is used twice")
        seen |= set(params)
        if shared is None:
            shared = launches
        _need(launches == shared, f"{path.name}: launches differ from {files[0].name}'s")
        if name == "baselines":
            baselines = {b: {m: v[i] for m, v in values.items()} for i, b in enumerate(BASELINES)}
        else:
            sources[name] = values
    return task, sources, baselines


def bootstrap(sources: dict, baselines: dict, headline: str, draws: int, seed: int) -> dict:
    """{name: headline mean per replicate}. Every name shares each replicate's seeds and launches"""
    rng = np.random.default_rng(seed)
    seeds = rng.multinomial(len(SEEDS), np.full(len(SEEDS), 1 / len(SEEDS)), size=draws) / len(SEEDS)
    launches = np.concatenate([rng.multinomial(PER_MONTH, np.full(PER_MONTH, 1 / PER_MONTH), size=draws)
                               for _ in range(MONTHS)], axis=1) / PANEL
    out = {s: ((seeds @ v[headline]) * launches).sum(1) for s, v in sources.items()}
    out.update({b: launches @ v[headline] for b, v in baselines.items()})
    return out


def table(task: str, sources: dict, baselines: dict, draws: int = 10000, seed: int = 0) -> list[dict]:
    headline = HEADLINE[task]
    boot = bootstrap(sources, baselines, headline, draws, seed)

    def interval(values):
        return [float(x) for x in np.percentile(values, [2.5, 97.5])]

    lines = []
    for name in (*SOURCES, *BASELINES):
        values = sources.get(name, baselines.get(name))
        line = {"name": name, "kind": "source" if name in SOURCES else "baseline", "status": "missing" if values is None else "present"}
        if values is not None:
            line["headline"] = float(values[headline].mean())
            line["ci_low"], line["ci_high"] = interval(boot[name])
            line.update({m: float(v.mean()) for m, v in values.items()})
            if name in sources:
                line.update({f"s{k}": float(v) for k, v in zip(SEEDS, values[headline].mean(1))})
            for ref, label in ((REFERENCE, "tuned"), ("steer", "steer")):
                if ref in boot and name != ref:
                    other = sources.get(ref, baselines.get(ref))
                    line[f"diff_vs_{label}"] = float(values[headline].mean() - other[headline].mean())
                    line[f"diff_vs_{label}_low"], line[f"diff_vs_{label}_high"] = interval(boot[name] - boot[ref])
        lines.append(line)
    return lines


def report(task: str, lines: list[dict], draws: int) -> str:
    headline = HEADLINE[task]
    missing = [x["name"] for x in lines if x["status"] == "missing"]
    title = {"area": "area coverage", "targets": "targeted observation"}[task]
    text = [f"# Wind-source transfer, {title}: {headline} on the 2022 test launches", "",
            f"Coverage: {sum(x['status'] == 'present' for x in lines)} of {len(lines)} rows"
            + (f". **Partial: missing {', '.join(missing)}.**" if missing else ", complete."), "",
            f"| controller | {headline} | 95% interval | minus tuned | 95% interval | minus steer | 95% interval | seeds s1 to s5 |"
            + "".join(f" {m} |" for m in METRICS[task][1:]),
            "|---|---|---|---|---|---|---|---|" + "---|" * (len(METRICS[task]) - 1)]

    def diff(x, label):
        key = f"diff_vs_{label}"
        return f"{x[key]:+.3f} | {x[key + '_low']:+.3f} to {x[key + '_high']:+.3f}" if key in x else " | "

    for x in lines:
        if x["status"] == "missing":
            text.append(f"| {x['name']} | missing |" + " |" * (6 + len(METRICS[task]) - 1))
            continue
        seeds = ", ".join(f"{x[f's{k}']:.3f}" for k in SEEDS) if "s1" in x else ""
        rest = "".join(f" {x[m]:.3f} |" for m in METRICS[task][1:])
        text.append(f"| {x['name']} | {x['headline']:.3f} | {x['ci_low']:.3f} to {x['ci_high']:.3f} | {diff(x, 'tuned')} | "
                    f"{diff(x, 'steer')} | {seeds} |{rest}")
    text += ["", (f"Headline {headline}, {PANEL} launches ({PER_MONTH} a month), learned policies at sigma {SIGMA_MS} m/s. Percentile "
             f"bootstrap, {draws} draws: training seeds and launches within each month are resampled, with the same draws for "
             "every row (seed k paired with seed k). Drift and steer have no training seeds, so their intervals cover launches "
             "only. Steer is mission_pilot's greedy rule on the uncorrected persistence forecast: a reference, not a ceiling."), "",
             ("The intervals are conditional on the 2022 months and wind records flown: they say nothing about other dates "
             "or years. Launches in a month share one wind record and are treated as independent, and there are only "
             "five training seeds, so the intervals are likely too narrow. They are not corrected for comparing several "
             "sources. 2022 is test only: nothing here may be used to choose a training setting.")]
    return "\n".join(text) + "\n"


def run(rows: str, out: str, draws: int = 10000, seed: int = 0) -> str:
    out = Path(out)
    _need(not out.exists(), f"refusing to overwrite {out}")
    task, sources, baselines = read_rows(Path(rows))
    lines = table(task, sources, baselines, draws=draws, seed=seed)
    text = report(task, lines, draws)
    out.mkdir(parents=True)
    columns = ["name", "kind", "status", "headline", "ci_low", "ci_high", *METRICS[task],
               *(f"diff_vs_{r}{e}" for r in ("tuned", "steer") for e in ("", "_low", "_high")), *(f"s{k}" for k in SEEDS)]
    with (out / "table.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(lines)
    (out / "summary.md").write_text(text)
    return text


def main(argv: list[str] | None = None) -> None:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--rows", required=True, help="one task's folder: <source>.jsonl per source and baselines.jsonl")
    ask.add_argument("--out", required=True, help="new folder for table.csv and summary.md")
    a = ask.parse_args(argv)
    try:
        print(run(a.rows, a.out), end="")
    except (ValueError, KeyError) as error:
        ask.error(str(error))


if __name__ == "__main__":
    main()
