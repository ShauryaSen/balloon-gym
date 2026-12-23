"""Summarise the wind-source transfer rows from scripts/transfer_eval.py.

    python scripts/transfer_summary.py --rows rows/ --out summary/

Each *.jsonl in --rows holds one training source (limited, gp, archive, tuned, original): policies <source>-s1 to
<source>-s5 and coast, on all 384 test launches at sigma 3.2 m/s. Sources without a file are marked missing. Every
file must hold the same launches and the same coast scores. --out must not exist; it gets table.csv and summary.md.

TWR50 is raw. The 95% intervals are percentile bootstraps that resample training seeds and, within each month,
launches, using the same draws for every source (seed k with seed k). They are conditional on the twelve dates flown.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

SOURCES = ("limited", "gp", "archive", "tuned", "original")
REFERENCE = "tuned"
SEEDS = range(1, 6)
MONTHS, PER_MONTH = 12, 32
PANEL = MONTHS * PER_MONTH
SIGMA_MS = 3.2
LAUNCH = ("source", "grid_deg", "step_hours", "file", "year", "month", "launch", "start_hours", "start_time",
          "station_lat", "station_lon", "start_lat", "start_lon", "start_altitude_km", "n_moves")


def _need(ok, message: str) -> None:
    if not ok:
        raise ValueError(message)


def read_file(path: Path):
    """(source, TWR50 of shape (seeds, launches), coast's ticks, the launches, the policies' params paths)"""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    names = {r["policy"] for r in rows} - {"coast"}
    found = [s for s in SOURCES if names == {f"{s}-s{k}" for k in SEEDS}]
    _need(found, f"{path.name}: policies must be <source>-s1..s5 of one of {SOURCES} plus coast, got {sorted(names)}")
    source = found[0]
    policies = [f"{source}-s{k}" for k in SEEDS] + ["coast"]
    by = {}
    for r in rows:
        key = r["policy"], r["launch_seed"]
        _need(key not in by, f"{path.name}: duplicate row {key}")
        _need(abs(r["sigma_ms"] - SIGMA_MS) < 1e-9, f"{path.name}: sigma_ms is {r['sigma_ms']}, want {SIGMA_MS}")
        _need(0 <= r["ticks"] <= r["n_moves"] and abs(r["twr50"] - r["ticks"] / r["n_moves"]) < 1e-9,
              f"{path.name}: twr50 does not match ticks at {key}")
        by[key] = r
    wanted = {(p, s) for p in policies for s in range(PANEL)}
    _need(set(by) == wanted, f"{path.name}: {len(wanted - set(by))} rows missing, {len(set(by) - wanted)} outside the panel")

    launches = []
    for seed in range(PANEL):
        first = {k: by[policies[0], seed][k] for k in LAUNCH}
        _need((first["year"], first["month"], first["launch"]) == (2022, seed // PER_MONTH + 1, seed % PER_MONTH),
              f"{path.name}: launch_seed {seed} is filed under the wrong month or launch")
        _need(all({k: by[p, seed][k] for k in LAUNCH} == first for p in policies),
              f"{path.name}: policies flew different launches at launch_seed {seed}")
        launches.append(first)

    params = []
    for p in policies[:-1]:
        paths = {by[p, s]["params"] for s in range(PANEL)}
        _need(len(paths) == 1, f"{path.name}: {p} has more than one params file")
        params.append(paths.pop())
    twr = np.array([[by[p, s]["twr50"] for s in range(PANEL)] for p in policies[:-1]])
    coast = np.array([by["coast", s]["ticks"] for s in range(PANEL)])
    return source, twr, coast, launches, params


def read_rows(folder: Path):
    """({source: TWR50 (seeds, launches)}, coast TWR50 per launch), checked against each other"""
    files = sorted(Path(folder).glob("*.jsonl"))
    _need(files, f"no *.jsonl in {folder}")
    scores, shared, seen = {}, None, set()
    for path in files:
        source, twr, coast, launches, params = read_file(path)
        _need(source not in scores, f"{path.name}: a second file for {source}")
        _need(len(set(params)) == len(params) and not seen & set(params), f"{path.name}: a params file is used twice")
        seen |= set(params)
        scores[source] = twr
        if shared is None:
            shared = launches, coast
        _need(launches == shared[0], f"{path.name}: launches differ from {files[0].name}'s")
        _need(np.array_equal(coast, shared[1]), f"{path.name}: coast differs from {files[0].name}'s")
    return scores, shared[1] / shared[0][0]["n_moves"]


def bootstrap(scores: dict, coast: np.ndarray, draws: int, seed: int) -> dict:
    """{name: mean TWR50 per replicate}. All names share each replicate's seeds and launches"""
    rng = np.random.default_rng(seed)
    seeds = rng.multinomial(len(SEEDS), np.full(len(SEEDS), 1 / len(SEEDS)), size=draws) / len(SEEDS)
    launches = np.concatenate([rng.multinomial(PER_MONTH, np.full(PER_MONTH, 1 / PER_MONTH), size=draws)
                               for _ in range(MONTHS)], axis=1) / PANEL
    out = {s: ((seeds @ twr) * launches).sum(1) for s, twr in scores.items()}
    out["coast"] = launches @ coast
    return out


def table(scores: dict, coast: np.ndarray, draws: int = 10000, seed: int = 0) -> list[dict]:
    boot = bootstrap(scores, coast, draws, seed)

    def interval(values):
        return [float(x) for x in np.percentile(values, [2.5, 97.5])]

    lines = []
    for name in (*SOURCES, "coast"):
        line = {"source": name, "status": "missing"}
        if name == "coast" or name in scores:
            line["status"] = "present"
            values = coast if name == "coast" else scores[name]
            line["twr50"] = float(values.mean())
            line["ci_low"], line["ci_high"] = interval(boot[name])
            if name != "coast":
                line.update({f"s{k}": float(v) for k, v in zip(SEEDS, values.mean(1))})
            if REFERENCE in scores and name != REFERENCE:
                line["diff_vs_tuned"] = float(values.mean() - scores[REFERENCE].mean())
                line["diff_low"], line["diff_high"] = interval(boot[name] - boot[REFERENCE])
        lines.append(line)
    return lines


def report(lines: list[dict], draws: int) -> str:
    missing = [x["source"] for x in lines if x["status"] == "missing"]
    text = ["# Wind-source transfer: TWR50 on the 2022 test launches", "",
            f"Coverage: {len(SOURCES) - len(missing)} of {len(SOURCES)} sources"
            + (f". **Partial: missing {', '.join(missing)}.**" if missing else ", complete."), "",
            "| source | TWR50 | 95% interval | minus tuned | 95% interval | seeds s1 to s5 |",
            "|---|---|---|---|---|---|"]
    for x in lines:
        if x["status"] == "missing":
            text.append(f"| {x['source']} | missing | | | | |")
            continue
        diff = (f"{x['diff_vs_tuned']:+.3f} | {x['diff_low']:+.3f} to {x['diff_high']:+.3f}"
                if "diff_vs_tuned" in x else " | ")
        seeds = ", ".join(f"{x[f's{k}']:.3f}" for k in SEEDS) if "s1" in x else ""
        text.append(f"| {x['source']} | {x['twr50']:.3f} | {x['ci_low']:.3f} to {x['ci_high']:.3f} | {diff} | {seeds} |")
    if REFERENCE in missing:
        text += ["", "No differences: tuned is missing."]
    text += ["", f"Raw TWR50, {PANEL} launches ({PER_MONTH} a month), sigma {SIGMA_MS} m/s. Percentile bootstrap, {draws} draws: "
             "training seeds and launches within each month are resampled, with the same draws for every source "
             "(seed k paired with seed k). Coast has no training seeds, so its interval covers launches only.", "",
             "The intervals are conditional on the 2022 months and wind records flown: they say nothing about other dates "
             "or years. Launches in a month share one wind record and are treated as independent, and there are only "
             "five training seeds, so the intervals are likely too narrow. They are not corrected for comparing several "
             "sources."]
    return "\n".join(text) + "\n"


def run(rows: str, out: str, draws: int = 10000, seed: int = 0) -> str:
    out = Path(out)
    _need(not out.exists(), f"refusing to overwrite {out}")
    lines = table(*read_rows(Path(rows)), draws=draws, seed=seed)
    text = report(lines, draws)
    out.mkdir(parents=True)
    columns = ["source", "status", "twr50", "ci_low", "ci_high", "diff_vs_tuned", "diff_low", "diff_high",
               *(f"s{k}" for k in SEEDS)]
    with (out / "table.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(lines)
    (out / "summary.md").write_text(text)
    return text


def main(argv: list[str] | None = None) -> None:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--rows", required=True, help="folder of transfer_eval.py's *.jsonl, one file per source")
    ask.add_argument("--out", required=True, help="new folder for table.csv and summary.md")
    a = ask.parse_args(argv)
    try:
        print(run(a.rows, a.out), end="")
    except (ValueError, KeyError) as error:
        ask.error(str(error))


if __name__ == "__main__":
    main()
