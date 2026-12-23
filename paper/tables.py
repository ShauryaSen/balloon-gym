"""Print the numbers in the paper's Tables 3-8 and the results quoted in its text, computed from the data in this folder.

    python paper/tables.py

Uncertainties are sample standard deviations (n - 1) across independent training runs.
"""
import csv
import functools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HOURS = 48
MONTHS, LAUNCHES, SEEDS = 12, 32, 5  # the 2022 test: 32 launches in each month; five training runs
MISSIONS = ("station_keeping", "area_coverage", "targeted_observation")
CONTROLLERS = ("drift", "fompc", "greedy_steering", "qrdqn", "ppo")
FORECAST_ERRORS = ("1.0", "3.2", "5.0", "5.7")
DAYS = (30, 240, 720, 1440, 3120)  # days of ERA5 winds used for training
SOURCES = {"era5": "ERA5", "ble": "BLE", "random_field": "Random field", "cbottle_adapted": "cBottle (adapted)",
           "cbottle_original": "cBottle (original)"}
YEARS = (2020, 2022, 2023, 2024)  # evaluation years of the training-winds study


@functools.lru_cache(maxsize=None)
def rows(name):
    with (HERE / "scores" / f"{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def read_json(name):
    return json.loads((HERE / name).read_text())


def scores(name, **match):
    """Scores as an array (training run, launch) of the rows whose columns equal `match`; one row without training"""
    runs = {}
    for r in rows(name):
        if all(r[k] == str(v) for k, v in match.items()):
            runs.setdefault(r["seed"], {})[int(r["launch"])] = float(r["score"])
    launches = sorted(next(iter(runs.values()), {}))
    assert all(sorted(run) == launches for run in runs.values()), "runs flew different launches"
    return np.array([[run[i] for i in launches] for _, run in sorted(runs.items())])


def mean_sd(x):
    """Mean over runs of each run's mean score, and its standard deviation over runs (None for a single run)"""
    runs = x.reshape(len(x), -1).mean(axis=1)
    return runs.mean(), runs.std(ddof=1) if len(runs) > 1 else None


def text(x, scale, digits):
    mean, sd = mean_sd(x)
    return f"{scale * mean:.{digits}f}" + ("" if sd is None else f" +/- {scale * sd:.{digits}f}")


def show(title, header, body):
    table = [header, *body]
    widths = [max(len(str(row[i])) for row in table) for i in range(len(header))]
    print(f"\n{title}")
    for row in table:
        print("  " + "  ".join(str(cell).ljust(w) for cell, w in zip(row, widths, strict=True)).rstrip())


def reference_missions():
    """Table 3, read from the package's reference configurations"""
    import balloongym as bg

    configs = [bg.config(m).settings for m in MISSIONS]
    station, fleets = configs[0], configs[1:]

    def row(name, station_value, group, key):
        return [name, station_value, *(c[group][key] for c in fleets)]

    show("Table 3. Reference missions", ["Parameter", *MISSIONS], [
        row("Flight duration (h)", station["mission"]["episode_hours"], "mission", "episode_hours"),
        row("Balloon model", station["balloon"]["physics"], "balloon", "physics"),
        row("Fleet size", station["balloon"]["n_balloons"], "balloon", "n_balloons"),
        row("Launch ring radius (km)", "-", "balloon", "spread_km"),
        row("Decision interval (min)", station["controller"]["step_minutes"], "controller", "decide_minutes"),
        row("Region radius (km)", "-", "mission", "region_radius_km"),
        ["Scoring radius (km)", station["mission"]["arrival_km"], fleets[0]["mission"]["area_footprint_km"],
         fleets[1]["mission"]["target_footprint_km"]],
        ["Observation sites", "-", "-", fleets[1]["mission"]["n_sites"]],
        ["Window (h), repeating every (h)", "-", "-",
         f"{fleets[1]['mission']['open_hours']}, {fleets[1]['mission']['period_hours']}"]])


def throughput():
    """Table 4 as {(environment, balloon, hardware): steps per second}, and {parallel balloons: steps per second} on one GPU"""
    speed, powered = read_json("benchmark/speed.json"), read_json("benchmark/physics.json")["speed"]

    def rate(part, model, balloons):
        return next(r["steps_per_s_median"] for r in powered[part]["rows"]
                    if (r["model"], r["balloons"]) == (model, balloons))

    batches = {r["balloons"]: r["steps_per_s_median"] for r in speed["bg_batched"]["rows"]}
    return {("BLE", "powered", "CPU"): speed["ble_speed"]["agents"]["random"]["env_steps_per_s_median"],
            ("BalloonGym (Gymnasium)", "kinematic", "CPU"): speed["bg_single"]["gym_steps_per_s_median"],
            ("BalloonGym (JAX)", "powered", "CPU"): rate("cpu_one_core", "ble", 1),
            ("BalloonGym (JAX)", "kinematic", "CPU"): speed["bg_single"]["scan_steps_per_s_median"],
            ("BalloonGym (JAX)", "powered", "GPU"): rate("gpu", "ble", 16384),
            ("BalloonGym (JAX)", "kinematic", "GPU"): batches[16384],
            ("BalloonGym (JAX), powered-balloon timing run", "kinematic", "CPU"): rate("cpu_one_core", "kinematic", 1),
            ("BalloonGym (JAX), powered-balloon timing run", "kinematic", "GPU"): rate("gpu", "kinematic", 16384),
            }, batches


def speed():
    steps, _ = throughput()
    show("Table 4. Steps per second", ["Environment", "Balloon", "Hardware", "Steps per second"],
         [[*key, f"{v:,.0f}"] for key, v in steps.items()])
    ratio = steps["BalloonGym (JAX)", "powered", "CPU"] / steps["BLE", "powered", "CPU"]
    profile = read_json("benchmark/speed.json")["ble_profile"]
    hours = [r["gpu_hours"] for r in read_json("benchmark/powered_training.json")["runs"]]
    print(f"  Powered balloon against BLE, one core: {ratio:.0f}x")
    print(f"  Observation share of a BLE step: {profile['get_features_s'] / profile['env_step_s']:.0%}")
    print(f"  QR-DQN training, kinematic: median {read_json('benchmark/speed.json')['bg_train'][0]['wall']}, 15 runs")
    print(f"  QR-DQN training, powered: median {np.median(hours):.1f} h ({min(hours):.1f}-{max(hours):.1f}), {len(hours)} runs")


def baselines():
    def cell(mission, controller):
        x = scores(mission, controller=controller)
        return text(x, 100, 1) if x.size else "-"

    show("Table 5. Mean mission score (%), 384 test launches from 2022", ["Controller", *MISSIONS],
         [[c, *(cell(m, c) for m in MISSIONS)] for c in CONTROLLERS])
    station = {c: HOURS * scores("station_keeping", controller=c).mean()
               for c in ("fompc", "fompc_true_wind", "qrdqn", "ppo")}
    print("  Station keeping, hours of 48: " + ", ".join(f"{c} {h:.1f}" for c, h in station.items()))
    visits = {c: 32 * scores("targeted_observation", controller=c).mean() for c in ("greedy_steering", "ppo", "drift")}
    print("  Targeted observation, visits of 32: " + ", ".join(f"{c} {v:.1f}" for c, v in visits.items()))
    for mission in MISSIONS[1:]:
        lead = scores(mission, controller="greedy_steering").mean() - scores(mission, controller="ppo").mean(axis=1)
        print(f"  {mission}: greedy steering leads PPO in {(lead > 0).sum()} of {len(lead)} training runs")


def level_gain(paired_seeds, draws=20_000):
    """95% bootstrap interval of the gain from 6 to 18 training levels, in hours per flight.

    Resamples months, launches within months and training runs. `paired_seeds` draws the same run numbers for both
    levels; otherwise each level draws its own."""
    rng = np.random.default_rng(2022)
    months = rng.multinomial(MONTHS, [1 / MONTHS] * MONTHS, size=draws)
    launches = np.concatenate([rng.multinomial(LAUNCHES * months[:, m], [1 / LAUNCHES] * LAUNCHES)
                               for m in range(MONTHS)], axis=1)
    runs6 = rng.multinomial(SEEDS, [1 / SEEDS] * SEEDS, size=draws)
    runs18 = runs6 if paired_seeds else rng.multinomial(SEEDS, [1 / SEEDS] * SEEDS, size=draws)
    mean6, mean18 = ((launches @ scores("training_levels", levels=n).T * runs).sum(axis=1) / launches.sum(axis=1) / SEEDS
                     for n, runs in ((6, runs6), (18, runs18)))
    return np.percentile(HOURS * (mean18 - mean6), [2.5, 97.5])


def july_fidelity():
    """The July 2021 results quoted in the text, 32 launches"""
    def twr50(controller, varied, setting=""):
        return f"{100 * scores('july_fidelity', controller=controller, varied=varied, setting=setting).mean():.1f}"

    print("\nJuly 2021 fidelity study, time within 50 km (%)")
    print(f"  QR-DQN trained in the original winds {twr50('qrdqn', 'none')}, six-hourly {twr50('qrdqn', 'hours', 6)}, "
          f"8-degree grid {twr50('qrdqn', 'degrees', 8)}, two levels {twr50('qrdqn', 'levels', 2)}")
    print(f"  MPC with two levels: {twr50('mpc', 'levels', 2)} without measurements, "
          f"{twr50('mpc_measurements', 'levels', 2)} with them")


def training_levels():
    body, hours = [], {}
    for n in (2, 6, 18):
        runs = 100 * scores("training_levels", levels=n).mean(axis=1)
        hours[n] = HOURS * runs.mean() / 100
        body.append([n, f"{runs.mean():.2f}", f"{runs.min():.2f}-{runs.max():.2f}", f"{hours[n]:.2f}"])
    show("Table 6. Training resolution, 384 test launches from 2022", ["Levels", "TWR50 (%)", "Range (%)", "Hours"], body)
    print(f"  Six levels capture {(hours[6] - hours[2]) / (hours[18] - hours[2]):.0%} of the gain from 2 to 18")
    for label, paired in (("paired", True), ("drawn independently", False)):
        low, high = level_gain(paired)
        print(f"  18 minus 6 levels: {hours[18] - hours[6]:.2f} h, 95% interval {low:.2f} to {high:.2f} (runs {label})")


def four_years(name, **match):
    """Hours within 50 km as an array (training run, weather record, launch): twelve records in each of four years"""
    years = [scores(name, year=y, **match) for y in YEARS]
    return HOURS * np.stack(years, axis=1).reshape(SEEDS, len(YEARS) * MONTHS, LAUNCHES)


def training_gaps(draws=10_000):
    """Four-year differences in hours per flight, as {comparison: (mean, low, high)} with 95% bootstrap intervals.

    Resamples weather records, launches within records and the training runs of each side."""
    era5 = four_years("training_sources", source="era5")
    pairs = {"3120 days": (four_years("training_days", days=3120), four_years("training_days", days=30))}
    pairs |= {s: (four_years("training_sources", source=s), era5) for s in SOURCES if s != "era5"}
    rng, gaps, records = np.random.default_rng(0), {}, era5.shape[1]
    for name, (a, b) in pairs.items():
        sample = []
        for _ in range(draws):
            record = rng.integers(records, size=records)[:, None]
            launch = rng.integers(LAUNCHES, size=(records, LAUNCHES))
            run_a, run_b = rng.integers(SEEDS, size=SEEDS), rng.integers(SEEDS, size=SEEDS)
            sample.append(a[run_a][:, record, launch].mean() - b[run_b][:, record, launch].mean())
        gaps[name] = (a.mean() - b.mean(), *np.percentile(sample, [2.5, 97.5]))
    return gaps


def exit_share(source):
    """Fraction of a source's training episodes that ended at the region boundary"""
    runs = [r for r in rows("training_exits") if r["source"] == source]
    return sum(int(r["exits"]) for r in runs) / sum(int(r["episodes"]) for r in runs)


def training_winds():
    gaps = training_gaps()

    def gap(name):
        mean, low, high = gaps[name]
        return f"{mean:.2f} [{low:.2f}, {high:.2f}]"

    show("Table 7. Hours within 50 km by training winds, five training runs",
         ["Training winds", "2022", "Four years", "Difference from ERA5", "Exits"],
         [[label, text(scores("training_sources", source=s, year=2022), HOURS, 2),
           text(four_years("training_sources", source=s), 1, 2), gap(s) if s in gaps else "-", f"{exit_share(s):.0%}"]
          for s, label in SOURCES.items()])
    print("  Hours in 2022 by days of ERA5 training winds: "
          + ", ".join(f"{d}: {text(scores('training_days', days=d, year=2022), HOURS, 2)}" for d in DAYS))
    print(f"  3,120 minus 30 days, four years: {gap('3120 days')} h")


def forecast_error():
    fompc = {e: scores("forecast_error", controller="fompc", error_ms=e) for e in FORECAST_ERRORS}
    qrdqn = {e: scores("forecast_error", controller="qrdqn", training_forecast="day_old", error_ms=e)
             for e in FORECAST_ERRORS}
    show("Table 8. Hours within 50 km, 128 validation launches from 2021", ["Error (m/s)", "FOMPC", "QR-DQN"],
         [[e, text(fompc[e], HOURS, 2), text(qrdqn[e], HOURS, 2)] for e in FORECAST_ERRORS])
    low, high = (HOURS * (fompc[e].mean() - qrdqn[e].mean()) for e in ("1.0", "5.7"))
    lost = [HOURS * (x["1.0"].mean() - x["5.7"].mean()) for x in (fompc, qrdqn)]
    print(f"  Hours lost from 1.0 to 5.7 m/s: FOMPC {lost[0]:.1f}, QR-DQN {lost[1]:.1f}")
    print(f"  FOMPC minus QR-DQN: {low:+.1f} h at 1.0 m/s, {high:+.1f} h at 5.7 m/s")
    for e in ("1.0", "3.2", "5.0"):
        x = scores("forecast_error", controller="qrdqn", training_forecast="matched", error_ms=e)
        print(f"  QR-DQN trained at {e} m/s and flown there: {text(x, HOURS, 1)} h ({len(x)} runs)")
    along = read_json("forecast_error/error_fields.json")["along_launches"]
    print(f"  RMS error of the day-old forecast along these launches: {along['persistence_rms']:.1f} m/s per component")
    loon = read_json("loon/day_old_era5.json")["C"]["day_old_minus_loon"]["rms_per_component"]["value"]
    print(f"  RMS difference, day-old ERA5 against Loon winds: {loon:.1f} m/s per component")


def powered_balloon():
    check = read_json("benchmark/physics.json")["faithfulness"]
    altitude = check["variables"]["altitude_m"]
    print(f"\nPowered balloon against BLE, {len(check['cases'])} runs in still air")
    print(f"  Altitude RMS difference: median {altitude['rms_median']:.0f} m, largest {altitude['rms_max']:.0f} m")
    print(f"  Same safety action on {check['applied_agree_mean']:.2%} of steps; "
          f"solar elevation within {check['variables']['solar_el']['max_abs']:.1f} degrees")


if __name__ == "__main__":
    reference_missions()
    speed()
    baselines()
    july_fidelity()
    training_levels()
    training_winds()
    forecast_error()
    powered_balloon()
