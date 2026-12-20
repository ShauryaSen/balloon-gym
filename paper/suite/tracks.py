"""Fly the flights drawn in Figure 1 (missions figure) and save their tracks to tracks.npz.

Historical ERA5 winds (July 2021, tropics, 18 levels), simulated flights, not real flight.
Station keeping: the reference MPC and drift. Fleet missions: the greedy steering rule and drift.
Run from the repo root: PYTHONPATH=v2 .venv/bin/python paper/suite/tracks.py [seed ...]
"""
import sys, time
from pathlib import Path
import numpy as np
import balloongym as bg
from balloongym import benchmark, missions
from balloongym.env import draw_mission_for
from balloongym.sim import fleet
from balloongym.sim.cells import keys

HERE = Path(__file__).parent
RECORD = "records/era5_tropics_jul2021_l18_1h.npz"


def station(wind, seed, controller):
    task = bg.task("station_keeping")
    _, k_noise, k_fly = keys(seed)
    m = draw_mission_for(task, wind.truth, seed)
    c = benchmark._controller(task, wind, controller, m, k_noise) if controller != "drift" else fleet.coast(m)
    f = fleet.fly(task.balloon, c, wind.truth, m, task.objective, task.n_moves, k_fly, task.radius_km)
    v = f.visited
    return dict(lat=np.asarray(v.lat)[0], lon=np.asarray(v.lon)[0], alt=np.asarray(v.altitude_km)[0],
                station=(float(m.targets_lat[0]), float(m.targets_lon[0])), score=float(f.covered_fraction))


def fleet_mission(wind, seed, task, controller):
    m = bg.task(task)
    drawn, flown = missions.flights(m, wind, controller, [seed])
    d, f = drawn[0], flown[0]
    s = missions.score(m.task, m.cfg, d, f)
    return dict(lat=np.asarray(f["lat"]), lon=np.asarray(f["lon"]), hours=np.asarray(f["hours"]), center=(d.lat0, d.lon0),
                start_lat=np.asarray(d.start.lat), start_lon=np.asarray(d.start.lon), site_lat=np.asarray(d.site_lat),
                site_lon=np.asarray(d.site_lon), windows=np.asarray(d.windows), score=float(s[missions.HEADLINE[m.task]]))


if __name__ == "__main__":
    wind = bg.load(RECORD)
    seeds = [int(a) for a in sys.argv[1:]] or [0]
    out = {}
    for seed in seeds:
        for name, fn in [("station_mpc", lambda: station(wind, seed, "mpc")), ("station_drift", lambda: station(wind, seed, "drift")),
                         ("area_steer", lambda: fleet_mission(wind, seed, "area_coverage", "steer")),
                         ("targets_steer", lambda: fleet_mission(wind, seed, "targeted_observation", "steer"))]:
            t = time.time()
            r = fn()
            print(f"seed {seed} {name}: score {r['score']:.3f} ({time.time() - t:.0f}s)", flush=True)
            for k, v in r.items():
                out[f"{seed}/{name}/{k}"] = np.asarray(v)
    np.savez(HERE / "tracks.npz", **out)
