"""Launch geometry of the fleet targeted-observation task, and each site's distance band (targetdistance1).

This replays `balloongym.missions.draw` (v2) in plain NumPy, so it runs without JAX or a wind record. A launch depends
on its seed, the pilot config and one fact about the wind record, that its longitude axis goes all the way round
(true for every global test record), so no wind is read and no score is needed.

Distance of a site = shortest great-circle distance from the site's centre to ANY of the four initial balloon
positions, in km. It is fixed by the launch: the same for every controller and every time window.

    band 0  [0, 50)     inside observing range at launch (reported separately)
    band 1  near   [50, 150)
    band 2  middle [150, 250)
    band 3  far    250 and above

Edges are half-open: a site at exactly 50.0 km is near. The balloons' initial positions are float32 in v2; here they
are float64 (differences of order a metre).
"""

from __future__ import annotations

import numpy as np

EARTH_RADIUS_KM = 6_371_000.0 / 1000.0  # balloongym.sim.dynamics.EARTH_RADIUS_M

# balloongym.missions.PilotConfig defaults (fleet3 used them unchanged); `check_against_v2` below compares them
CONFIG = {"episode_hours": 48.0, "n_balloons": 4, "spread_km": 250.0, "lat_min": -10.0, "lat_max": 10.0,
          "region_radius_km": 500.0, "n_sites": 8, "period_hours": 12.0, "open_hours": 6.0, "target_footprint_km": 50.0}

EDGES_KM = (50.0, 150.0, 250.0)
BANDS = ("[0,50)", "near [50,150)", "middle [150,250)", "far 250+")
SHORT = ("inside", "near", "middle", "far")
LAUNCHES_PER_MONTH = 32  # station keeping's test: seeds 32 (m - 1) + i, months 1..12
N_LAUNCHES = 12 * LAUNCHES_PER_MONTH  # 384


def offset(lat0, lon0, east_km, north_km):
    """balloongym.mission_scores.offset"""
    lat = lat0 + np.degrees(np.asarray(north_km, float) / EARTH_RADIUS_KM)
    lon = lon0 + np.degrees(np.asarray(east_km, float) / (EARTH_RADIUS_KM * np.cos(np.radians(lat))))
    return lat, lon % 360.0


def great_circle_km(lat1, lon1, lat2, lon2):
    """Haversine distance, broadcasting"""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def draw(seed: int, cfg: dict | None = None) -> dict:
    """The launch of `seed`: region centre, the balloons' initial positions, the sites, their windows, and each site's
    distance. Same random draws, in the same order, as balloongym.missions.draw for a global record."""
    c = {**CONFIG, **(cfg or {})}
    rng = np.random.default_rng([int(seed), 0x4D15])
    lat0 = float(rng.uniform(c["lat_min"], c["lat_max"]))
    lon0 = float(rng.uniform(0.0, 360.0))  # global record
    n = c["n_balloons"]
    bearing = rng.uniform(0, 2 * np.pi) + 2 * np.pi * np.arange(n) / n
    blat, blon = offset(lat0, lon0, c["spread_km"] * np.sin(bearing), c["spread_km"] * np.cos(bearing))
    rng.uniform(0.0, 1.0, n)  # the balloons' altitudes: drawn, not needed here
    r = c["region_radius_km"] * np.sqrt(rng.uniform(size=c["n_sites"]))
    a = rng.uniform(0, 2 * np.pi, c["n_sites"])
    slat, slon = offset(lat0, lon0, r * np.sin(a), r * np.cos(a))
    n_windows = int(c["episode_hours"] // c["period_hours"])
    opens = rng.uniform(0.0, c["period_hours"] - c["open_hours"], (c["n_sites"], 1)) + c["period_hours"] * np.arange(n_windows)
    windows = np.stack([opens, opens + c["open_hours"]], axis=2)
    dist = great_circle_km(slat[:, None], slon[:, None], blat[None, :], blon[None, :]).min(axis=1)
    return {"seed": int(seed), "lat0": lat0, "lon0": lon0, "balloon_lat": blat, "balloon_lon": blon,
            "site_lat": slat, "site_lon": slon, "windows": windows, "distance_km": dist}


def test_launches(seeds=range(N_LAUNCHES), cfg: dict | None = None) -> dict:
    """Arrays over launches: distance_km (L, sites), windows (L, sites, windows, 2), month (L,), seeds (L,)"""
    seeds = list(seeds)
    d = [draw(s, cfg) for s in seeds]
    return {"seeds": np.array(seeds, int), "month": np.array(seeds, int) // LAUNCHES_PER_MONTH + 1,
            "distance_km": np.stack([x["distance_km"] for x in d]), "windows": np.stack([x["windows"] for x in d]),
            "lat0": np.array([x["lat0"] for x in d]), "lon0": np.array([x["lon0"] for x in d])}


def band_of(distance_km, edges=EDGES_KM) -> np.ndarray:
    """0 = inside, 1 = near, 2 = middle, 3 = far; half-open at the lower edge"""
    return np.digitize(np.asarray(distance_km, float), np.asarray(edges, float))


def slot_band(geo: dict, edges=EDGES_KM) -> np.ndarray:
    """(L, sites, windows) band of every (site, open window) slot"""
    b = band_of(geo["distance_km"], edges)
    return np.broadcast_to(b[:, :, None], geo["windows"].shape[:3]).copy()


def counts(geo: dict, edges=EDGES_KM) -> dict:
    """Sites and slots per band, in all and per month, plus the sites near each edge"""
    b = band_of(geo["distance_km"], edges)
    n_win = geo["windows"].shape[2]
    sites = np.bincount(b.ravel(), minlength=4)
    months = sorted(set(geo["month"].tolist()))
    per_month = {int(m): np.bincount(b[geo["month"] == m].ravel(), minlength=4).tolist() for m in months}
    d = geo["distance_km"].ravel()
    near_edge = {f"{e:g}": {"within_5km": int((np.abs(d - e) < 5).sum()), "within_10km": int((np.abs(d - e) < 10).sum())} for e in edges}
    return {"edges_km": list(edges), "bands": list(BANDS), "launches": int(len(geo["seeds"])), "sites_per_launch": int(b.shape[1]),
            "windows_per_site": int(n_win), "sites": sites.tolist(), "slots": (sites * n_win).tolist(),
            "total_sites": int(b.size), "total_slots": int(b.size * n_win), "sites_per_month": per_month,
            "sites_near_edges": near_edge, "distance_km": {"min": float(d.min()), "max": float(d.max()),
                                                          "quantiles_5_25_50_75_95": np.percentile(d, [5, 25, 50, 75, 95]).round(1).tolist()}}


def first_window_counts(geo: dict, edges=EDGES_KM) -> dict:
    """Slots per band in the first window (index 0) and the later ones"""
    sb = slot_band(geo, edges)
    return {"first": np.bincount(sb[:, :, 0].ravel(), minlength=4).tolist(), "later": np.bincount(sb[:, :, 1:].ravel(), minlength=4).tolist()}


def check_against_v2(v2_cfg) -> list[str]:
    """Names of CONFIG entries that differ from a balloongym.missions.PilotConfig (empty when they all match)"""
    return [k for k, v in CONFIG.items() if getattr(v2_cfg, k) != v]
