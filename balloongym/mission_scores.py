"""Scores for two fleet missions, area coverage and targeted observation.

Both score a flight that has already been flown, from the balloons' positions alone: `lat` and `lon` are
(samples, balloons) arrays. A point is in a footprint when it lies strictly within its radius.

area coverage         the share of a region under the fleet's footprints, averaged over time. A cell under two
                      balloons at once counts once.
targeted observation  the share of (site, time window) slots in which some balloon saw the site. A slot counts
                      once, however many balloons or samples see it; a later window of the same site is a new slot.
"""

from __future__ import annotations

import numpy as np

from balloongym.sim.dynamics import EARTH_RADIUS_M

EARTH_RADIUS_KM = EARTH_RADIUS_M / 1000.0


def offset(lat0: float, lon0: float, east_km, north_km) -> tuple[np.ndarray, np.ndarray]:
    """The point east_km and north_km from (lat0, lon0). East is measured along the destination's parallel, so a
    regular (east, north) lattice keeps equal areas (the sinusoidal projection)"""
    lat = lat0 + np.degrees(np.asarray(north_km, float) / EARTH_RADIUS_KM)
    lon = lon0 + np.degrees(np.asarray(east_km, float) / (EARTH_RADIUS_KM * np.cos(np.radians(lat))))
    return lat, lon % 360.0


def region_cells(lat0: float, lon0: float, radius_km: float, cell_km: float) -> tuple[np.ndarray, np.ndarray]:
    """Cell centres of a disk-shaped region. Every cell is cell_km square, so all cells have the same area"""
    n = int(radius_km // cell_km) + 1
    x = (np.arange(-n, n) + 0.5) * cell_km
    east, north = np.meshgrid(x, x)
    keep = east**2 + north**2 <= radius_km**2
    if not keep.any():
        raise ValueError(f"no {cell_km:g} km cell centre lies within {radius_km:g} km: use smaller cells")
    return offset(lat0, lon0, east[keep], north[keep])


def _unit(lat, lon) -> np.ndarray:
    phi, lam = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.stack([np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)], axis=-1)


def closeness(lat, lon, point_lat, point_lon) -> np.ndarray:
    """Cosine of the great-circle angle from every position to every point: shape lat.shape + (points,)"""
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):  # false alarms from some NumPy builds on Apple silicon
        return _unit(lat, lon) @ _unit(point_lat, point_lon).T


def within(lat, lon, point_lat, point_lon, radius_km: float) -> np.ndarray:
    """Whether each point is strictly within radius_km of each position: shape lat.shape + (points,)"""
    return closeness(lat, lon, point_lat, point_lon) > np.cos(radius_km / EARTH_RADIUS_KM)


def area_score(lat: np.ndarray, lon: np.ndarray, cell_lat, cell_lon, footprint_km: float, chunk: int = 64) -> dict[str, float]:
    """lat, lon: (samples, balloons), samples evenly spaced in time.

    coverage      time mean of the share of cells under at least one footprint (the headline)
    ever_covered  share of cells under a footprint at any time
    overlap       time mean of the share under two or more (counted once in coverage)
    """
    cells = len(cell_lat)
    covered = overlap = 0
    ever = np.zeros(cells, bool)
    for i in range(0, len(lat), chunk):
        count = within(lat[i : i + chunk], lon[i : i + chunk], cell_lat, cell_lon, footprint_km).sum(axis=1)  # (t, cells)
        covered += int((count > 0).sum())
        overlap += int((count > 1).sum())
        ever |= (count > 0).any(axis=0)
    total = len(lat) * cells
    return {"coverage": covered / total, "ever_covered": float(ever.mean()), "overlap": overlap / total}


def draw_windows(rng: np.random.Generator, n_sites: int, episode_hours: float, period_hours: float, open_hours: float) -> np.ndarray:
    """(sites, windows, 2): each window's [opening, closing) hour after launch. Every site has one window in every
    whole period, at its own fixed phase"""
    if not 0 < open_hours <= period_hours <= episode_hours:
        raise ValueError("need 0 < open_hours <= period_hours <= episode_hours")
    n = int(episode_hours // period_hours)
    opens = rng.uniform(0.0, period_hours - open_hours, (n_sites, 1)) + period_hours * np.arange(n)
    return np.stack([opens, opens + open_hours], axis=2)


def slot_hits(lat: np.ndarray, lon: np.ndarray, hours: np.ndarray, site_lat, site_lon, windows: np.ndarray, footprint_km: float) -> np.ndarray:
    """(sites, windows) bool: some balloon had the site in its footprint at a sample inside that window.
    lat, lon: (samples, balloons); hours: (samples,) after launch"""
    seen = within(lat, lon, site_lat, site_lon, footprint_km).any(axis=1)  # (t, sites), balloons merged
    t = np.asarray(hours, float)[:, None, None]
    inside = (t >= windows[None, :, :, 0]) & (t < windows[None, :, :, 1])  # (t, sites, windows)
    return (inside & seen[:, :, None]).any(axis=0)


def targeted_score(lat, lon, hours, site_lat, site_lon, windows, footprint_km: float) -> dict[str, float]:
    """visit_fraction  share of (site, window) slots observed (the headline)
    visits          their number
    sites_seen      share of sites observed in at least one window"""
    hits = slot_hits(lat, lon, hours, site_lat, site_lon, windows, footprint_km)
    return {"visit_fraction": float(hits.mean()), "visits": int(hits.sum()), "sites_seen": float(hits.any(axis=1).mean())}
