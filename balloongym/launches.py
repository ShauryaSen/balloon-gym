"""Explicit launches: where and when a mission starts, checked against the wind it flies in.

Fleet missions (missions.FleetConfig) and station keeping (tasks.make_task) can fix any part of a launch that is
otherwise drawn from the seed: the region or station centre, each balloon's position and altitude, the start
time (hours into the record, or UTC given the record's hour 0), and the fleet missions' sites and windows.
Every check raises ValueError naming the setting.

Longitudes are read modulo 360, so 359.9 and -0.1 are the same place. A global record holds every longitude;
a regional one only its own range (its axis in 0 to 360, as WindField requires).

A Wind carries no time origin, so a UTC start also needs the record's hour 0 (`record_utc`): hour_zero gives it
for a split, a month or a record file that stores its start_time.
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np

from balloongym import mission_scores as scores
from balloongym import records
from balloongym.sim.wind import is_global


def hour_zero(where) -> dt.datetime | None:
    """The UTC time of a record's hour 0: a split's or month's (00 UTC on the day before its first month, as
    records.day_of_year), or a record file's own start_time; None if neither says"""
    named = records.months(where) if isinstance(where, str) else None
    if named:
        first = dt.date.fromisoformat(named[0] + "-01") - dt.timedelta(days=1)
        return dt.datetime(first.year, first.month, first.day, tzinfo=dt.timezone.utc)
    try:
        with np.load(where) as record:
            if "start_time" not in record.files:
                return None
            return _utc(str(record["start_time"]), "start_time")
    except (OSError, TypeError, ValueError):
        return None


def _utc(text: str, what: str) -> dt.datetime:
    """An ISO 8601 time as an aware UTC datetime; a time without a zone is read as UTC"""
    try:
        t = dt.datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError as e:
        raise ValueError(f"{what} {text!r} is not an ISO 8601 time, e.g. 2022-07-05T06:00") from e
    return t.replace(tzinfo=dt.timezone.utc) if t.tzinfo is None else t.astimezone(dt.timezone.utc)


def check_time(hours: float | None, utc: str, record_utc: str, prefix: str = "launch") -> None:
    """Reject a start given both ways, a UTC start without the record's hour 0, or a non-finite hour"""
    if hours is not None and utc:
        raise ValueError(f"give {prefix}_hours or {prefix}_utc, not both")
    if utc and not record_utc:
        raise ValueError(f"{prefix}_utc needs record_utc, the record's hour 0 in UTC (a Wind carries no time origin; "
                         "launches.hour_zero gives it for a split, a month or a record with start_time)")
    if record_utc and not utc:
        raise ValueError(f"record_utc is read only with {prefix}_utc")
    if hours is not None and not math.isfinite(hours):
        raise ValueError(f"{prefix}_hours must be finite")
    if utc:
        _utc(utc, f"{prefix}_utc")
        _utc(record_utc, "record_utc")


def start_hours(hours: float | None, utc: str, record_utc: str) -> float | None:
    """The explicit start on the record's hour axis: `hours`, or `utc` less the record's hour 0; None if neither"""
    if hours is not None:
        return float(hours)
    if utc:
        return (_utc(utc, "launch_utc") - _utc(record_utc, "record_utc")).total_seconds() / 3600.0
    return None


def check_start(t0: float, episode_hours: float, hours, what: str = "launch_hours") -> float:
    """t0, if the record keeps HISTORY_HOURS before it (for the persistence forecast) and the episode plus
    MARGIN_HOURS after it (for the reference MPC's lookahead)"""
    hours = np.asarray(hours, float)
    lo, hi = float(hours[0]) + records.HISTORY_HOURS, float(hours[-1]) - episode_hours - records.MARGIN_HOURS
    if t0 < lo - 1e-6:
        raise ValueError(f"{what} {t0:g} h leaves {t0 - float(hours[0]):g} h of the record before it; the forecast needs "
                         f"{records.HISTORY_HOURS:g} h (start at {lo:g} h or later)")
    if t0 > hi + 1e-6:
        raise ValueError(f"{what} {t0:g} h leaves too little record after it for a {episode_hours:g} h episode plus "
                         f"{records.MARGIN_HOURS:g} h (start at {hi:g} h or earlier; the record ends at {float(hours[-1]):g} h)")
    return float(t0)


def check_pair(point, what: str) -> tuple[float, float]:
    """A (lat, lon) pair, finite, latitude within +-90"""
    if len(point) != 2:
        raise ValueError(f"{what} is (lat, lon), not {len(point)} numbers")
    lat, lon = (float(x) for x in point)
    if not (math.isfinite(lat) and math.isfinite(lon)) or abs(lat) > 90:
        raise ValueError(f"{what} ({lat:g}, {lon:g}) is not a place on Earth")
    return lat, lon


def check_triple(point, what: str) -> tuple[float, float, float]:
    """A (lat, lon, altitude_km) triple, finite, latitude within +-90"""
    if len(point) != 3:
        raise ValueError(f"{what} is (lat, lon, altitude_km), not {len(point)} numbers")
    lat, lon = check_pair(point[:2], what)
    if not math.isfinite(float(point[2])):
        raise ValueError(f"{what}'s altitude must be finite")
    return lat, lon, float(point[2])


def place(lat: float, lon: float, field, what: str) -> tuple[float, float]:
    """(lat, lon) on the record's axes, if the record holds the point"""
    la, lo = np.asarray(field.lat, float), np.asarray(field.lon, float)
    lon = float(lon) % 360.0
    if not la[0] <= lat <= la[-1]:
        raise ValueError(f"{what} latitude {lat:g} is outside the record's {la[0]:g} to {la[-1]:g}")
    if lon == 0.0 and lo[0] > 0.0 and lo[-1] == 360.0:
        lon = 360.0  # the eastern edge of a regional record that ends at 360
    if not is_global(lo) and not lo[0] <= lon <= lo[-1]:
        raise ValueError(f"{what} longitude {lon:g} is outside the regional record's {lo[0]:g} to {lo[-1]:g}")
    return float(lat), lon


def check_altitude(altitude_km: float, field, what: str) -> float:
    """altitude_km, if inside the record's band"""
    band = np.asarray(field.altitude_km, float)
    if not band[0] - 1e-6 <= altitude_km <= band[-1] + 1e-6:
        raise ValueError(f"{what} altitude {altitude_km:g} km is outside the record's band {band[0]:g} to {band[-1]:g} km")
    return float(altitude_km)


def region(lat0: float, lon0: float, radius_km: float, field, what: str = "centre") -> tuple[float, float]:
    """(lat0, lon0) on the record's axes, if the record holds the whole disk of radius_km about it"""
    la, lo = np.asarray(field.lat, float), np.asarray(field.lon, float)
    lat0, lon0 = place(lat0, lon0, field, what)
    reach = np.degrees(radius_km / scores.EARTH_RADIUS_KM)
    if lat0 - reach < la[0] or lat0 + reach > la[-1]:
        raise ValueError(f"the {radius_km:g} km region about {what} ({lat0:g}, {lon0:g}) leaves the record's latitudes "
                         f"{la[0]:g} to {la[-1]:g}")
    if not is_global(lo):
        margin = reach / np.cos(np.radians(abs(lat0) + reach))
        if lon0 - margin < lo[0] or lon0 + margin > lo[-1]:
            raise ValueError(f"the {radius_km:g} km region about {what} ({lat0:g}, {lon0:g}) leaves the regional record's "
                             f"longitudes {lo[0]:g} to {lo[-1]:g}")
    return lat0, lon0


def as_tuple(value):
    """Lists and arrays as nested tuples of floats, so a frozen config stays hashable; None and scalars unchanged"""
    if value is None or isinstance(value, (str, bytes)):
        return value
    if isinstance(value, (list, tuple, np.ndarray)):
        return tuple(as_tuple(v) for v in value)
    return float(value)
