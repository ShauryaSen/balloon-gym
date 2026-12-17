"""HEALPix to the benchmark's latitude-longitude grid, in numpy (no healpy or earth2grid needed).

The NVIDIA weather models (cBottle, the DLWP-HEALPix family in PhysicsNeMo) work on HEALPix: 12 * nside^2
equal-area pixels. `centres` gives each pixel's latitude and longitude in the RING ordering (Gorski et al. 2005,
pix2ang_ring); cBottle's NetCDF output is in RING order (NEST data: reorder it first, e.g. earth2grid's
Grid.reorder). `to_grid` averages the pixels whose centres fall in each
cell of a regular grid, and takes the nearest pixel for a cell no centre falls in (near the poles at fine grids).
"""

from __future__ import annotations

import numpy as np


def centres(nside: int) -> tuple[np.ndarray, np.ndarray]:
    """(lat, lon) in degrees of every pixel, RING order"""
    npix, ncap = 12 * nside * nside, 2 * nside * (nside - 1)
    p = np.arange(npix)
    z, phi = np.empty(npix), np.empty(npix)

    north = p < ncap
    i = np.floor((1 + np.sqrt(1 + 2 * p[north])) / 2)
    j = p[north] - 2 * i * (i - 1) + 1
    z[north], phi[north] = 1 - i * i / (3.0 * nside * nside), (j - 0.5) * np.pi / (2 * i)

    middle = (p >= ncap) & (p < npix - ncap)
    q = p[middle] - ncap
    i = q // (4 * nside) + nside
    j = q % (4 * nside) + 1
    shift = np.where((i + nside) % 2 == 1, 1.0, 0.5)
    z[middle], phi[middle] = (2 * nside - i) * 2.0 / (3.0 * nside), (j - shift) * np.pi / (2 * nside)

    south = p >= npix - ncap
    q = npix - p[south]
    i = np.floor((1 + np.sqrt(2 * q - 1)) / 2)
    j = 4 * i + 1 - (q - 2 * i * (i - 1))
    z[south], phi[south] = -(1 - i * i / (3.0 * nside * nside)), (j - 0.5) * np.pi / (2 * i)
    return np.degrees(np.arcsin(np.clip(z, -1, 1))), np.degrees(phi) % 360.0


def to_grid(values: np.ndarray, nside: int, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """values (..., 12 nside^2) on HEALPix, RING order, to (..., lat, lon) on a regular grid of cell centres, by the
    mean of the pixels in each cell (the nearest pixel where a cell holds none)"""
    values = np.asarray(values)
    if values.shape[-1] != 12 * nside * nside:
        raise ValueError(f"{values.shape[-1]} pixels is not HEALPix nside {nside}")
    plat, plon = centres(nside)
    dlon = abs(float(lon[1] - lon[0]))
    row = np.rint((plat - lat[0]) / (lat[1] - lat[0])).astype(np.int64)
    col = np.rint(((plon - lon[0]) % 360.0) / dlon).astype(np.int64) % round(360.0 / dlon)
    inside = (row >= 0) & (row < lat.size) & (col < lon.size)
    cell = row[inside] * lon.size + col[inside]
    flat = values.reshape(-1, values.shape[-1])[:, inside]
    total = np.zeros((flat.shape[0], lat.size * lon.size))
    count = np.bincount(cell, minlength=lat.size * lon.size)
    for k in range(flat.shape[0]):
        total[k] = np.bincount(cell, weights=flat[k], minlength=lat.size * lon.size)
    out = total / np.maximum(count, 1)
    empty = np.flatnonzero(count == 0)
    if empty.size:  # nearest pixel by great-circle distance
        glat, glon = np.meshgrid(lat, lon, indexing="ij")
        a, b = np.radians(glat.reshape(-1)[empty]), np.radians(glon.reshape(-1)[empty])
        pa, pb = np.radians(plat), np.radians(plon)
        near = np.array([np.argmax(np.sin(x) * np.sin(pa) + np.cos(x) * np.cos(pa) * np.cos(y - pb)) for x, y in zip(a, b)])
        out[:, empty] = values.reshape(-1, values.shape[-1])[:, near]
    return out.reshape(*values.shape[:-1], lat.size, lon.size)
