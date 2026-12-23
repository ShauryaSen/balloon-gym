"""Cut the Loon flight CSVs (Rhodes & Candido 2021, Zenodo 10.5281/zenodo.5119968) down to what the comparison needs.

    python -I prepare.py RAW_DIR OUT.npz

Keeps every row (unthinned) with |lat| <= 32, pressure 45-140 hPa, non-missing position and pressure, from all
`loon-flights-*.csv.gz` in RAW_DIR whose rows fall in 2011-2019 (Loon flew until May 2021; 2020-2021 files are not
downloaded and any later row is dropped). The sample filter itself is applied later (measure.py), so this file
keeps the rows the filter rejects too (needed to decide where a trajectory segment must stop).

Output arrays, one entry per row, sorted by flight then time:
    flight (int32 index into `flight_ids`), t (int64 s since 1970 UTC), lat, lon (deg, lon -180..180),
    alt_m (GPS geometric), p_hpa, u, v (velocity_u/v, m/s, NaN where Loon left them unset), omega (hPa/s),
    acs (int8), prop (int8, propeller_on)
"""

import glob
import os
import sys

import numpy as np
import pandas as pd

COLS = ["flight_id", "time", "latitude", "longitude", "altitude", "pressure", "acs", "propeller_on",
        "velocity_u", "velocity_v", "omega"]
END = pd.Timestamp("2020-01-01T00:00:00Z")


def main(raw: str, out: str) -> None:
    parts = []
    stats = []
    for path in sorted(glob.glob(os.path.join(raw, "loon-flights-*.csv.gz"))):
        n_all = 0
        for chunk in pd.read_csv(path, usecols=COLS, chunksize=2_000_000, low_memory=False):
            n_all += len(chunk)
            keep = (chunk["latitude"].abs() <= 32) & chunk["pressure"].between(45, 140) & chunk["longitude"].notna()
            c = chunk[keep]
            t = pd.to_datetime(c["time"], utc=True, format="ISO8601")
            c = c[(t < END).to_numpy()]
            t = t[t < END]
            parts.append(pd.DataFrame({
                "flight_id": c["flight_id"].astype(str).to_numpy(),
                "t": (t.astype("int64") // 10**9).to_numpy(),  # s, UTC
                "lat": c["latitude"].to_numpy(np.float64), "lon": c["longitude"].to_numpy(np.float64),
                "alt_m": c["altitude"].to_numpy(np.float32), "p_hpa": c["pressure"].to_numpy(np.float32),
                "u": c["velocity_u"].to_numpy(np.float32), "v": c["velocity_v"].to_numpy(np.float32),
                "omega": c["omega"].to_numpy(np.float32),
                "acs": c["acs"].fillna(0).to_numpy(np.int8), "prop": c["propeller_on"].fillna(0).to_numpy(np.int8),
            }))
        stats.append((os.path.basename(path), n_all))
        print(path, n_all, "rows read", flush=True)
    df = pd.concat(parts, ignore_index=True)
    df = df.sort_values(["flight_id", "t"], kind="stable").drop_duplicates(["flight_id", "t"])
    ids, flight = np.unique(df["flight_id"].to_numpy(), return_inverse=True)
    arrays = {k: df[k].to_numpy() for k in ["t", "lat", "lon", "alt_m", "p_hpa", "u", "v", "omega", "acs", "prop"]}
    np.savez(out, flight=flight.astype(np.int32), flight_ids=ids.astype(str), files=np.array(stats, dtype=str), **arrays)
    print(f"kept {len(df)} rows, {len(ids)} flights, {pd.to_datetime(df['t'].min(), unit='s')} .. "
          f"{pd.to_datetime(df['t'].max(), unit='s')}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
