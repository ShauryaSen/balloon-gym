# ERA5 transfer records

Unicorn job 981082 built twelve 240-hour tropical windows per split starting on the 16th of each month at 00 UTC. Each stores winds at 41 times from hour 0 through 240, separated by six hours. The records use ERA5 model levels 49–66, a 1° grid from 30°N to 30°S, and all longitudes. The input was first averaged onto a global equal-area grid (HEALPix, NEST, nside 64). These are regridded weather reconstructions. A 1° output spacing does not imply every atmospheric feature on that scale is resolved.

- [2019 training subset](era5_train.json) has 12 segments. The full 2007–2019 archive is a separate alternative. Do not append these windows to it.
- [2021 validation](era5_val.json) assigns 128 launches across months for selecting controllers.
- [2022 evaluation](era5_test_coarse.json) assigns 32 launches per month for 384 flights. Each month samples a ten-day window. Months are represented equally. These files specify launches, not completed controller results.

Rebuild with the [record exporter](../../v2/scripts/transfer_records.py) and local ERA5 band arrays. The first 24 hours supply forecast history, then each 48-hour flight starts at hour 24–180, retaining 12 hours for planning. Slurm commands are in [the launcher](../../v2/scripts/transfer_records.sh). Set a scratch output location explicitly for the 474-window full archive.

## July sensitivity check

[Results](july-resolution.json) from Unicorn job 981118. Compare the two ERA5 exports on 16–26 July 2021 at the same 2° points within 10° of the equator. Across 81,180 shared location-times on the six-hour grid, 73.88% of columns in the new data and 73.36% in the earlier data contain both eastward and westward winds. Mean 24-hour vector change is 6.366 vs 6.152 m/s. Pair by model-level index because the old approximate pressure labels differ in nominal height by up to 199 m.

To isolate the effect of sample timing, use only the older hourly data. Retain every sixth hour and linearly reconstruct the missing hours. Mean 24-hour vector change falls from 6.145 to 5.899 m/s, and east–west reversal frequency falls from 73.37% to 73.07%. These statistics describe one window. Their similarity does not establish equal controller performance or agreement with independent observations.

Run from the repository root with both records available:

```sh
python v2/scripts/transfer_records_check.py \
  ~/balloongym-transfer/records/era5_val/era5_tropics_2021-07_l18_6h.npz \
  ~/balloon-records/era5_tropics_jul2021_l18_1h.npz
```

Contains modified Copernicus Climate Change Service information (ERA5, 2019, 2021 and 2022). Neither the European Commission nor ECMWF is responsible for any use of this information.
