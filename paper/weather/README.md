# Weather records and launch lists

Each file lists the ten-day ERA5 records of one split and, for the evaluation splits, the seed and start hour of every
launch in each record.

| File | Weather | Launches |
|---|---|---|
| `era5_train.json` | 2019, twelve records. The station-keeping policies use January, April and July. | drawn during training |
| `era5_val.json` | 2021, twelve records | 128, for model selection |
| `era5_test_coarse.json` | 2022, twelve records | 384, for testing |

Each record starts at 00 UTC on the 16th of a month. It holds winds every six hours for 240 hours, on a 1-degree grid
between 30S and 30N at all longitudes, at ERA5 model levels 49-66. The winds were regridded from an equal-area grid (HEALPix, nside 64).
The first 24 hours supply the day-old forecast. Flights start between hours 24 and 180.

The training-winds study also flew 2020, 2023 and 2024. Those records and launches follow the 2022 list exactly, with the
same dates, seeds and start hours in the other year.

Contains modified Copernicus Climate Change Service information. Neither the European Commission nor ECMWF is responsible
for any use of this information.
