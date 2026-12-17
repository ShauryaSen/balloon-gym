# Wind layers and station keeping

From the repository root, run `.venv/bin/python paper/layers/layers.py` to regenerate `layers.pdf`, `layers.png` and `training.csv` offline.

**Panel a.** `profile.csv` contains the first hour of `~/balloon-records/era5_tropics_jul2021_l18_1h.npz` at latitude 0°, longitude 300° (60°W), 16 July 2021 at 00 UTC. The dashed line joins the top and bottom winds by linear interpolation in altitude, as in `balloon_sim/degrade.py`. At 16.15 km the eastward component changes from −6.0 to +8.3 m/s. This example was chosen to illustrate a reversal. It does not estimate how often reversals occur or how much this one affected the flights.

**Panel b.** Each dot averages the fraction of a 48-hour flight spent within 50 km of launch over the same 32 tropical sites in July 2021, expressed as a percentage. Each bar averages five independently trained QR-DQN policies. Dots run left to right in training seed order. The reduced-level runs use `results/qrdqn/sweep/levels-{2,3,6,9,10}-s{1..5}/test.json`. The 18-level reference uses `results/qrdqn/r2-C{1..5}/test.json`. The script averages each file's 32 `test_twr50` values.

The reduced training winds retain the indicated levels and interpolate back to the full grid. Training forecasts subtract the same error, the full wind minus the wind 24 hours earlier, from each training wind. All policies fly the same 18-level test winds with the day-old forecast and onboard readings. The sites differ from training sites, but the weather window is shared. These results do not establish performance in a new year.

Contains modified Copernicus Climate Change Service information (ERA5, 2021). Neither the European Commission nor ECMWF is responsible for any use of this information.
