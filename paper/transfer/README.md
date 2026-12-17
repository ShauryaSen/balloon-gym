# How much vertical detail does training need?

This exploratory check changes how much detail the balloon encounters **during training**. Every policy flies the same detailed weather at evaluation. In contrast, the [planner experiment](../evidence/) changes the wind information available **during a flight**.

**Main result.** On the three later weather records, policies trained with two wind layers stayed near the station for 16.4% of the flight, compared with 25.9% for those trained with all 18. That is 4.56 fewer hours per 48-hour flight. The gap was 9.5 percentage points (95% interval 5.9 to 13.3). Six layers gave 24.7%. The data allow anything from 3.5 points worse to 1.0 point better than 18, so these runs cannot establish that six layers suffice.

**Replication check.** The launch seeds and start hours match the December 11 pilot throughout. Of the 480 full-detail training flights, 479 reproduce exactly. For October launch 15 and training seed 4, the pilot recorded 562 steps inside 50 km and this run recorded 573. The difference shifts the three-record mean by 0.0024 percentage points. Both runs used the same evaluator. This run compiled it once per window with weights as inputs and used six CPU cores instead of four. The cause of the discrepancy is unknown. The table retains every new score.

## Figure in hours

Use `hours.pdf` for print or `hours.png` for slides. Rebuild both offline from the repository root with `.venv/bin/python paper/transfer/hours.py`.

**Suggested caption.** Hours spent within 50 km of the station during a 48-hour flight. Each dot averages 96 matched launches for one QR-DQN policy across three weather records beginning August 16, September 16 and October 16, 2021. Lines connect runs with the same training seed. Dark bars show five-run means. Training in July with 18 wind layers instead of two added 4.56 hours on average. All policies flew in the same 18-layer test winds.

**Checks.** The 18-layer mean exceeded the two-layer mean in all 15 comparisons pairing the same training seed and weather record. Each comparison averages 32 launches. The same policies and launch seeds appear across dates, so the comparisons are dependent. Excluding August, which contributed to fitting the forecast correction, the mean advantage was 5.15 hours. Both differences use the original step counts before rounding.

## Protocol

- **Training.** One tropical ERA5 record beginning July 16, 2021. The simulator retains either two, six or all 18 wind levels and interpolates between retained heights. The two-level version joins 14.33 and 20.22 km. The six-level version also keeps 15.11, 16.50, 17.58 and 19.07 km. The agent always gets 18 wind entries before the observation is encoded.
- **Forecast.** Every training simulator subtracts the same error from its own wind. That error is the full 18-level wind minus the wind 24 hours earlier. This isolates vertical detail in the simulated wind. It would take additional work to train from a source that only supplied two levels, since this experiment uses all 18 to construct the error.
- **Learner.** QR-DQN with two hidden layers of 256 units each and learning rate 0.00005. Five matched training seeds (1–5) per condition, 40 million transitions per run. Each run uses its best checkpoint on 64 separate launch sites in its own simulator. See [trainer](../../scripts/train_qrdqn.py) and [level interpolation](../../balloon_sim/degrade.py).
- **Later weather.** Each of 15 saved policies flew 32 launches on each of three 240-hour ERA5 records beginning August 16, September 16 and October 16, 2021. Every policy used all 18 levels, a day-old forecast and onboard readings. Launch seeds 0–31 and starting hours 25–174 match the [December 11 pilot](../pilot/). One flight lasts 48 hours. Each score counts the fraction of 960 three-minute steps ending within 50 km of the launch site.
- **Limits.** August contributed to fitting the forecast correction model. Its error scale is estimated on each evaluation record. These 2021 dates have already been examined, and the three training conditions were chosen after the July sweep. The experiment cannot establish generalization to an unseen year or the value of generated winds.

## Reading the uncertainty

Each monthly entry averages 32 launches and five runs. The overall mean gives each weather record equal weight. To compute the interval, draw 32 launch seeds with replacement and five training seeds with replacement independently. Reuse these same draws across weather windows and conditions so every comparison is paired. Average the differences over the selected launches, runs and all three records. Report the 2.5th and 97.5th percentiles of 10,000 draws. The intervals describe variation across launch and training seeds at these fixed dates. They do not cover variation across seasons or years, and are unadjusted for multiple comparisons.

## Reproduction

From the repository root, run `python paper/transfer/build.py` with NumPy. The script checks the 18-level runs against `paper/pilot/flights.csv`, then emits `transfer.tex`. Include it with `\input{transfer/transfer.tex}` in a manuscript in `paper/` using `booktabs`. The table label is `tab:training-layers`.

The 96 lines of data in `steps.csv` each contain one launch and 15 integer counts. For example, `L6_s3` is the number of steps inside 50 km for the policy trained with six levels and seed 3. Divide by 960 to recover the fraction.

Unicorn job 924065 used six CPUs and no GPUs. To repeat the flights, copy `fly.py` and `run.sh` to a fresh directory and submit `sbatch run.sh` from there. This requires the lab's saved weights, evaluation records and Python environment specified in those scripts, and the same BalloonGym checkout as the pilot (commit `3fa87ae`). No new policy training is necessary.

Contains modified Copernicus Climate Change Service information (ERA5, 2021). Neither the European Commission nor ECMWF is responsible for any use of this information.
