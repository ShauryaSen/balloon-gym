# Reading the RL code: a guide (2026-11-20)

How the QR-DQN controller is built, trained and tested, in the order to read the code, with the numbers to
remember. Companion video: `docs/video/explainer-rl-2026-11-20.mp4`. Line numbers are as of commit `e675708`.

Read in this order: **kernel → environment → agent → training script**. About 550 lines in all.

| File | Lines | What it is |
|---|---|---|
| `scripts/measure_error_covariance.py` | 144 | Measures how the forecast error is correlated |
| `scripts/fit_measured_kernel.py` | 113 | Turns those measurements into a kernel K |
| `balloon_sim/station_env.py` | 144 | The environment: step, readings, observation, reward |
| `balloon_sim/qrdqn.py` | 300 | The agent: network, loss, replay, exploration, training loop, evaluation |
| `scripts/train_qrdqn.py` | 109 | Runs training, picks the checkpoint, flies the test |

## 1. The kernel K: measured, then fitted

**Question it answers:** if the forecast is wrong by some amount where the balloon is, how wrong is it nearby?

### Measure (`scripts/measure_error_covariance.py`)

- **Data:** 8 summer weeks of ERA5, 10°S–10°N, 18 levels, hourly (May–Sep 2020, May/Jun/Aug 2021). None is the
  July 2021 week the experiments fly on.
- **The error** (`error_field`, line 52): truth − forecast, where the forecast is the truth 24 h earlier. Each
  level's mean is removed (line 59), so K describes the spread, not a constant bias.
- **Correlation** (`correlation`, line 64): sum(a·b) / sqrt(sum(a²)·sum(b²)), over every point, both wind
  components pooled.
- **`measure`** (line 69) shifts the error field against itself:
  - east: 0 to 8 grid cells of 2° (0 to about 1,780 km), by `np.roll` along longitude (line 76);
  - north: the same number of rows (line 79);
  - time: lags of 0 to 36 h (lines 81–83);
  - altitude: every pair of levels, giving an 18 × 18 table (lines 86–94).
- **Output:** `results/error-covariance-2026-11-18.json`, one entry per week.

Measured correlations, mean of 8 weeks: east 0.94 at 222 km, 0.57 at 890 km, 0.22 at 1,780 km; time 0.81 at 5 h,
0.53 at 10 h.

### Fit (`scripts/fit_measured_kernel.py`)

Raw measured curves are not guaranteed to be a valid covariance, so each direction is put in a form that is.

| Direction | Form | Fitted value | Lines |
|---|---|---|---|
| Sideways | Matern, smoothness picked from 1/2, 3/2, 5/2; one length east, one north; least squares out to 1,500 km | Matern 3/2, **1,055 km east, 715 km north** (mse 0.00014) | 61–71 |
| Time | Matern 3/2, least squares on the first 12 h only | **10.8 h** | 73–76 |
| Altitude | The measured 18 × 18 table itself, mean over weeks, negative eigenvalues set to 0 (none needed it) | keeps the sign flip 2–3 km away | 78–96 |

- **Why only 12 h in time:** past that, a persistence forecast makes errors anticorrelate by construction, which
  a real forecast would not.
- **K = sigma² × sideways × time × altitude** (a product of valid kernels is valid). sigma is not fitted: it is
  the error's RMS in the record being flown, 5.01 m/s.
- **Between levels**, the table is read with straight-line weights (`belief._level_weights`, `belief.py` line 267).
- **Two "reach" numbers, both right:** 1,055 km is the Matern length parameter; the correlation falls to 1/e at
  about 1,330 km. Same curve, two ways to quote it.
- **Output:** `results/measured-kernel-2026-11-18.json`, loaded by `MeasuredKernel.load` (`belief.py` line 238).

## 2. The environment (`balloon_sim/station_env.py`)

The module docstring (lines 1–27) is the best summary; read it first.

### Settings (`EnvConfig`, line 43)

| Setting | Value |
|---|---|
| Station radius | 50 km |
| Steps per flight | 960, each 3 min (48 h) |
| Readings | one every 6 steps (18 min), the last 48 kept (14.4 h) |
| Reading noise the belief assumes | 0.5 m/s |
| sigma | 5.01 m/s (the day-old forecast's error, set in `train_qrdqn.py` line 67) |
| Climb per step | 1.1 km per 3 h → 18.3 m (`fidelity.py` lines 26, 29, 144) |

### One step (`env_step`, line 133)

1. Action → climb of +18.3 m, 0 or −18.3 m (line 136).
2. Move the balloon in the **true** wind for 3 min (line 137).
3. Reading = true wind − forecast at the new position (line 138).
4. If due (every 6th step), write it over the oldest of the 48 stored readings (lines 139–143).
5. Return the new observation, the reward, and whether 960 steps are done.

### The corrected wind column (`_column`, line 77)

A GP update, for the 18 levels at the balloon's position:

- `prior` (line 82): the forecast at each level.
- `K` (line 88): kernel between the stored readings (48 × 48), plus the reading noise on the diagonal (line 89).
- `kq` (line 91): kernel between the 18 levels and the readings.
- **mean = forecast + kq · K⁻¹ · residuals** (lines 95–97).
- **uncertainty = sqrt(sigma² − what the readings explain) / sigma**, between 0 and 1 (lines 98–100).

### The observation (`observe`, line 103): 112 numbers

`obs_size` (line 68): 7 + 3 × (2 × 18 − 1) = **112**.

| Index | What | Line |
|---|---|---|
| 0 | altitude, 0 at the bottom of the band to 1 at the top | 112 |
| 1, 2 | sin and cos of the direction to the station | 112 |
| 3 | distance, squashed: d / (d + 250 km) | 112 |
| 4–6 | last action, one-hot: up, stay, down | 113 |
| 7–111 | 35 slots × 3: uncertainty, angle to the station ÷ π, speed s / (s + 30 m/s) | 115–124 |

- The 35 slots are centred on the balloon's level (line 124), so the middle slot is always "my level".
- Slots outside the band are (0, 1, 1): "certain, pointing away, full speed" (line 123). This is BLE's padding.
- Not in it: no map, no clock, no wind away from the balloon's column.

### The reward (`reward`, line 128)

1 inside 50 km; outside, 0.4 × 2^(−(d − 50) / 100): 0.4 at the edge, 0.2 at 150 km, 0.1 at 250 km.

## 3. The agent (`balloon_sim/qrdqn.py`)

### Settings (`QRConfig`, line 37) — BLE's values, with our two changes in bold

| Setting | BLE | Ours (setup C) |
|---|---|---|
| Layers | 8 (7 hidden of 600) | **3 (2 hidden of 256)** |
| Learning rate | 2e-6 | **5e-5** |
| Quantiles per action | 51 | 51 |
| Discount gamma | 0.993 | 0.993 |
| n-step return | 5 | 5 |
| Batch | 32 | 32 |
| Replay memory | 2,000,000 | 2,000,000 |
| One update per | 4 transitions | 4 transitions |
| Target network refresh | every 100 updates | every 100 updates |
| Warm-up before learning | 500 transitions | 500 |
| Adam epsilon | 2e-5 | 2e-5 |
| Exploratory episodes | 80% | 80% |
| Policy phase / walk phase | 4 h / 2 h (80 / 40 steps) | same |
| Balloons in parallel | — | 128 |

Setup C was chosen over BLE's own on validation (0.315 vs 0.310); the difference is within noise.

### Network (lines 62–82)

- `init_params` (line 62): 112 → 256 → 256 → 153. "layers = 3" counts the output layer, so 2 hidden layers.
- `quantiles` (line 72): ReLU between layers; the 153 outputs are reshaped to 3 actions × 51 quantiles.
- `act` (line 81): mean of the 51 per action, then arg max. No epsilon.

### Loss (`quantile_huber`, line 85; `loss`, line 220)

- Target for a transition (line 226): **the 5-step discounted reward + gamma⁵ × the target network's 51
  quantiles at its own best action**.
- Each predicted quantile is pulled toward the target's quantiles with a Huber loss (kappa 1), weighted so the
  i-th quantile settles at the (i + 0.5)/51 point of the target's spread (lines 87–90).

### Replay (lines 149–194)

- Stored as (time row, balloon): 2,000,000 / 128 = 15,625 rows.
- New transitions get the highest priority seen so far (line 169).
- `replay_sample` (line 180): draws 32 with probability ∝ priority; builds the 5-step return, stopping at an
  episode's end (lines 186–192); importance weight 1/sqrt(probability) (line 193).
- After an update, priority = sqrt(loss) (line 237).

### Exploration (`explorer_step`, line 132)

- Decided per episode: exploratory with probability 0.8 (line 128).
- In an exploratory episode: 80 steps of the policy, then 40 steps of a random walk, repeating (lines 134–138).
- The walk keeps a target pressure that drifts by Gaussian steps (line 140) and goes up or down toward it with
  100 Pa of slack (line 142).

### Training loop (`vector_step`, line 247)

1. All 128 balloons pick an action (policy, or the walk if exploring) (lines 250–251).
2. All step in the simulator (line 252); the 128 transitions go into replay (line 253).
3. Finished episodes restart from a random training launch (lines 254–256).
4. 128 / 4 = **32 gradient updates** (line 269).

An episode ends on time, not on a terminal state, so the return bootstraps through the end.

### Evaluation (`evaluate`, line 285)

The greedy policy, a whole 960-step flight per launch; returns the share of steps within 50 km (TWR50).

## 4. The training script (`scripts/train_qrdqn.py`)

- **Launches** (lines 68–70): training seeds 100,000–102,047 (2,048); validation 200,000–200,063 (64); test
  0–31 (32, the fidelity sweep's).
- **Length** (as run, `results/qrdqn/sweep/sweep.sh`): 312,500 vector steps × 128 = **40 million transitions**,
  about 10 million updates, 1–2 h on one GPU.
- **Validation** every 20,000 vector steps (2.56 million transitions): 16 checks. The best one's weights are
  kept (lines 88–94).
- **Test** (line 102): the best-on-validation weights fly the 32 test launches once, in the real wind with the
  real forecast.

### Training inside a copy (`--copy`, lines 72–76)

- `sim_truth` = the copy (`degrade.copy`, `degrade.py` line 292).
- `sim_forecast` = copy − (truth − truth 24 h earlier): the same real forecast error laid on the copy, so only
  the wind differs between copies.
- Readings come from the copy. The kernel and sigma are the real ones in every copy.
- Validation, and so the checkpoint choice, is inside the copy (line 89). Validation in the real wind is logged
  (line 92) but chooses nothing.

## 5. Inference, step by step

Per 3-minute step at test time (`evaluate` → `env_step` → `observe` → `act`):

1. Move in the real wind; take a reading if 18 min have passed.
2. Correct the 18-level column with up to 48 readings (one 48 × 48 solve).
3. Build the 112 numbers.
4. One network pass: 3 × 51 quantiles.
5. Mean per action, arg max.

No learning, no exploration, no planning.

## 6. Results to remember

| Controller | TWR50, 32 test launches |
|---|---|
| MPC on the true wind | 0.438 |
| **QR-DQN (setup C)** | **0.315, sd 0.012 over 5 training seeds** |
| MPC, 12 h, forecast + readings | 0.293 |
| Greedy (MPC, 3 h) | 0.271 |
| Coast | 0.081 |

- C − greedy: +0.043 [+0.002, +0.092]. C − MPC: +0.021 [−0.016, +0.060], not resolved.
- Files: `results/qrdqn/r2-C{1..5}/{test.json, curve.jsonl}`; write-up `docs/qrdqn-results-2026-11-18.md`.

## 7. What differs from BLE (say these if asked)

- No power model: BLE's battery, solar and power features and its power penalty are dropped.
- 18 altitude levels instead of BLE's 181 pressure levels, so 112 inputs instead of 1,099.
- The belief uses our measured K, not BLE's hard-coded GP.
- A smaller network and a higher learning rate, chosen on validation.
- 128 balloons fly in parallel on one GPU, with 32 updates per step to keep BLE's 1 update per 4 transitions.
- One July week of wind for training and testing; launches differ, the week does not.
