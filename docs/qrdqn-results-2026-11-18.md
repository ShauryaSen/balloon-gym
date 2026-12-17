# QR-DQN against the planners, station keeping (2026-11-18)

The go/no-go for using RL in the fidelity experiment (DESIGN 57). All controllers get the same information: the
day-old forecast, the wind readings the balloon takes, and the measured error correlation K.

**Result: QR-DQN passes.** The selected setup is within 50 km 0.315 of the time on the 32 test launches (mean of
5 training seeds, sd 0.012), against greedy 0.271 and the bar 0.187. Every seed beats greedy.

## Protocol

- Train on missions from seeds 100000 up; choose checkpoints and setups on 64 validation launches (200000 up);
  score once on the 32 test launches (0-31, the fidelity sweep's).
- Each run keeps its best-on-validation weights; the test score is from those weights.
- Bar, fixed before the runs: beat greedy (3 h MPC with readings) and reach coast + half the gap to 12 h MPC.
- 40M transitions per run, about 1-2 h on one dean GPU.

## Round 1: setups (one training seed, validation)

| Setup | Best validation |
|---|---|
| A: BLE recipe, lr 2e-6, 8 x 600 | 0.307 |
| B: lr 5e-5, 8 x 600 | 0.283, then fell to ~0.23 |
| C: lr 5e-5, 3 x 256 | 0.311 |
| D: lr 2.5e-4, 8 x 600 | 0.242, unstable |

Validation baselines: coast 0.085, greedy 0.214, 12 h MPC 0.259, MPC on the true wind 0.406.
A and C went on; B and D degrade at the higher learning rates.

## Round 2: 5 training seeds each (seeds 1-5)

| | Validation best, mean (sd) | Test, mean (sd) | Test, per seed |
|---|---|---|---|
| A | 0.310 (0.013) | 0.335 (0.005) | 0.340 0.338 0.328 0.330 0.338 |
| **C (selected)** | **0.315 (0.007)** | **0.315 (0.012)** | 0.294 0.324 0.320 0.311 0.322 |

C is selected because it is higher on validation, the only score allowed to choose. The gap is within noise,
and A happens to be higher on test; reporting A would be choosing on the test launches.

Test baselines (32 launches): coast 0.081, greedy 0.271, 12 h MPC 0.293, MPC on the true wind 0.438.

C minus a baseline, per launch, averaged over the 5 seeds, with a 95% bootstrap interval over launches:

| | Difference | 95% interval |
|---|---|---|
| C - greedy | +0.043 | [+0.002, +0.092] |
| C - 12 h MPC | +0.021 | [-0.016, +0.060] |

## What this does and does not say

- Verified: C beats greedy on all 5 seeds, and the interval over launches stays (narrowly) above zero; it is far
  above the half-gap bar.
- Not resolved: whether it beats the 12 h MPC; the interval includes zero.
- The interval is over launches only, with the policy averaged over seeds; seed spread is reported separately.
- One summer month of training wind (July 2021) and the tropics only.
