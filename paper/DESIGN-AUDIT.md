# Design audit of every experiment and arm · 14 December 2026

Read-only review. No 2022 score from the five-source experiment was opened. Sources: `paper/*`, `v2/*.md`,
`v2/scripts/transfer_*`, `docs/plans-2026-12-13/`, `../balloon-sim/docs/fidelity-design-2026-11-06.md` (the locked
fidelity design), the Claude logs under `~/.claude/projects/-Users-shauryasen-Dev-{zermelo,balloon-sim,balloon-gym}`
and the Codex main-thread logs under `~/.codex/sessions/2026/12/13-14`. "Pre-registered" means it is written in a
plan dated before the result existed.

Labels: **[F]** file reference, **[Q]** quote from a chat log, **[I]** my inference, **[N]** no recorded reason.

## Headline findings

1. **The locked transfer design was never run.** On Dec 11–13 the user agreed: "ERA5 arm trains on 2007–2019",
   "Generator arms: matched hours, plus a 4× arm", "ERA5 data-scaling curve (1, 3, 6, 13 years, 5 seeds); user:
   'yeah sure'", "Report the train-vs-test gap; user: 'yeah'" [Q, zermelo b25658, 2026-12-13T05:25]. The Dec 13 plan
   calls "ERA5-13y vs generator-matched … the claim" [F `docs/plans-2026-12-13/experiments-eval.md:152`]. What runs
   is three 240-hour windows of 2019 for four sources and 312 archive windows. I found **no recorded decision** to
   shrink the generator arm to three windows or to drop the scaling curve, the 4× arm or the train-vs-test gap.
   The three-window design first appears fully formed in the Dec 14 21:47 brief to the writing worker [Q, Codex
   rollout 01a2767b]. A later assistant turn says it plainly: "Our cBottle arm cannot win as designed … the best it
   can do is tie" [Q, balloon-gym 304722, 2026-12-14T23:54].
2. **The fidelity study's pre-registered test is missing from the paper, and post-hoc arms replaced it.** The
   locked design (commit f91fa39, Nov 5) states one "pre-registered primary test": the rank correlation of control
   loss with wind error versus level-difference error, decided by five error shapes at one size (uniform offset,
   offset by altitude, random, random by altitude, persistence) [F fidelity-design-2026-11-06.md:14-20, 132-145].
   The Nov 17 result was "control loss follows the wind error, not the level differences" [F balloon-sim commit
   9f77008]. The shape arms are now excluded as "July-only ablation arms … `base` error shapes" [F
   `paper/fidelity/README.md`, note 3]. The 40 planner and 20 learner error-model conditions were added the next
   day (commit 55915dc, Nov 18, 11:41), and their size grid is labelled "The spacing is a choice (assumed)" [F
   `balloon_sim/fidelity.py:46-50`]. The locked design also said sizes would be "multiples of a day-old forecast,
   not m/s". The appendix reports the post-hoc ladders in m/s and omits the test that was registered.
3. **2022 has already been opened** for the 2/6/18-level reference run (job 981381, `paper/annual`). It selects
   nothing. But the five-source settings changed on the same evening: the archive went from 474 to 312 windows
   and `--train-missions` went from 2048 to 2184 [F Codex log 21:39 → 21:48]. The files do not show whether
   981381's scores were read before that change. The tuned generator's ρ = 0.9 was picked on four dates, two of
   them in 2022 [F `paper/EXPERIMENTS.md`].

## A. Five-source transfer (section 6)

Shared protocol: QR-DQN setup C, 40M transitions, five seeds, 128 validation launches in 2021, 384 test launches
in 2022, σ = 3.2 m/s.

| Arm | Reader's question / section and claim | Who chose the settings and why | Fixed before results? | Confounds against its comparator | Verdict |
|---|---|---|---|---|---|
| **ERA5 limited**: Jan, Apr, Jul 2019, 3×240 h, each cycled about 108× | "What does a little real weather buy?" §6 reference row; every three-window arm is paired with it | The month and year choice has no recorded reason [N]. The Dec 13 plan has no three-window ERA5 arm; its ERA5 arm is 13 years. Jan, Apr and Jul probably come from the cBottle generation budget [I] | Yes, before any 2022 five-source score. After the July-2021 2022 reference run? Unknown | QBO 2019 Jan −3.3, Apr +6.3, Jul +7.3 (mostly westerly); 2022 test easterly in Jan–Aug [F ledger]. Covers 3 of 12 test months | **Keep with fix:** report per-window and per-QBO-phase scores. Never present it as "ERA5" in general |
| **ERA5 archive**: 312 of 474 windows, the first and last segment in each month, 2007–2019, each seen about once | "Why not just train on ERA5?" §6 | The user agreed on 2007–2019 because "13 years is the most ERA5 the generator saw" [Q b25658 19:50]. The 312 subset was changed from all 474 at about 21:48 on Dec 14, "because each 40M run can use at most 326 distinct episodes" [F ledger; Codex log]. "First and last" has no recorded reason [N] | Partly. The subset changed late on Dec 14 | It differs from limited in **amount, months (12 vs 3), QBO phases (both vs one) and years**, all at once. Its years overlap the tuned generator's fine-tune data | **Keep with fix:** claim "broad ERA5 coverage", not "amount of data". It cannot separate amount from season without a 12-month single-year arm |
| **GP random wind**: fixed mean u from +12 to −10 m/s × cos(lat), plus 6 m/s noise drawn from `gp_fitted`; three draws with seeds 201901, 201904 and 201907 on the 2019 grids | "Is any structured wind enough?" §6 | Everything is **inherited from defaults**: the mean is `synthetic()`'s, 6 m/s is `random_field`'s default, and the kernel is the forecast-error kernel (544 km, 1.3 km, 9.1 h), fitted to the **day-old error** of July 2021 at 20–50°N [F `transfer_gp.py:19-23`, `sim/config.py:33-41`]. The plan said a GP "whose per-level mean and spread and correlation lengths are fitted to the 2007–2019 ERA5 records" [Q zermelo 3edddb 22:18]. That was not done | Yes | Its noise is error-shaped, not weather-shaped. Its 24-hour persistence error is 8.31 vs 5.33 m/s for ERA5 [F ledger], or 10.4 vs 6.4 m/s as mean vector change [F generator stats]. Opposing winds 97.5% vs 68%. No season or QBO, so "same window dates" is meaningless for it | **Replace** with a GP fitted to tropical ERA5 2007–2019 statistics (mean profile, variance, lengthscales), with 24-hour predictability matched to ERA5. As built, a gap mixes structure with forecast difficulty and cannot be interpreted |
| **cBottle original**: released model, 50 and 200 hPa interpolated to 18 levels, Jan, Apr and Jul 2019 conditioning | "Did the fine-tune help?" §5–6 | Recommended on Dec 13: "this baseline is expected to fail" because levels:2 cost 0.33 [Q 3edddb 22:18] | Yes | Its outcome is predicted by fidelity levels:2. It also differs from tuned in forecast difficulty (24-hour change 3.66 vs 5.30 m/s) and in fine-tune data | **Keep, with confounds named.** It is the only credit check for the fine-tune. Say it mostly restates the levels:2 result |
| **cBottle tuned**: 18 generated levels, ρ = 0.9, three windows | "Is our generator good training weather?" §5–6, the paper's generator claim | The fine-tune years 2007–2019 were the user's choice [Q]. **ρ = 0.9 was picked on 4 dates, two in 2022** [F ledger]. The three windows have no recorded reason [N] | No: ρ was selected partly on the test year | Its information comes from 13 years of ERA5, but it sees three windows. July is QBO-easterly (−14.8 m/s) against westerly 2021 [F generator README]. Its 24-hour change is 5.30 against ERA5's 6.37, so its forecasts are easier. Opposing winds 31% vs 68% | **Keep with two fixes:** redo the ρ pick on 2021 only, and state that the equal-window design can show at most parity. It cannot support "a generator beats real data" |
| **Correction scale σ = 3.2 m/s**, all arms | Fairness: no test window sets σ | Inherited from the `BeliefConfig` default, which was fitted at **20–50°N** [F config.py:33-38]. The tropical day-old error is 5.0–5.3 m/s [F LOCAL.md; ledger] | Yes | Equal across arms, so it is a fixed nuisance. The fidelity learner sweep used 5.01, so §4 and §6 are not on one footing | **Keep and disclose.** Do not compare §4 and §6 numbers directly |
| **2,184 training launch draws** | none, beyond reproducibility | Changed from the default of 2048 at about 21:48 on Dec 14 [N]. 2184 = 7×312 = 728×3 [I] | Late on Dec 14 | none | Keep, and record the reason |

## B. Fidelity, planner (MPC), 73 conditions, 4 dates × 32 launches (§4 "during flight")

| Item | Reader's question / claim | Origin | Fixed before results? | Confounds | Verdict |
|---|---|---|---|---|---|
| coast, truth, forecast_blind, forecast_measured | How much do readings add, and how far is that from perfect wind? (+5.38 h claim) | Locked design | Yes | The measured kernel was fitted on 8 windows that include August. August is excluded from the scored dates | **Keep** |
| forecast_assumed | Does fitting the kernel matter? No claim uses it | The design | Yes | — | **Drop** from the main text. It may stay in the appendix |
| levels:1,2,3,6,9,10, off | Which vertical detail matters (Fig 2a) | Locked ladder (18, 10, 9, 6, 3, 2, 1). 10 is BLE's level count. The 10-level rung was added at 18:18 on Nov 17 [F commit ea6891a], before the results commit at 19:58 | Yes | Interpolation always keeps the ends of the band | **Keep** |
| on/levels:* | Do readings rescue coarse winds? | Locked design, crossed with readings | Yes | — | **Keep** |
| frames:3,6,12,24,frozen (± on) | Is 6-hourly enough? This justifies the 6-hour record format. The paper never says so | Locked design | Yes | Truth is hourly | **Keep frames:6 only, and tie it to the record format.** Move the rest to the appendix |
| grid:2,4,8 (± on), i.e. 4°, 8° and 16° | none. The records are 1°, finer than the truth (2°) | Locked design | Yes | Cannot speak to 1° | **Drop** from the main text, appendix at most. It cannot justify the 1° choice |
| simplex, gp_ble, gp_fitted and persistence_scaled @ 0.5, 1, 2, 3.5, 5 m/s (± on), 40 conditions | Does the shape of forecast error matter? No sentence in main.tex uses it | **Post hoc** (Nov 18, after the Nov 17 result). "The spacing is a choice (assumed)" | No | Sizes in m/s, not the registered multiples | **Drop** all except persistence_scaled (the real error shape), if a size curve is wanted. Label the rest exploratory |
| Excluded: shapes offset, offset_altitude, random, random_altitude, persistence; climb=2; horizons 6/24; greedy; reach; gap | The shapes are **the registered test** | Locked design | Yes | — | **Restore the shape contrast and the rank-correlation test**, and report that the hypothesis failed. The other exclusions are fine |

## C. Fidelity, learner (QR-DQN), 36 conditions, trained and tested in the July 2021 window

| Item | Question / claim | Origin | Before results? | Confounds | Verdict |
|---|---|---|---|---|---|
| truth (r2-C1..5) | Reference | Setup C was chosen over A on validation (31.5 vs 31.0). A had the higher test score, 33.5 | Yes | Validation is the same July window | Keep |
| levels:1,2,3,6,9,10 (Fig 1b) | Must training winds have vertical detail? | Locked design | Yes | Test is **in the training weather window** (new sites only) | **Keep, labelled as same-window** |
| frames:*, grid:* | none in main.tex | Locked design | Yes | Same window | **Drop** from the paper. These are appendix rows with no claim |
| simplex/gp_ble/gp_fitted/persistence_scaled ×5 | none (here they perturb the training wind) | Post hoc | No | — | **Drop** |
| persistence (training on day-old wind) | none. The scorer skips it | — | — | — | **Drop** |

## D. Level-count transfer runs

| Item | Question / claim | Origin | Before results? | Confounds | Verdict |
|---|---|---|---|---|---|
| 2/6/18 on Aug, Sep, Oct 2021 (`paper/transfer`, tab:training-layers) | Does the level gap survive new weather? | 2, 6 and 18 were "chosen after the July sweep" [F transfer README] | No | August helped fit the kernel. σ is estimated **from each evaluation record**. Staggered starts | **Drop** from the main text. It is superseded by the cleaner 2022 run |
| 2/6/18 on 2022, 384 launches (`paper/annual`) | The same, on the shared test | Settings chosen after July | Levels no; σ fixed | 2° hourly training vs 1° 6-hourly test. Uses the test year | **Keep as the §4 evidence**, and state when it was read relative to the Dec 14 setting changes |
| Pilot table (Dec 11, learner vs MPC, Aug–Oct) | "for scale" | — | — | σ from the evaluation window, the leak in REVIEW #3. A different protocol | **Drop** from the main text |

## E. Other evidence

| Item | Question / claim | Origin | Verdict |
|---|---|---|---|
| Fig 1a profile (0°, 60°W, 16 Jul 2021) | An illustration | "chosen to illustrate a reversal" [F layers README] | Keep, and say it was selected |
| Generator statistics (§5) | Does it look like weather? | Computed blind to transfer results. ERA5 2021 is the yardstick | Keep. Use the launch-band figures only. The 16 figure variants are slop; cut to one set |
| Radiosondes July 2021 | How far can ERA5 be trusted? | — | Keep. `paper/sondes/2022/` exists unreferenced: confirm it holds weather only, or delete it |
| July resolution check | Grid sensitivity | One window | Keep as one sentence |
| Missions pilot (4 balloons, 500 km disk, 100 km footprint, 8 sites, 6 h open in 12 h) | Do the fleet scores respond to control? | All `mission_pilot` defaults, "choices made for this pilot, not benchmark decisions" [F MISSIONS.md] [N] | Keep as provisional. **It cannot support "three tasks compared on 2022"**: no fleet transfer was submitted [F FLEET_TRANSFER.md] |
| Matched BLE vs ERA5 (324 patches each, shared 3.2 GP error, ERA5 from Jan, Apr and Jul 2019) | Is BLE's wind a worse training world? §2 | Reasoned in MATCHED.md | Keep for the supplement only if the exit rates are similar. 65% of BLE patches exit within 48 h. Training uses GP error and the test uses persistence |
| Local BLE pilot 981575 | none | — | Already excluded. Keep it out |

## Missing comparisons a sceptical RLC reviewer will expect (ranked)

1. A generator arm with **more windows than the real data** (the pre-registered matched-hours or 4× arm). Without it, the generator claim is untestable.
2. An **ERA5 scaling curve at equal seasonal coverage**: 1 year × 12 months against 13 years. `era5_train.json` already has the twelve 2019 windows. This separates amount from season and QBO.
3. A **GP fitted to ERA5 statistics, with matched predictability**: the pre-registered version.
4. The **pre-registered fidelity test** (shape contrast plus rank correlation), reported with its negative result.
5. **Train-versus-test gap** per source (own-source score), as agreed with the user.
6. **MPC with readings on the 2022 test** as a reference row (the Dec 13 plan item 7).
7. A **second learner** (PPO), since the benchmark claims to be method-agnostic.
8. A **second test year** or QBO-stratified reporting. 2022 is mostly one phase.
9. **σ sensitivity** at the measured tropical 5 m/s.

## Smallest set of arms per claim

- **Benchmark is useful:** the 2022 protocol, plus coast, MPC with readings, and QR-DQN on limited ERA5 and the
  archive. That shows the test separates training sources.
- **Which properties matter (§4):** planner coast, blind, measured and truth; levels ladder off and on; frames:6;
  the registered shape contrast. Learner levels 2/6/18 on 2022.
- **Generator (§5):** tuned vs original vs the ERA5 2021 yardstick, with the 2007–2019 range. Quality claims only.
- **Source comparison (§6), as designed:** limited, tuned and original answer only "tuned ≥ original" and "tuned vs
  limited at equal windows". The archive needs a 12-month single-year companion to mean anything about amount. GP
  as built adds nothing interpretable.

## Numbers that cannot be reproduced from repo files

- Ledger: GP 24-hour persistence error "8.31 vs 5.33 (2019) and 5.20 (2021) m/s". No script or output in the repo.
  `paper/generator/stats.json` reports a different metric (10.41 vs 6.37).
- Ledger QBO values (Jan −3.3, Apr +6.3, Jul +7.3; 2022 −5 to −13 and +5 to +8). They come from an external NOAA
  URL, with no saved copy or script.
- ρ = 0.9 pick: stratodiff `tools/cbottle_pick_rho.py`. No output in this repo.
- Generator statistics, sonde comparison and July resolution check: these need Unicorn records (`july.npz`, the
  pool), so only the saved JSON and CSV can be checked offline.
- "6,144 verified rows" and job-level checks in the ledger refer only to cluster files.
- `paper/sources/` tables are empty by design (pending). The method there says "fixed before any score was read",
  but `annual/README.md` admits its own interval method "was written after the scores existed".
