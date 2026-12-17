# Wind generator: Shaurya's checklist (2026-12-07, paper due Dec 21)

Goal: a fine-tuned cBottle that generates winds on the balloon's 18 levels, exported as wind records the gym env reads.
**You decide** = your call (my recommendation given). **You write** = you write the code, I review.

## Decisions (by Dec 9)

- [x] **D1. Years:** train 2007-2019 (after ERA5's 2000-2006 stratospheric cold bias), hold out 2021-2022
      (cBottle was pretrained on 1980-2017).
- [x] **D2. Grid:** nside 64 (about 1 degree), cBottle's own.
- [x] **D3. Time step:** 6 h frames, cBottle's own.
- [x] **D4. Levels:** ERA5 model levels 49-66 (18 levels).
- [x] **D5. QBO input: none** (decided Dec 7). The generator need not match any period's phase; a random phase per
      block is fine. Check that it still makes both east and west regimes, not a blurred average.
- [x] **D6. Old channels: train all 81** (cBottle's 45 + our 36), so the band agrees with the atmosphere below and
      cBottle does not forget. Needs cBottle's 45 fields from ERA5 too, made with its exact recipe.
- [x] **D7. Reveal frames sometimes in training,** so the same weights can do autoregression and InfiniteDiffusion
      tiling in time (compare the two later).

## Build

- [x] **1. Sample check:** the 1 h model (trained on 2020 only) copied 2020's QBO phase onto 2021 dates.
- [x] **2-3. Data (done Dec 8):** all 81 channels for 2007-2019 and 2021-2022, 6-hourly, nside 64, cBottle's
      recipe, from ARCO ERA5 (ECMWF's queue was too slow). `stratodiff/tools/era5_cbottle_fields.py`, 180 monthly
      files in `dean-compute-02:/scratch/sps252/era5_cbottle` (about 160 GB). Checked: cBottle's channels normalise
      to mean ~0, spread ~1 with its own stats.
- [ ] **4. Training script.** Start from `stratodiff/tools/cbottle_finetune_test.py`. **You walk through** `widen()`
      and the training loop and explain them back; train all 81 channels (D6) and add frame revealing (D7).
- [ ] **5. Full fine-tune** on Unicorn (about 10k steps, about 17 GPU-hours, estimated from the 1 h test).
- [ ] **6. Quality checks** against the held-out years: the poster's wind metrics plus a tropical row.
- [ ] **7. Export** generated weeks as balloon-sim `.npz` wind records (HEALPix -> lat/lon, 18 levels).
- [ ] **8. Speed (only if needed).** See PhysicsNeMo below.
- [ ] **9. Paper:** write the generator section and its figures.

## What PhysicsNeMo is

NVIDIA's open-source library for physics + machine-learning models (it used to be called Modulus). Per the meeting,
cBottle has a version inside it that runs faster. It changes speed, not results. It matters only if generating
enough training weeks for the transfer experiment is too slow; time our sampling first (step 1), then decide.
