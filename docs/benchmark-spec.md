# Balloon benchmark: spec for Shaurya and Rohan (updated 2026-12-07, after the Dec 4 meeting)

**Deliverable, Dec 21.** An RLC-style paper draft plus a public GitHub repo with a README. Send the draft to Yujin and
Vinamr for feedback a few days before (target Dec 17).

**Claim.** Agents and planners using our wind generator + balloon physics do better on held-out real ERA5 than those
using other simulators (BLE's winds, raw cBottle, a random GP) or a limited ERA5 archive.

**Rules from the meeting.**
- Less work with more insight beats more work with less insight.
- Start with controllers that need no training (coast, greedy, MPC); RL is costly, add it after.
- One lightweight, easily configured package that runs any wind source x task x controller.

**One contract between the two halves: the wind record.** balloon-sim's `.npz` (u, v as (time, level, lat, lon),
hours, altitude per level, the 18 band levels 49-66). The generator writes it; the environment reads it. Fix it by
Dec 9 and do not change it after.

---

## Rohan: the environment

Already done in balloongym v0.2 (branch `benchmark-plan`, `v2/balloongym/`, Dec 2): JAX and Gymnasium APIs,
station keeping in BLE's form, reach / max distance / waypoints with 4-balloon fleets sharing one belief, readings
and GP belief, MPC / PPO / QR-DQN ported, the ERA5 record format and builder, a Slurm pipeline.

Rohan's part from here (split agreed Dec 10):
1. **Fleet station keeping:** N balloons holding one point, sharing readings and one belief; shared vs private belief.
2. **Balloon physics matched to BLE:** power, battery and day-night cycle (balloongym is kinematic only now).

Shaurya takes the rest of the environment work (below), so the two of us touch different files: Rohan the
dynamics and station env, Shaurya the wind sources, records and evaluation.

## Shaurya: the wind generator

1. ~~Fine-tune cBottle-video~~ **done Dec 10:** all 81 channels (cBottle's 45 + u, v on levels 49-66), 20 h,
   12.5k steps; band denoising error down 6x, cBottle's own channels slightly worse (0.020 -> 0.033 at sigma 1).
2. ~~Data~~ **done Dec 8:** 2007-2019 train, 2021-2022 held out, from ARCO ERA5 with cBottle's recipe.
3. **Speed.** Try the PhysicsNeMo-wrapped cBottle for faster sampling.
4. **Quality checks** against held-out ERA5: the poster's wind metrics plus a tropical row (QBO phase).
5. **Export** generated weeks as wind records (the contract above).
6. **Stretch, not needed for the paper:** steerable generation ("generate a hurricane").

### Shaurya: runs and wind sources (taken over from Rohan, Dec 10)

7. **First runs on real ERA5** with balloongym (records, MPC, then RL).
8. **Wind sources** through balloongym's record format: our generator, BLE's winds, a random GP.
9. **Evaluation script** (held-out 2021-2022 launches, TWR50 with 95% intervals, 10+ seeds for RL) and the
   **speed number** against BLE.

## Both

- **Transfer experiment:** each wind source in, held-out ERA5 out, TWR50.
- **Writing:** each writes their own half.

## Timeline

| Dates | Rohan | Shaurya |
|---|---|---|
| Dec 7-9 | API, wind interface, record contract, balloon model | sample check, data download, start full fine-tune |
| Dec 10-13 | readings, coast/greedy/MPC, random GP source, multi-balloon | full fine-tune, quality checks, export |
| Dec 14-16 | transfer experiment (both); RL if time | transfer experiment (both) |
| Dec 17 | draft to Yujin and Vinamr | draft to Yujin and Vinamr |
| Dec 18-21 | revise, repo README | revise, figures |

## Still open

1. ~~Years~~ decided Dec 7: generator trains on 2007-2019, held-out test years 2021-2022.
2. **Region:** tropics only (BLE, Pasetsky) or also mid-latitudes.
