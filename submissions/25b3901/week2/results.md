# Week 2 — Results

Ayush Pati (25B3901)

All numbers come from `experiments.py` (closed-form `run_gemm()`, naive weight load unless stated). The full table is in `results/week2_results.csv`. The closed form is checked against the cycle-accurate path (`run_gemm_accurate()`, stepping every PE every cycle) on ragged GEMMs, with and without double-buffering. The two agree exactly, and all 76 tests and the golden cycle counts pass.

**Utilization** = useful MACs / (R × C × total cycles), measured per run, not per tile. Idle PE-cycles are split into three causes that add up exactly:

| cause | PE-cycles per tile |
|---|---|
| weight load | R·C·L (L = R, or 0 for a double-buffered tile after the first) |
| fill/drain | R·C·(M + R + C − 2 − M) = R·C·(R + C − 2) |
| partial tile | (R·C − r_valid·c_valid)·M, the padded PEs during the M steady cycles |

## Experiment table (32×32 array unless stated)

| Experiment | Config | Tiles | Total cycles | Util | Useful | Fill/drain | Weight load | Partial tile |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Square | M=K=N=32 | 1 | 126 | 25.4% | 25.4 | 49.2 | 25.4 | 0 |
| Square | 64 | 4 | 632 | 40.5% | 40.5 | 39.2 | 20.3 | 0 |
| Square | 128 | 16 | 3,552 | 57.7% | 57.7 | 27.9 | 14.4 | 0 |
| Square | 256 | 64 | 22,400 | 73.1% | 73.1 | 17.7 | 9.1 | 0 |
| Square | 512 | 256 | 155,136 | 84.5% | 84.5 | 10.2 | 5.3 | 0 |
| Square | 1024 | 1024 | 1,144,832 | 91.6% | 91.6 | 5.5 | 2.9 | 0 |
| Edge | M=N=256, K=32 | 8 | 2,800 | 73.1% | 73.1 | 17.7 | 9.1 | 0 |
| Edge | K=33 | 16 | 5,600 | **37.7%** | 37.7 | 17.7 | 9.1 | 35.4 |
| Edge | K=64 | 16 | 5,600 | 73.1% | 73.1 | 17.7 | 9.1 | 0 |
| Edge | K=65 | 24 | 8,400 | 49.5% | 49.5 | 17.7 | 9.1 | 23.6 |
| Edge | K=96 | 24 | 8,400 | 73.1% | 73.1 | 17.7 | 9.1 | 0 |
| Edge | K=100 | 32 | 11,200 | 57.1% | 57.1 | 17.7 | 9.1 | 16.0 |
| Edge | K=128 | 32 | 11,200 | 73.1% | 73.1 | 17.7 | 9.1 | 0 |
| Skinny | M=N=1024, K=8 | 32 | 35,776 | 22.9% | 22.9 | 5.5 | 2.9 | 68.7 |
| Skinny | K=16 | 32 | 35,776 | 45.8% | 45.8 | 5.5 | 2.9 | 45.8 |
| Skinny | K=32 | 32 | 35,776 | 91.6% | 91.6 | 5.5 | 2.9 | 0 |
| Array size | 8×8, 256³ | 1024 | 284,672 | 92.1% | 92.1 | 5.0 | 2.9 | 0 |
| Array size | 16×16 | 256 | 77,312 | 84.8% | 84.8 | 9.9 | 5.3 | 0 |
| Array size | 32×32 | 64 | 22,400 | 73.1% | 73.1 | 17.7 | 9.1 | 0 |
| Array size | 64×64 | 16 | 7,136 | 57.4% | 57.4 | 28.3 | 14.3 | 0 |
| Weight load | M=8, K=N=512, naive | 256 | 26,112 | 7.8% | 7.8 | 60.8 | 31.4 | 0 |
| Weight load | M=8, double-buffered | 256 | 17,952 | 11.4% | 11.4 | 88.4 | 0.2 | 0 |
| Weight load | M=64, naive | 256 | 40,448 | 40.5% | 40.5 | 39.2 | 20.3 | 0 |
| Weight load | M=64, double-buffered | 256 | 32,288 | 50.7% | 50.7 | 49.2 | 0.1 | 0 |
| Weight load | M=1024, naive | 256 | 286,208 | 91.6% | 91.6 | 5.5 | 2.9 | 0 |
| Weight load | M=1024, double-buffered | 256 | 278,048 | 94.3% | 94.3 | 5.7 | 0.0 | 0 |

(The last four columns are percentages of all PE-cycles.)

## Plots

![Square GEMMs](plots/square_utilization.png)

**Square GEMMs.** Every tile pays R + C − 2 = 62 fill/drain cycles plus R = 32 load cycles on top of M useful streaming cycles, so per-tile efficiency is M / (M + 94). Here M = K = N, so the overhead shrinks as the matrices grow: 25% at 32³, 92% at 1024³, and it keeps climbing towards 100%. With no partial tiles, fill/drain is always the biggest loss and weight load is about half of it, since 32/62 ≈ 0.52.

![Edge sawtooth](plots/edge_sawtooth.png)

**Edge effects.** Going from K = 32 to K = 33 doubles the tiles (8 → 16) and the cycles (2,800 → 5,600) for 3% more MACs, so utilization halves from 73% to 38%. The second k-tile uses 1 row out of 32. The tooth shrinks as K grows (38% at 33, 50% at 65, 55% at 97, 59% at 129) because one partial tile is a smaller share of the total. Utilization is back at 73% at every multiple of 32. Fill/drain and load stay fixed at 17.7% and 9.1% across the whole sweep. Only the partial-tile share moves, which shows the sawtooth is purely edge waste.

![Array size](plots/array_size.png)

**Array size (256³).** Bigger arrays finish sooner: 64×64 takes 7,136 cycles against 284,672 for 8×8, which is 40× faster with 64× the PEs. But utilization falls from 92% to 57%, because per-tile overhead (R + C − 2 fill/drain + R load) grows with the array while M = 256 stays the same. Per PE, bigger is worse; a 256×256 TPU-sized array would spend 510 cycles of fill/drain on every 256-row tile. So larger is better only if you care about latency and not about the silicon you paid for.

![Weight load](plots/weight_load.png)

**Weight load.** Double-buffering saves exactly (tiles − 1) × R = 255 × 32 = 8,160 cycles whatever M is. At M = 8 that's 31% of the run (26,112 → 17,952 cycles), at M = 64 it's 20%, and at M = 1024 only 2.9%. Once the load is hidden, fill/drain is almost all of what's left (88% of PE-cycles at M = 8), so double-buffering can't rescue small-M workloads.

## Takeaways

1. Big arrays are only efficient on big problems. Each tile costs M + 2R + C − 2 cycles (naive), and you get high utilization only when M dominates R + C.
2. Layer dimensions should be multiples of the array size. One extra row of K cost 35 points of utilization.
3. Small K (skinny GEMMs) leaves most array rows multiplying padding zeros: at K = 8 only 8 of 32 rows do any work, so 69% of PE-cycles are lost to the partial tile. Fill/drain is amortised fine here (5.5%) because M = 1024.

## Limitations

- im2col's input duplication (about 9× for 3×3 stride 1) isn't modelled; `im2col()` returns GEMM dimensions only.
- SRAM bandwidth is assumed unlimited. In particular, the double-buffered load assumes the next tile's weights can be fetched while the current tile streams.
- Tiles never overlap, so one tile's drain doesn't overlap the next tile's fill. That's the course contract, but real arrays do overlap them, so fill/drain loss here is an upper bound.
