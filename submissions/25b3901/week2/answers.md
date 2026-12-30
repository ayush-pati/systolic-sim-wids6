# Week 2 — Written Answers

Ayush Pati (25B3901)

## (a) For a 32×32 array and K = 100, compute by hand the number of wasted PE-cycles from partial tiles. Does your simulator agree?

K = 100 needs ceil(100/32) = 4 k-tiles: 32 + 32 + 32 + 4. The last tile uses only 4 of 32 rows. I took M = 256 and N = 32 so there's one n-tile and only K is ragged. In the last tile, 128 PEs hold real weights and 1024 − 128 = 896 hold padding zeros.

- During the M = 256 steady streaming cycles: 896 × 256 = **229,376** wasted PE-cycles. That's the "partial tile" counter in my Stats, kept separate from fill/drain and load so nothing is counted twice. The simulator gives `edge_idle_pe_cycles = 229,376`, which is 16% of the run's PE-cycles. It matches.
- Counting the whole tile, as in "87.5% of the array idles for the entire tile": the tile lasts 32 (load) + 256 + 32 + 32 − 2 = 350 cycles, so 896 × 350 = 313,600. The extra 84,224 PE-cycles are already counted under fill/drain and load in my breakdown, which is why I don't add them here.

With N = 256 (the edge experiment) there are 8 such partial tiles, so 8 × 229,376 = 1,835,008. The simulator gives the same number.

## (b) Fixed budget of 1024 PEs, layer M = 4096, K = 64, N = 1024. Argue for 32×32, 16×64 or 64×16.

My choice is **64×16**.

| array | tiles | cycles (naive) | util | cycles (double-buffered) | total bytes |
|---|---:|---:|---:|---:|---:|
| 32×32 | 2 × 32 = 64 | 268,160 | 97.8% | 266,144 | 58.8 MB |
| 16×64 | 4 × 16 = 64 | 268,160 | 97.8% | 267,152 | 121.7 MB |
| 64×16 | 1 × 64 = 64 | 271,232 | 96.7% | 267,200 | **33.6 MB** |

On cycles it's basically a tie. All three need 64 tiles with no partial tiles, and M = 4096 makes every tile about 98% streaming. 64×16 is 1.1% slower naive because it pays a 64-cycle load each tile, and with double-buffering it's within 0.4% of 32×32.

The difference is memory traffic. With R = 64 = K the whole reduction fits in one k-tile, so every output is finished in one pass and there's **zero accumulator read-back**. 32×32 has to read back 16.8 MB of INT32 partial sums and 16×64 has to read back 50 MB. 64×16 moves 1.7× fewer bytes than 32×32 and 3.6× fewer than 16×64. Its ifmap traffic is higher (16.8 MB, because each A row is re-sent for all 64 n-tiles), but that's INT8, while the traffic it saves is INT32. The same cycles with half the SRAM traffic means less energy, and less risk of being memory-bound, which is what the TPU paper's roofline section is about.

The case against: 64×16 only wins because K = 64 exactly matches R. A layer with K = 65 would need 2 k-tiles with one row used in the second, and 16 columns means 4× more n-tiles on wide layers. So it's the right shape for this layer, not for every layer.

## (c) Double-buffering weights removes the load stall. What does it cost in hardware, and when is that cost not worth paying?

**Cost:** every PE needs a second weight register plus a mux to swap between them: 1024 × 8 bits of extra flops for 32×32, which is 64 KB for a 256×256 array. You also need a separate weight-shift path that runs while the array computes. And weight memory has to deliver the next tile *during* the current one, so you need enough bandwidth for weights and activations at the same time, plus the area and power for all those extra flops.

**When it's not worth it:** the saving is exactly (tiles − 1) × R cycles, independent of M. In my weight-load experiment (256 tiles, K = N = 512) it saves 31% of cycles at M = 8 but only 2.9% at M = 1024, because the R = 32 load is small next to the 1086-cycle stream. So it isn't worth it when M is large (big batches or big feature maps), when there are only one or a few tiles (one tile saves nothing), or when area is tight, since the same flops could become more PEs. It's worth it for small-M, many-tile work like batch-1 inference, but even there my M = 8 run only goes from 7.8% to 11.4% utilization because fill/drain is the real bottleneck.
