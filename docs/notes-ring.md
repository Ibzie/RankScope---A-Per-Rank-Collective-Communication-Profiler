# Ring all-reduce, by hand — measured

Source: `labs/02_ring_allreduce.py`, 2026-12-19, RTX 4060, N=4 logical ranks.
Kernels: `src/rankscope/kernels/ring.cu`.

## The schedule

The buffer (size S) is split into N chunks. Rank r starts holding chunk r.

**Reduce-scatter**, N−1 steps. At step k:

- rank r sends chunk `(r-k) mod N` to rank r+1
- rank r receives chunk `(r-k-1) mod N` from rank r-1 and **adds** it

After N−1 steps rank r holds the fully reduced chunk `(r+1) mod N`.

**All-gather**, N−1 steps. At step k:

- rank r sends chunk `(r+1-k) mod N` to rank r+1
- rank r receives chunk `(r-k) mod N` from rank r-1

After N−1 steps every rank holds every reduced chunk. Total: 2(N−1) steps.

## Layout on one GPU

`buf[r, c, i]`, shape `[N, N, C]`: r holds the copy, c is the chunk, i the
element. A "send to rank r+1" is a kernel that reads the peer's slice of the
same allocation; there is no copy on the wire.

## Three implementations of the same schedule

| | launches (N=4) | what it is |
|---|---|---|
| `sliced_ring` (Python loop) | 24 = 2N(N−1) | one kernel per hop per rank — the readable version |
| `ring_allreduce_coop` | 1 | the **same schedule** fused into one persistent cooperative launch. Blocks = logical ranks; `grid.sync()` is the "wait for peers" that a network would give you |
| `direct_allreduce` | 1 | one kernel reads all N copies and writes the sum to each — the "what if there were no ring" baseline |

Correctness: all three reproduce the exact sum (bit-for-bit, on a 1 MiB
per-rank buffer with integer-valued inputs).

## Cost (median of 15 per run, three warmed runs; GPU clock first boosted)

| per-rank S | sliced (ms) | coop (ms) | direct (ms) |
|---|---|---|---|
| 64 KiB | 0.155 | 0.015 | 0.010 |
| 256 KiB | 0.155 | 0.016 | 0.009 |
| 1 MiB | 0.155 | 0.025 | 0.012 |
| 4 MiB | 0.155 | 0.078 | 0.039 |
| 16 MiB | 0.935 | 0.950 | 0.550 |

> The first run of this lab was 3× slower than every later one: the GPU had
> been idle and started at **210 MHz**; by the time it boosted to 2550 MHz the
> numbers changed completely. The lab now warms the clock for 1.5 s before
> timing. A benchmark whose result depends on the previous GPU activity is not
> a benchmark.

## What the numbers mean

### The step structure has a price: ~6 µs per launch

Sliced is **flat at ~0.155 ms** from 64 KiB to 4 MiB: 24 launches × ~6.5 µs,
and the data movement is free at those sizes. Coop does the same 12 data
passes in 0.015 ms at 64 KiB, so the difference (0.140 ms over 23 extra
launches) is **~6 µs per launch**.

The older version of this lab capped the cooperative grid at 64 blocks and got
0.08 ms at 256 KiB; raising it to the full occupancy (36 slices × 4 ranks = 144
blocks) made coop 5× faster and it now stays ahead of sliced until ~16 MiB.
Occupancy matters even for a persistent kernel.

At 16 MiB both ring versions are ~0.94 ms: the data movement finally dominates
the launch cost. `direct` is 0.55 ms.

### A ring is a network optimization, not a memory-traffic optimization

Bytes **on the wire** per rank: `2(N−1)/N × S`. At S = 16 MiB, N = 4 that is
24 MiB each; gather-to-root-and-broadcast puts 96 MiB through the root, while
every other rank sends only 16 MiB. Total across all ranks is the same
(96 MiB). The ring's win is **balance**: a collective runs at the speed of its
busiest member.

Bytes **touched in memory** on one GPU, though:

- ring: 5(N−1)S  (reduce-scatter 3C per hop: read src, read dst, write dst;
  all-gather 2C per hop)
- direct: 2NS  (read N copies, write N copies once)

At N=4 the ring touches 1.9× more device memory than direct. That is why
`direct` wins on a single GPU, and it is the mirror image of why the ring wins
on a real network: there a hop is one message, not a memory pass.

This is the most important caveat of the whole lab: **single-GPU timing cannot
tell you which algorithm NCCL should choose.** It can only tell you what the
step structure costs.

### Where this leaves us for the profiler

- The schedule and the algebra are validated, so the "what is a collective"
  question is settled.
- The `coop` kernel is a useful template for reading NCCL's own algorithm
  descriptions: "ring, N channels" is exactly the same picture.
- The profiler's unit of observation stays the whole collective; the inner
  steps remain opaque until the flight recorder (Step 4).
