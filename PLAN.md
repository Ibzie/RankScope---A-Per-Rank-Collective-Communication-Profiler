# RankScope — Implementation Plan

**A per-rank collective communication profiler.**
Live document. The original (uncorrected) design document is archived at
[`docs/nccl-profiler-design-doc.md`](docs/nccl-profiler-design-doc.md); this file
supersedes it.

Last updated: 2026-12-19 · Status: Step 1 done; Step 0.5 paused (adapter)

---

## 1. What this is

Distributed training is a sequence of collectives (all-reduce, all-gather,
reduce-scatter). A collective is a barrier: no rank proceeds until every rank
contributes. So the cluster runs at the speed of its slowest link at every step,
and two failure modes cost real money:

- **Stragglers** — one rank is persistently slow (degraded NIC, thermal
  throttling, bad cable, bad route). Everything waits on it, forever, and no
  standard dashboard points at it.
- **Jitter** — no rank is consistently slow, but some rank is randomly slow
  (OS noise, checkpoint writes, dataloader hiccups). Invisible per event,
  enormous in aggregate.

GPU utilisation dashboards actively mislead here: a GPU blocked in an
all-reduce still reports as "busy".

The tool answers three questions:

1. **Which** rank slowed down this collective?
2. **Why class** of problem — arrived late (compute/CPU-slow) or arrived on time
   and exited late (network-slow)?
3. **Persistent or transient**, and is it topologically clustered (same node,
   same switch)?

The second question falls out of two timestamps and is already more attribution
than most clusters have.

## 2. Hardware and the constraint that shapes everything

| | |
|---|---|
| Desktop GPU | 1× RTX 4060, 8 GB, `sm_89`, ~272 GB/s |
| Laptop GPU | 1× RTX 4060, CachyOS (same as desktop) |
| Desktop board | MSI B550M-A PRO, 12 cores, 31 GB RAM |
| Desktop NIC | RTL8111 (`r8169`), gigabit-capable; negotiated 100 Mb/s only because the router advertises 10/100 |
| Inter-node link | Direct Ethernet cable, USB RJ45 adapter + laptop port, 1 GbE |
| Inter-node data path | **soft-RoCE (`rdma_rxe`)** — NCCL has no TCP data transport |
| Kernel | 7.3.5-2-cachyos (`rdma_rxe.ko` present, not loaded) |
| Python | 3.12 via `uv` (system 3.14 is too new for torch) |
| torch | 2.14.1+cu130, pinned in `uv.lock`, identical on both nodes |

**The hard constraint:** NCCL needs one *distinct device* per rank. Two ranks
on `cuda:0` abort with `Duplicate GPU detected`. This machine has one GPU, so
any real collective needs the second machine. That is why the plan is
*CUDA-first but single-rank-first*: everything about timing can be learned and
validated on one GPU, and the multi-rank layer is added when the cable exists.

**The corollary that matters for a profiler:** the transport's *mean* latency is
irrelevant; its *variance* is everything. A 10–40 ms injected straggler against
a wired p99 of 0.4 ms is a 20–100× signal-to-noise ratio. Against WiFi's
20–100 ms p99 the noise *is* the signal, and the tool would produce convincing
false stragglers. Slow and boring beats fast and noisy. Never profile a
collective over WiFi.

## 3. Corrections to the original design document

These are the substantive errors in the archived doc. They are listed first
because they determine the architecture.

1. **`perf_counter_ns()` around `dist.all_reduce()` measures nothing.** With CUDA
   tensors the call returns at *enqueue*. You are timing Python and driver
   overhead, typically microseconds, for a collective that took milliseconds.
2. **`work.wait()` conflates.** It blocks until everything queued on the stream
   drains, so it silently attributes other kernels' runtime to your collective.
   It measures "when the host noticed", not "when the collective ran".
3. **A Python hook cannot see DDP.** DDP's reducer calls
   `ProcessGroupNCCL::allreduce` in C++, so monkey-patching the Python method
   intercepts nothing. For real training scripts the data source must be Kineto
   or the NCCL flight recorder. The hand-written hook is for collectives *we*
   call, which is exactly what the labs need.
4. **CUDA event timestamps are per-device clocks.** They are not comparable
   across GPUs, and `cudaEventElapsedTime` is only valid within one device.
   Cross-rank skew therefore has to come from host `CLOCK_MONOTONIC`, which *is*
   machine-wide and therefore directly comparable across processes on one node.
   The reconciliation is: event durations per rank, host clocks for cross-rank
   skew, and back-projection
   `t_start ≈ t_end_observed − gpu_duration`.
5. **NCCL has no TCP data path.** `NCCL_SOCKET_IFNAME` selects the bootstrap
   interface only. Inter-node bulk data requires a `NET` transport
   (ibverbs: InfiniBand, RoCE, EFA). Without an RDMA device, a 2-node job prints
   `NET/IB : No device found` and then hangs. Soft-RoCE `rxe` provides an
   ibverbs device over ordinary UDP.

## 4. Principles

1. **Collect at the source, judge at the centre.** Ranks timestamp and buffer;
   all attribution logic runs where every rank's data is visible.
2. **Nothing on the hot path but an append.** No formatting, no logging, no
   locks, no I/O. Flush from a background thread.
3. **Measure the instrument.** Every layer of the profiler gets benchmarked
   against a no-profiler baseline, and the number goes in the README.
4. **Never conflate two clocks.** Every timestamp in a record is labelled with
   what it actually measures and which clock domain it lives in.
5. **One experiment per question.** If a measurement can fail for two reasons,
   split it.

## 5. Steps

| Step | Content | Needs hardware | Status |
|---|---|---|---|
| 0 | Env, GPU ground truth, two-ranks-one-GPU spike | desktop only | **done** |
| 0.5 | Two-node bring-up ladder | cable + adapter | **paused** — adapter never reports carrier (see §8) |
| 1 | What is a timestamp (stream truth lab) | desktop only | **done** |
| 2 | Ring all-reduce, hand-written in CUDA | desktop only | **done** |
| 3 | Profiler core + synthetic multi-rank replay | desktop only | todo |
| 4 | Two-node NCCL, straggler hunt, clock offsets | both nodes | todo |

### Step 0 — Ground truth

Establish the facts the rest of the project is built on, and prove the
constraint rather than assuming it.

*Deliverable:* `labs/00_hello_gpu.py`, which reports

- torch / CUDA / **bundled NCCL** versions (the NCCL version decides every
  algorithm choice later, so it belongs in the record)
- device name, compute capability, SM count, L2 size, memory
- **measured** device-to-device copy bandwidth — our own roofline, not a spec
  sheet
- a `world_size=1` all-reduce baseline across sizes, event-timed: the
  degenerate case everything else is compared against
- the two-ranks-one-GPU spike, in a subprocess, expected to die with
  `Duplicate GPU detected`

*Done when:* the lab runs clean and the spike fails for the *expected* reason.

#### Step 0 findings (measured 2026-11-24)

Software: torch 2.14.1+cu130, CUDA 13.0, **NCCL 2.30.7**, Python 3.12.13,
CPU governor already `performance`.

| Measurement | Result |
|---|---|
| `copy_` 256 MiB, read+write | **214.9 GB/s** (spec sheet says ~272) |
| `all_reduce` world\_size=1, 4 KiB | 32.8 µs |
| `all_reduce` world\_size=1, 64 MiB | 31.7 µs |

The second number is the important one. A real all-reduce would need ~620 µs
just to read and write that buffer at the 215 GB/s measured above, so 31.7 µs is
**~20× faster than physically possible**: PyTorch *elides* single-rank
collectives entirely, and this measures the Python call and nothing else.
Consequence: **there is no usable `world_size=1` baseline.** Every baseline has
to come from a real second rank. The 31 µs is still useful — it is the
per-collective overhead budget our instrumentation must not exceed.

**Two ranks on one GPU works** — NCCL 2.30 added it, gated behind
`NCCL_MULTI_RANK_GPU_ENABLE=1`. Without the flag it refuses with a clear
message; with it, 2 and 4 ranks both initialize on `cuda:0` and produce
**correct** results. Transport is `P2P/CUMEM` (peer memory exported via CUDA IPC).

| world | 4 KiB | 1 MiB | 16 MiB | bus BW at 16 MiB |
|---|---|---|---|---|
| 2 | 4.64 ms | 14.2 ms | 14.1 ms | 1.19 GB/s |
| 4 | 27.6 ms | 83.5 ms | 83.8 ms | 0.30 GB/s |

That is the whole story of this feature: functionally correct, brutally slow.
Roughly 4.6 ms of *fixed* cost per collective at 2 ranks (verified with batched
and per-op timing alike), and 100× less bandwidth than a plain `copy_`. The
likely cause is context switching: the ranks are separate CUDA contexts on one
device, so their kernels cannot co-run and each collective pays a switch. Each
rank also reserves ~1.3 GiB, capping this at ~5 ranks on a 7.7 GiB card.

**How to use it, and how not to.** It is a *functional* harness: real NCCL, real
`seq` numbers, real multi-rank structure, enough to build and debug the profiler
end to end without the cable. It is **not** representative: 4.6 ms floors, no
ring over NVLink, no `NET` transport, no cross-machine clocks. Absolute latency
numbers from it mean nothing, and a deprecation warning belongs in any note that
quotes them.

**Priority, stated plainly.** The two-node link is the target environment. A
profiler for network collectives needs a network; with a context switch as the
transport, arrival and exit skew would be measuring the harness rather than
anything a cluster would show — repeatable-looking structure that is not a
signal. The single-GPU harness exists only so that profiler plumbing which does
not depend on latency (record schema, sink, parquet, skew arithmetic) can be
written before the cable arrives, and every latency number from it is throwaway.
The 8 GiB card settles it independently: each rank reserves ~1.3 GiB, so 4 ranks
leave under 400 MiB per replica for any actual workload.

Possible fix worth one experiment later: **MPS**, which puts all ranks in one
shared context so kernels can co-run. It requires the CUDA toolkit, which we
need for `nvcc` in Step 2 anyway, so it costs nothing extra to try.

### Step 0.5 — Two-node bring-up

Not on the critical path any more: the single-GPU multi-rank harness above is
enough to build and debug Steps 1–3. This step is what makes the measurements
*representative* — real `NET` transport, real two-machine clock skew, real
network stragglers.

Five rungs, each isolating exactly one failure mode. Do not skip a rung to save
time; the whole point is that a failure tells you *where* you are.

| Rung | Command | Proves |
|---|---|---|
| 0 | `lsusb -t`, `ethtool -i`, `ethtool \| grep Speed`, `iperf3` | adapter and link are sane |
| 0b | `ping -c 20000 -i 0.005` | **noise floor** — min/avg/max/mdev, count > 1 ms |
| 1 | `ping -M do -s 8972` | IP + jumbo frames, no RDMA involved |
| 2 | `rdma link show`, `ibv_devinfo -v` | rxe attached, GID table readable |
| 3 | `qperf 10.10.10.2 rc_bw` | **libibverbs** path works |
| 4 | 2-rank NCCL `all_reduce`, 1 MB | NCCL's `NET` transport works over rxe |

Rung 3 is the one people skip and regret: it exercises RoCE without PyTorch or
NCCL in the picture, so a rung-4 failure is unambiguously an NCCL config
problem.

*Done when:* rung 4 completes and the rung 0b distribution is recorded in
`docs/notes-link.md`. Those numbers become the detector's noise floor.

### Step 1 — What is a timestamp

The intellectual core of the whole tool, done before any profiler exists.

Five experiments in `labs/01_stream_truth.py`:

1. Time a kernel from the host → wrong by the launch latency.
2. Time it with CUDA events → correct.
3. Enqueue 8 kernels back to back → host returns in µs, GPU takes ms. *This is
   the firehose.*
4. Preload a 20 ms dummy kernel, then time the next kernel from the host → it
   looks instant. Events show the truth. **This is exactly what a straggler
   looks like.**
5. Poll `event.query()` instead of `synchronize()` → measure the polling
   latency, and learn why syncing on the hot path is unacceptable.

*Deliverable:* the lab plus `docs/notes-timestamps.md`, which becomes the
specification for the record format.

*Done when:* each experiment's number is explained in the note, and we can state
in one sentence what `t_enqueue`, `t_start` and `t_end` each measure.

**Done 2026-12-19.** Results and the consequences for the record format are in
[`docs/notes-timestamps.md`](docs/notes-timestamps.md). The headline numbers:

| | |
|---|---|
| host call returns vs event elapsed, 20 ms kernel | 6.6 µs vs 19.944 ms (~3,000×) |
| event-pair floor, back-to-back on an idle stream | 6.1 µs |
| 8 × 5 ms kernels: host enqueue vs GPU execution | 37.5 µs vs 39.9 ms (~1,000×) |
| 1 MiB copy on time vs after a 20 ms preload | duration 13 µs vs 7 µs; arrival 0.005 ms vs 19.956 ms |
| `event.record()` / `event.query()` host cost | 5.7 µs / 0.22 µs |

The record gets four timestamps, not two: `t_enqueue_host_ns`,
`gpu_duration_ns`, `t_end_obs_host_ns`, and
`t_start_host_ns = t_end_obs_host_ns − gpu_duration_ns`. Two `record()` calls
cost ~11 µs of host time per collective, against the ~31 µs the Python call
itself costs (Step 0).

### Step 2 — Ring all-reduce, hand-written

You cannot profile an algorithm you cannot implement.

- `reduce_scatter_hop` and `all_gather_hop` kernels in one `.cu` file, compiled
  via `torch.utils.cpp_extension.load_inline`. Vectorised `float4` loads,
  grid-stride loops, ~80 lines total.
- A Python driver that loops the `2(N−1)` steps, with `N` **logical** ranks
  mapped onto slices of one buffer, and "send to rank r+1" implemented as a
  kernel hop. It prints the schedule as ASCII *before* it runs.
- Validation against `torch.sum` — the algorithm is proven correct, not merely
  plausible.
- Byte accounting: ring moves `2S(N−1)/N` per rank; gather-to-root-and-broadcast
  moves `2S(N−1)` through the root. That ratio is why rings exist.
- The punchline: on one GPU the ring is **slower** than a single fused kernel,
  because you pay `2(N−1)` kernel launches to teach a lesson. That is precisely
  why NCCL ships persistent cooperative kernels.
- *Stretch:* the same schedule as one cooperative kernel, blocks = ranks,
  `grid.sync()` = the network.

*Done when:* the ring output matches `torch.sum` and the exploit/inefficiency
crossover is measured, not asserted.

**Done 2026-12-19.** Findings in [`docs/notes-ring.md`](docs/notes-ring.md);
kernels in `src/rankscope/kernels/ring.cu`, driver in
`labs/02_ring_allreduce.py`. All three implementations reproduce the exact sum
(N = 4 logical ranks, 1 MiB per rank, integer-valued inputs).

| per-rank S | sliced, 24 launches | coop, 1 launch | direct, 1 launch |
|---|---|---|---|
| 64 KiB | 0.155 ms | 0.015 ms | 0.010 ms |
| 1 MiB | 0.155 ms | 0.025 ms | 0.012 ms |
| 16 MiB | 0.935 ms | 0.950 ms | 0.550 ms |

- Launch structure costs **~6 µs per extra launch** (64 KiB: 140 µs over 23
  launches). Sliced is flat at 0.155 ms from 64 KiB to 4 MiB — its 24 launches
  are the whole cost at those sizes. The cooperative ring is the NCCL
  persistent-kernel idea in one file: same schedule, blocks = ranks,
  `grid.sync()` = the network.
- Cooperative launch needs full occupancy: at 64 blocks (16 slices × 4 ranks) it
  was 5× slower than at 144 blocks (36 slices). Grid size is not a detail.
- **Clock warm-up matters.** The first benchmark run started at 210 MHz and was
  3× slower than every later run at 2550 MHz. The lab now warms the GPU for
  1.5 s before timing. Any benchmark number taken on a cold GPU is fiction.
- Ring bytes on the wire per rank = `2(N−1)/N · S`; gather-to-root puts
  `2(N−1)·S` through the root. The ring's win is **balance** — the total is the
  same.
- On one GPU the ring touches **more memory** than `direct` (`5(N−1)S` vs `2NS`
  for N=4), which is why `direct` wins locally. A ring is a *network*
  optimization; single-GPU timing cannot tell you which algorithm NCCL should
  pick.
- Kernels are grid-stride `float` loops. `float4` vectorisation was left out —
  it would move the bandwidth numbers, not the conclusion.

### Step 3 — Profiler core

- Event pool (preallocated, reused) → `BufferedSink` (deque + background
  flusher) → `CollectiveRecord` → parquet.
- Back-projected host start, per the reconciliation in §3.4.
- Arrival skew and exit skew; "last arriver in X% of collectives" summary.
- Detector thresholds derived from the measured noise floor, not guessed.
- Developed against replayed synthetic multi-rank traces, *and* against live
  2-rank / 4-rank runs on the single-GPU harness, which gives real NCCL traffic
  with fake latencies. Synthetic traces give controlled ground truth.

*Done when:* synthetic traces containing a known straggler are flagged
correctly, and a synthetic jitter trace is *not* flagged as a straggler.

### Step 4 — Two-node straggler hunt

- Hook real collectives; inject stragglers **GPU-side** by launching a long
  kernel on one rank's stream before the collective. That produces real arrival
  skew; `time.sleep` produces a different, weaker phenomenon.
- NTP-style clock-offset estimation between the two hosts, validated against a
  known injected delay.
- Live heatmap: rank × collective index, coloured by duration or exit skew.

*Done when:* a planted straggler appears as a hot row within seconds, and the
summary names it.

## 6. Decisions log

| Date | Decision | Rationale |
|---|---|---|
| 2026-11-24 | No gloo/CPU phase | CUDA async semantics are the subject; gloo would teach the wrong thing |
| 2026-11-24 | CUDA events for durations, host clocks for cross-rank | Event clocks are per-device; `CLOCK_MONOTONIC` is machine-wide |
| 2026-11-24 | soft-RoCE over direct Ethernet | NCCL has no TCP data path; WiFi variance exceeds the signal |
| 2026-11-24 | USB adapter, not PCIe | Portable between the two machines; also lets us choose which end of the link is the fast one |
| 2026-11-24 | torch 2.14.1 pinned via `uv.lock` | Mismatched NCCL versions across nodes hang silently |
| 2026-11-24 | Buffers 4–32 KB on 100 Mb/s, 32–512 KB on 1 GbE | Keeps us in the latency-bound regime where skew dominates |
| 2026-11-24 | Single-GPU multi-rank is a functional harness only | Real NCCL and correct, but 4.6 ms fixed cost per collective via P2P/CUMEM; never quote its absolute latencies |
| 2026-11-24 | No `world_size=1` baseline | PyTorch elides it, so the numbers are Python overhead, not NCCL |
| 2026-11-24 | Every collective-timing lab times a *batch* | Per-op timing forces a stream drain per iteration, which measures our synchronisation instead of NCCL |
| 2026-12-19 | Ring all-reduce written three ways: per-hop, cooperative, direct | Per-hop is readable; cooperative is NCCL's persistent-kernel shape; direct is the single-GPU upper bound and shows where ring is *not* the right answer |
| 2026-12-19 | Kernels compiled with `torch.utils.cpp_extension.load`, `CUDA_HOME` auto-detected at `/opt/cuda` | Arch keeps the toolkit off `PATH`; the loader should not require an env var from the caller |

## 7. Glossary

- **Collective** — an operation all ranks participate in. `all_reduce` sums
  every rank's buffer and gives the result to everyone.
- **Rank / world size** — a participant's index and the number of participants.
- **Ring all-reduce** — split the buffer into `N` chunks; `N−1` steps of
  reduce-scatter (each rank accumulates one chunk as it circulates), then `N−1`
  steps of all-gather (each reduced chunk circulates back). Cost per rank is
  `2S(N−1)/N`, i.e. roughly independent of `N` — no hot spot.
- **Tree** — a reduction tree, then a broadcast. Fewer sequential hops than a
  ring for small messages; NCCL picks between the two by message size.
- **Bucket** — DDP coalesces many small gradients into one large collective to
  amortise latency. Bucket boundaries determine what a "collective" even is,
  which is why cross-rank matching is hard.
- **Transport** — NCCL's data movers: `P2P` (NVLink/PCIe), `SHM` (same node),
  `NET` (ibverbs: IB/RoCE/EFA).
- **RoCE / rxe** — RDMA over Converged Ethernet; `rxe` is the in-kernel
  *software* implementation, which gives you a RoCE device on any netdev.
- **GID** — the address an RDMA device uses. Wrong GID index = silent hang.
- **Flight recorder** — NCCL's in-memory ring buffer of recent collective
  events per process, with algorithm and channel metadata. Phase 2 data source.
- **Arrival skew vs exit skew** — late to start vs late to finish. The first is
  compute-slow, the second is network-slow.

## 8. Risks and open questions

- **The two-node link is paused (2026-12-19).** The USB adapter purchased
  (`0fe6:9900`, CoreChips "USB 10/100 LAN") enumerates and binds `cdc_ether`,
  but never reports carrier. The laptop's `eno1` sees `LOWER_UP` so the PHY is
  almost certainly fine; the driver only learns link state from a
  `NETWORK_CONNECTION` notification and none arrives. Toggling the interface,
  replugging the cable, and forcing `/sys/class/net/<if>/carrier` did not fix
  it. Next route: an adapter with a known-good in-kernel driver (Realtek
  `r8152`/`r8153` or ASIX `ax88179_178a`). Nothing in Steps 2–3 depends on it.
- **Adapter quality.** Cheap USB NICs sometimes log `rx/tx timeout` and reset.
  A link flap looks exactly like jitter in our data. Mitigation: rung 0 and 0b,
  and treat resets as a known artifact in the notes rather than a finding.
- **Autosuspend** is currently `auto` on this box and must be forced off for the
  adapter, or it will inject multi-millisecond stalls.
- **Clock skew across the two hosts** is real, not theoretical. NTP on a LAN is
  ~1–5 ms, which is the same order as the signal. Needs the ping-based offset
  estimator in Step 4 before any cross-node skew number is trusted.
- **`rxe` is software RDMA**, so CPU cost is real and single-queue. Fine at
  1 GbE; it would not be fine at 100 GbE.
- **Two measurement environments that must never be mixed.** The single-GPU
  harness (4.6 ms floor) and the two-node link (sub-ms) differ by 4 orders of
  magnitude. Any trace must record which one produced it, or a "regression" in
  the dashboard will be a change of harness.
