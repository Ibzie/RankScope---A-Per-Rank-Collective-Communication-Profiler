# What is a timestamp? — measured

Source: `labs/01_stream_truth.py`, 2026-12-19, RTX 4060, torch 2.14.1+cu130,
CPU governor `performance`. This is the spec the record format in Step 3 is
built from.

## The short version

- **The host clock measures when the CPU issued the call, not when the GPU
  ran it.** Putting `perf_counter_ns()` around a CUDA op measures Python.
- **CUDA events measure the GPU timeline**: between two markers recorded in the
  stream, `elapsed_time` is real execution time.
- **Cross-rank comparison must use host `CLOCK_MONOTONIC`** (machine-wide, same
  in every process on a node). CUDA event clocks are per-device and cannot be
  compared across GPUs — so events give a duration, and the host clock gives a
  position on a shared timeline.

## Results

| # | What was measured | Number | What it means |
|---|---|---|---|
| 1 | host call returns vs event elapsed, 20 ms kernel | 6.6 µs vs 19.944 ms | first naive timer is off by ~3,000×, because it times the enqueue |
| 2 | two events back-to-back on the stream | 6.1 µs median | event pairs cannot resolve anything below ~6 µs |
| 2 | `elapsed_time` before the end event completes | raises `RuntimeError` | you cannot read a duration without waiting for completion; `query()` first |
| 3 | enqueue 8 × 5 ms kernels | 37.5 µs host, 39.9 ms GPU | the host can queue 1000 × more work time than it spends issuing |
| 4 | 1 MiB copy, on time vs after a 20 ms preload | arrival 0.005 ms vs 19.956 ms; duration 13 µs vs 7 µs | **the collective did not get slower; it started later** |
| 4 | host call cost, both scenarios | 6 µs vs 24 µs | the host sees nothing on the scale of the 20 ms arrival skew |
| 5 | poll `event.query()` until complete | 0.22 µs per query, ~90k queries | polling is cheap and non-blocking |
| 5 | `event.record()` host cost | 5.7 µs | the price of one marker; two markers ≈ 11 µs per collective |

## What the numbers mean for the profiler

### The record has four timestamps, not two

The naive design in the original document records `t_enqueue` and `t_end`.
Neither tells you when the collective *started*, and without that there is no
arrival skew — which is the one statistic that separates compute-slow from
network-slow.

The record needs:

| field | where it comes from | what it is |
|---|---|---|
| `t_enqueue_host_ns` | `perf_counter_ns()` before issuing the op | when the host tried to submit it |
| `gpu_duration_ns` | event pair around the op | how long the op occupied this rank's stream |
| `t_end_obs_host_ns` | `perf_counter_ns()` when the end event first reports complete | when this host learned the op was finished |
| `t_start_host_ns` | `t_end_obs_host_ns - gpu_duration_ns` | **back-projected** start on the shared (host) clock |

`t_start_host_ns` is the only reason the two clock domains can be reconciled at
all. Its error is the delay between the GPU finishing and our poll noticing it,
so the poll loop must be tight and the end event must be checked in a dedicated
thread, not on the hot path.

Derived per collective, computed in the collector:

```
arrival_skew_ns[i] = t_start_host_ns[i] - min(t_start_host_ns)
exit_skew_ns[i]    = t_end_obs_host_ns[i]  - min(t_end_obs_host_ns)
```

### Where the events go

Record `ev_start` on the current stream before issuing the collective, and
`ev_end` after. The start event fires when the stream reaches it — i.e. after
this rank's previous compute has drained, which is exactly "when this rank
arrived at the collective". That is the straggler signal.

For `ProcessGroupNCCL`, the collective runs on NCCL's internal stream; PyTorch
makes the current stream wait on that stream before and after, so an event
recorded after the call still completes after the collective. (To verify in
Step 3, not yet observed.)

### The instrumentation budget

Two `record()` calls cost ~11 µs on the host; one `query()` is ~0.2 µs. The
single-rank `all_reduce` Python call in Step 0 cost ~31 µs (and was elided by
torch, so it was pure call overhead). Total injection must stay well under
that, and it does, but it is not free: at one collective every few ms, 11 µs is
a measurable fraction. Measure the profiler's own overhead in Step 3 with the
same lab methodology, and put the number in the README.

### The resolution floor

An event pair has a ~6 µs floor on this GPU, and that is when the stream is
idle. For a real collective (ms-scale) it is irrelevant; for a 4 KB all-reduce
over short links it matters. Numbers below ~6 µs are not measurements.

## Things that are deliberately *not* done

- No `torch.cuda.synchronize()` or `work.wait()` on the hot path — experiment 3
  shows the host would block for the full GPU duration and stop feeding the
  stream. (DDP's own `work.wait()` on a non-async collective already does this;
  we must not add another.)
- No reading of events before `query()` returns true (experiment 2 raises).
- No use of CUDA event *timestamps* for cross-rank comparison (per-device
  clocks). Only durations.
