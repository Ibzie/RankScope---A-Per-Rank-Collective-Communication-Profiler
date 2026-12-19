#!/usr/bin/env python3
"""Step 1 -- what is a timestamp?

Five experiments on one GPU. No profiler yet. The point is to find out what
each available clock actually measures, because the profiler's whole job is to
attribute time to the right event.

  1. The host clock measures the queue, not the kernel.
  2. CUDA events measure the GPU timeline -- and refuse to lie.
  3. The firehose: the host returns in microseconds, the GPU runs for ms.
  4. A straggler is late to arrive, not slow to run.
  5. Polling vs synchronizing: observing completion without blocking.

The "work" being timed is torch.cuda._sleep(n), a real kernel that spins for n
cycles, plus a plain copy_. That gives a controllable single kernel with no
need for nvcc.

Run:  uv run labs/01_stream_truth.py
"""

from __future__ import annotations

import statistics
import time

import torch

# The 4060's clock moves around, so the cycle->ms conversion is measured at
# run time rather than assumed. See calibrate_cycles().


def event() -> torch.cuda.Event:
    return torch.cuda.Event(enable_timing=True)


def calibrate_cycles(target_ms: float = 20.0) -> int:
    """Cycles for torch.cuda._sleep that last roughly target_ms."""
    probe = 10_000_000

    for _ in range(5):  # first calls warm up clocks and the module
        torch.cuda._sleep(probe)
    torch.cuda.synchronize()

    e0, e1 = event(), event()
    e0.record()
    torch.cuda._sleep(probe)
    e1.record()
    torch.cuda.synchronize()

    ms = e0.elapsed_time(e1)
    return int(target_ms * probe / ms)


def section(title: str) -> None:
    print(f"\n{title}")
    print("-" * len(title))


def row(label: str, value: object, width: int = 38) -> None:
    print(f"  {label:<{width}} {value}")


# ---------------------------------------------------------------------------
# 1. host clock vs CUDA events
# ---------------------------------------------------------------------------


def exp1_host_clock() -> None:
    section("1. The host clock measures the queue, not the kernel")
    cycles = calibrate_cycles(20.0)

    # --- host-clock version: the naive thing you would write first ---
    torch.cuda.synchronize()
    t0 = time.perf_counter_ns()
    torch.cuda._sleep(cycles)           # returns as soon as the op is enqueued
    t1 = time.perf_counter_ns()         # <-- this is what a naive timer records
    torch.cuda.synchronize()            # wait for the GPU to actually finish
    t2 = time.perf_counter_ns()

    # --- event version: two markers inside the stream ---
    e0, e1 = event(), event()
    e0.record()
    torch.cuda._sleep(cycles)
    e1.record()
    torch.cuda.synchronize()
    gpu_ms = e0.elapsed_time(e1)

    row("host: until call returned", f"{(t1 - t0) / 1e3:9.1f} us")
    row("host: until synchronize() returned", f"{(t2 - t0) / 1e6:9.3f} ms")
    row("gpu:  event elapsed_time", f"{gpu_ms:9.3f} ms")
    gap = (t2 - t0) / max(t1 - t0, 1)
    row("sync-clock vs call-clock", f"{gap:,.0f}x")
    print("  The host call returned immediately because CUDA work is asynchronous.")
    print("  Only the event pair -- or a blocking synchronize -- sees the kernel.")


# ---------------------------------------------------------------------------
# 2. events: the GPU timeline, and their limits
# ---------------------------------------------------------------------------


def exp2_events() -> None:
    section("2. CUDA events measure the GPU timeline -- and refuse to lie")
    cycles = calibrate_cycles(5.0)

    # resolution: two events back-to-back on the stream
    gaps = []
    for _ in range(20):
        a, b = event(), event()
        a.record()
        b.record()
        torch.cuda.synchronize()
        gaps.append(a.elapsed_time(b) * 1e3)  # us
    gaps.sort()
    row("back-to-back events, median", f"{gaps[len(gaps) // 2]:8.2f} us")
    row("back-to-back events, max", f"{gaps[-1]:8.2f} us")
    print("  That is the floor of what an event pair can resolve on this GPU:")
    print("  durations shorter than this are not measurable this way.\n")

    # an event pair cannot be read before it completes
    e0, e1 = event(), event()
    e0.record()
    torch.cuda._sleep(cycles)
    e1.record()
    row("query() before completion", f"e0={e0.query()}  e1={e1.query()}")
    try:
        e0.elapsed_time(e1)
        row("elapsed_time before completion", "returned a value (unexpected)")
    except RuntimeError as exc:
        row("elapsed_time before completion", f"raises: {str(exc)[:52]}...")
    torch.cuda.synchronize()
    row("elapsed_time after completion", f"{e0.elapsed_time(e1):8.3f} ms")
    print("  You cannot poll your way to an answer: the query must succeed first.")


# ---------------------------------------------------------------------------
# 3. the firehose
# ---------------------------------------------------------------------------


def exp3_firehose() -> None:
    section("3. The firehose: host returns in us, GPU runs for ms")
    cycles = calibrate_cycles(5.0)
    n = 8

    torch.cuda.synchronize()
    e0, e1 = event(), event()
    t0 = time.perf_counter_ns()
    e0.record()
    for _ in range(n):
        torch.cuda._sleep(cycles)
    e1.record()
    t1 = time.perf_counter_ns()
    torch.cuda.synchronize()
    t2 = time.perf_counter_ns()

    gpu_ms = e0.elapsed_time(e1)
    row(f"host: time to enqueue {n} kernels", f"{(t1 - t0) / 1e3:9.1f} us")
    row("gpu:  time to execute them", f"{gpu_ms:9.1f} ms")
    row("ratio", f"{(gpu_ms * 1e6) / max(t1 - t0, 1):,.0f}x")
    row("host: until synchronize() returned", f"{(t2 - t0) / 1e6:9.1f} ms")

    print("  The host can queue hundreds of microseconds of GPU work in a few us.")
    print("  A timer around the call measures submission, not execution.")
    print("  That is why the profiler cannot sync after every collective:")
    print("  the host would spend its life waiting, not issuing the next op.")


# ---------------------------------------------------------------------------
# 4. the straggler: late to arrive, not slow to run
# ---------------------------------------------------------------------------


def exp4_straggler() -> None:
    section("4. A straggler is late to arrive, not slow to run")
    cycles = calibrate_cycles(20.0)

    src = torch.empty(256 * 1024, dtype=torch.float32, device="cuda")  # 1 MiB
    dst = torch.empty_like(src)
    for _ in range(5):
        dst.copy_(src)
    torch.cuda.synchronize()

    def run(preload: bool) -> tuple[float, float, float]:
        ref, start, end = event(), event(), event()
        torch.cuda.synchronize()

        ref.record()
        if preload:
            torch.cuda._sleep(cycles)       # "compute" that holds this rank back
        start.record()                      # collective starts when the stream gets here
        t_enq = time.perf_counter_ns()
        dst.copy_(src)                      # the collective stand-in
        host_call_ns = time.perf_counter_ns() - t_enq
        end.record()
        torch.cuda.synchronize()

        arrival_ms = ref.elapsed_time(start)   # when this rank got to the collective
        duration_us = start.elapsed_time(end) * 1e3
        return arrival_ms, duration_us, host_call_ns / 1e3

    def median_of(preload: bool) -> tuple[float, float, float]:
        # one run is too noisy for a table people are meant to read
        runs = [run(preload) for _ in range(9)]
        return tuple(statistics.median(r) for r in zip(*runs))  # type: ignore[return-value]

    a0, d0, h0 = median_of(False)
    a1, d1, h1 = median_of(True)

    print(f"  {'scenario':<22}{'arrival (ms)':>14}{'duration (us)':>15}{'host saw (us)':>15}")
    print(f"  {'on time':<22}{a0:14.3f}{d0:15.1f}{h0:15.1f}")
    print(f"  {'preloaded (straggler)':<22}{a1:14.3f}{d1:15.1f}{h1:15.1f}")
    print()
    print("  The preloaded rank's collective did not take longer -- it started")
    print("  ~20 ms later. Duration alone cannot see this. Arrival time can,")
    print("  and that is why the record keeps t_start per rank and the collector")
    print("  computes arrival_skew[i] = t_start[i] - min(t_start).")
    print("  (The two durations differ by ~6 us, which is the event-pair floor")
    print("   from experiment 2.) The host call returned in tens of")
    print("  microseconds either way: 20 ms of arrival skew is invisible to it.")


# ---------------------------------------------------------------------------
# 5. polling vs synchronizing
# ---------------------------------------------------------------------------


def exp5_polling() -> None:
    section("5. Polling vs synchronizing")
    cycles = calibrate_cycles(20.0)

    # poll an event instead of blocking on the device
    torch.cuda.synchronize()
    e = event()
    t0 = time.perf_counter_ns()
    torch.cuda._sleep(cycles)
    e.record()
    t_launch = time.perf_counter_ns()
    loops = 0
    while not e.query():
        loops += 1
    t_seen = time.perf_counter_ns()

    row("poll: launch -> seen complete", f"{(t_seen - t_launch) / 1e6:9.3f} ms")
    row("poll: query() iterations", f"{loops:,}")
    row("poll: mean query cost", f"{(t_seen - t_launch) / max(loops, 1) / 1e3:9.3f} us")

    # blocking version, for comparison
    torch.cuda.synchronize()
    t0 = time.perf_counter_ns()
    torch.cuda._sleep(cycles)
    torch.cuda.synchronize()
    t1 = time.perf_counter_ns()
    row("sync: launch -> synchronize returned", f"{(t1 - t0) / 1e6:9.3f} ms")

    # what does one event.record() cost on the host?
    # warm up first: the first record on a fresh event pays allocation costs
    warm = [event() for _ in range(64)]
    for e in warm:
        e.record()
    torch.cuda.synchronize()

    evs = [event() for _ in range(2048)]
    t0 = time.perf_counter_ns()
    for e in evs:
        e.record()
    t1 = time.perf_counter_ns()
    torch.cuda.synchronize()
    row("host cost of one event.record()", f"{(t1 - t0) / len(evs) / 1e3:9.3f} us")

    done = event()
    done.record()
    torch.cuda.synchronize()
    t0 = time.perf_counter_ns()
    for _ in range(10_000):
        done.query()
    t1 = time.perf_counter_ns()
    row("host cost of one event.query()", f"{(t1 - t0) / 10_000 / 1e3:9.3f} us")

    print("  Polling is non-blocking: the host can keep issuing work while it")
    print("  waits. The mean query cost bounds the error of the back-projected")
    print("  start time (t_start = t_end_observed - gpu_duration).")


# ---------------------------------------------------------------------------


def main() -> int:
    if not torch.cuda.is_available():
        print("no GPU visible; nothing to measure")
        return 1

    print(f"Step 1 -- what is a timestamp?  (torch {torch.__version__})")
    exp1_host_clock()
    exp2_events()
    exp3_firehose()
    exp4_straggler()
    exp5_polling()
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
