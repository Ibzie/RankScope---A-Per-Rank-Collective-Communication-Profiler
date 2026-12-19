#!/usr/bin/env python3
"""Step 2 -- a ring all-reduce written by hand, in CUDA.

N logical ranks live in one allocation, as N slices of one buffer. There is no
network here: the point is the *schedule* and what its structure costs.

Three implementations of the same all-reduce:

  sliced   one kernel launch per hop per rank (the Python driver below loops
           2N(N-1) launches). The readable version.
  coop     the identical schedule fused into ONE persistent cooperative
           launch: blocks = logical ranks, grid.sync() = the "wait for the peer"
           that a real ring gets from the network. This is the shape NCCL uses.
  direct   one kernel that reads all N copies and writes the sum to each --
           the "what if there were no ring" baseline.

The buffer layout is buf[r, c, i] = [N, N, C]: r holds the copy, c is the chunk.

Run:  uv run labs/02_ring_allreduce.py [--ranks 4]
"""

from __future__ import annotations

import argparse
import time

import torch

from rankscope.ring import load_ring

VALIDATE_BYTES = 1 << 20        # per-rank buffer for correctness checks
SIZES_MIB = (0.0625, 0.25, 1, 4, 16)
ITERS = 15


def ev() -> torch.cuda.Event:
    return torch.cuda.Event(enable_timing=True)


def section(title: str) -> None:
    print(f"\n{title}")
    print("-" * len(title))


def row(label: str, value: object, width: int = 30) -> None:
    print(f"  {label:<{width}} {value}")


# ---------------------------------------------------------------------------
# the schedule, printed before it runs
# ---------------------------------------------------------------------------


def print_schedule(n: int) -> None:
    section(f"Ring schedule for N={n}: {2 * (n - 1)} steps")
    for phase in ("reduce-scatter", "all-gather"):
        print(f"\n  {phase}")
        for k in range(n - 1):
            cells = []
            for r in range(n):
                if phase == "reduce-scatter":
                    send = (r - k) % n
                    recv = (r - k - 1) % n
                    cells.append(f"r{r}: c{send}→r{(r + 1) % n}, recv c{recv}")
                else:
                    send = (r + 1 - k) % n
                    recv = (r - k) % n
                    cells.append(f"r{r}: c{send}→r{(r + 1) % n}, recv c{recv}")
            print(f"    k={k}  " + " | ".join(cells))

    print()
    print("  reduce-scatter: rank r accumulates chunk (r-k-1) mod N received")
    print("                  from rank r-1. After N-1 steps it owns chunk (r+1) mod N.")
    print("  all-gather:     that already-reduced chunk circulates the ring once.")
    print("  Every chunk is reduced exactly once and copied N-1 times.")


def print_byte_accounting(n: int, total_bytes: int = 16 << 20) -> None:
    section("Bytes moved: ring vs gather-to-root-and-broadcast")
    s = total_bytes
    ring_busiest = 2 * (n - 1) / n * s
    root_busiest = 2 * (n - 1) * s
    other = s                       # a non-root rank sends S once to the root
    total = 2 * (n - 1) * s         # the same for both schemes

    print(f"  per-rank buffer S = {s / 2**20:.0f} MiB, N = {n}\n")
    print(f"  {'':<28}{'ring':>14}{'gather+root':>16}")
    print(f"  {'bytes sent by busiest rank':<28}{ring_busiest / 2**20:>8.2f} MiB   {root_busiest / 2**20:>8.2f} MiB")
    print(f"  {'bytes sent by any other rank':<28}{ring_busiest / 2**20:>8.2f} MiB   {other / 2**20:>8.2f} MiB")
    print(f"  {'total across all ranks':<28}{total / 2**20:>8.2f} MiB   {total / 2**20:>8.2f} MiB")
    print()
    print("  The total is the same. The difference is the *busiest* rank: the root")
    print("  in gather+broadcast carries 2(N-1)S while every ring rank carries")
    print("  2(N-1)S/N. A collective runs at the speed of its busiest member, so the")
    print("  ring's win is balance, not a smaller total.")


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


def make_input(n: int, chunk_elems: int) -> tuple[torch.Tensor, torch.Tensor]:
    """buf[r, c, i] = base[c, i] + r, and what the sum should be."""
    base = torch.arange(n * chunk_elems, dtype=torch.float32, device="cuda")
    base = base.view(n, chunk_elems)
    ranks = torch.arange(n, dtype=torch.float32, device="cuda").view(n, 1, 1)
    buf = base.unsqueeze(0).repeat(n, 1, 1) + ranks
    expected = base * n + n * (n - 1) / 2
    return buf.contiguous(), expected


def is_correct(buf: torch.Tensor, expected: torch.Tensor) -> bool:
    return all(torch.equal(buf[r], expected) for r in range(buf.shape[0]))


# ---------------------------------------------------------------------------
# the three implementations
# ---------------------------------------------------------------------------


def sliced_ring(mod, buf: torch.Tensor) -> None:
    """The readable version: one kernel launch per hop, looped from Python."""
    n = buf.shape[0]

    # reduce-scatter: rank r receives chunk (r-k-1) from rank r-1 and adds it
    for k in range(n - 1):
        for r in range(n):
            j = (r - k - 1) % n
            mod.reduce_scatter_hop(buf[r, j], buf[(r - 1) % n, j])

    # all-gather: rank r receives chunk (r-k) from rank r-1
    for k in range(n - 1):
        for r in range(n):
            j = (r - k) % n
            mod.all_gather_hop(buf[r, j], buf[(r - 1) % n, j])


def coop_ring(mod, buf: torch.Tensor, slices: int) -> None:
    mod.ring_allreduce_coop(buf, slices)


def direct(mod, buf: torch.Tensor) -> None:
    mod.direct_allreduce(buf)


# ---------------------------------------------------------------------------
# benchmark
# ---------------------------------------------------------------------------


def warm_gpu(seconds: float = 1.5) -> None:
    """Keep the 4060 busy briefly so its SM clock is at boost before timing.

    Measured the hard way: the first timed run started at 210 MHz and every
    number looked ~10x worse. A benchmark whose result depends on the previous
    GPU activity is not a benchmark.
    """
    a = torch.randn(2048, 2048, device="cuda")
    b = torch.randn(2048, 2048, device="cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        a = a @ b
        torch.cuda.synchronize()


def bench(run, buf: torch.Tensor, initial: torch.Tensor) -> float:
    """Median ms, timed with events around the op only (reset is outside)."""
    run()
    torch.cuda.synchronize()

    times = []
    for _ in range(ITERS):
        buf.copy_(initial)          # undo the previous run
        torch.cuda.synchronize()
        e0, e1 = ev(), ev()
        e0.record()
        run()
        e1.record()
        torch.cuda.synchronize()
        times.append(e0.elapsed_time(e1))
    times.sort()
    return times[len(times) // 2]


# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranks", type=int, default=4, help="N logical ranks")
    args = ap.parse_args()
    n = args.ranks
    assert n >= 2, "a ring needs at least 2 ranks"

    print(f"Ring all-reduce on one GPU, N={n} logical ranks")
    print_schedule(n)
    print_byte_accounting(n)

    section("Building the CUDA extension")
    print("  (first run compiles ring.cu; later runs use the cache)")
    t0 = time.perf_counter()
    mod = load_ring()
    print(f"  loaded in {time.perf_counter() - t0:.1f} s")

    slices = max(1, min(64, mod.ring_coop_max_slices(n, 256)))
    row("cooperative slices per rank", slices)
    row("cooperative blocks (N * slices)", n * slices)

    # ---- validation -----------------------------------------------------
    section("Correctness (compared to the exact sum)")
    chunk_elems = VALIDATE_BYTES // 4 // n
    buf, expected = make_input(n, chunk_elems)

    for name, run in (
        ("sliced", lambda b: sliced_ring(mod, b)),
        ("coop", lambda b: coop_ring(mod, b, slices)),
        ("direct", lambda b: direct(mod, b)),
    ):
        buf, _ = make_input(n, chunk_elems)
        run(buf)
        torch.cuda.synchronize()
        ok = is_correct(buf, expected)
        row(name, "OK" if ok else "MISMATCH")

    del buf, expected
    torch.cuda.empty_cache()

    # ---- benchmark ------------------------------------------------------
    section(f"Cost, per-rank buffer size (median of {ITERS}, events around the op)")

    warm_gpu()
    print("  (GPU clock warmed to boost first -- see warm_gpu)\n")

    launches = {
        "sliced": 2 * n * (n - 1),
        "coop": 1,
        "direct": 1,
    }
    print(f"  launches: sliced = {launches['sliced']}, coop = 1, direct = 1\n")
    print(f"  {'size/rank':>10}  {'sliced (ms)':>12}  {'coop (ms)':>10}  {'direct (ms)':>12}  {'sliced/coop':>12}")

    for size_mib in SIZES_MIB:
        total_bytes = int(size_mib * 2**20)
        chunk_elems = total_bytes // 4 // n
        buf, _ = make_input(n, chunk_elems)
        initial = buf.clone()

        t_sliced = bench(lambda: sliced_ring(mod, buf), buf, initial)
        t_coop = bench(lambda: coop_ring(mod, buf, slices), buf, initial)
        t_direct = bench(lambda: direct(mod, buf), buf, initial)

        label = f"{size_mib * 1024:.0f} KiB" if size_mib < 1 else f"{size_mib:.0f} MiB"
        print(
            f"  {label:>10}  {t_sliced:12.3f}  {t_coop:10.3f}  {t_direct:12.3f}  {t_sliced / t_coop:11.1f}x"
        )

        del buf, initial
        torch.cuda.empty_cache()

    print()
    print("  Both ring versions move the same bytes. They differ only in how")
    print("  the steps are launched: 2N(N-1) kernels vs one persistent kernel.")
    print("  At 64 KiB the gap is ~5 us per extra launch. On one GPU the ring")
    print("  also touches memory more than 'direct' does (5(N-1)S vs 2NS,")
    print("  because every hop re-reads and re-writes device memory), so")
    print("  'direct' wins here. A ring is a *network* optimization: it wins")
    print("  when a hop is one message, not when a hop is a memory pass.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
