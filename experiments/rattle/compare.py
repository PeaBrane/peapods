"""Byte checks, detailed-balance diagnostics and paired Linux timings."""

import hashlib
import itertools
import math
import os
import random
import struct
import subprocess
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from balance import balance_bounds
from fixtures import _next_u64, boundary_case, gauge_transform, make_case, oracle

# Workload, number of interleaved systems, acceptance rule, temperature.
CASES = [
    ((64, 64), 1, "metropolis", 0.7),
    ((64, 64), 4, "gibbs", 2.27),
    ((128, 128), 1, "gibbs", 1.25),
    ((128, 128), 4, "metropolis", 4.0),
    ((16, 16, 16), 1, "gibbs", 0.7),
    ((16, 16, 16), 4, "metropolis", 2.27),
    ((32, 32, 32), 1, "metropolis", 1.25),
    ((32, 32, 32), 4, "gibbs", 4.0),
]
SEED = 0x5EED


def native_table(exe, ndim, rule, temp):
    data = subprocess.check_output(
        [exe, "thresholds", str(ndim), rule, str(temp)], timeout=5
    )
    return list(struct.unpack(f"<{4 * ndim + 1}q", data))


def fixture(shape, k, steps, rule, temp, seed, table):
    data = bytearray(make_case(shape, k, steps, rule, temp, seed))
    size = math.prod(shape)
    start = 24 + size * len(shape) + 32
    for _ in range(k):
        struct.pack_into(f"<{len(table)}q", data, start, *table)
        start += 8 * len(table) + size + 32
    return bytes(data)


def raw_draws(output, size):
    """Normalize final RNG state to the production adapter's next four outputs."""
    records = bytearray(output)
    for pos in range(0, len(records), size + 48):
        state = list(struct.unpack_from("<4Q", records, pos))
        struct.pack_into("<4Q", records, pos, *(_next_u64(state) for _ in range(4)))
    return bytes(records)


def run(binary, data, expected):
    start = perf_counter_ns()
    actual = subprocess.check_output([binary], input=data, timeout=60)
    elapsed = perf_counter_ns() - start
    if actual != expected:
        pos = next(
            (i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
            min(len(actual), len(expected)),
        )
        raise ValueError(
            f"{binary}: mismatch at byte {pos}, input {hashlib.sha256(data).hexdigest()}"
        )
    return elapsed


def seeded_parity(rust, rattle, production):
    from test_seeded import seeded_case, seeded_cases

    initial = production.with_name("initial")
    starts = [(3, 3, 0, 0), (4, 3, 2**64 - 1, 0), (3, 4, 42, 7), (5, 3, 42, 8)]
    for h, w, root, system in starts:
        _, expected, _ = seeded_case(h, w, root, system, True, 0, False, 0)
        actual = subprocess.check_output(
            [initial, str(h), str(w), str(root), str(system)], timeout=5
        )
        if actual != raw_draws(expected, h * w)[:32] + expected[48:]:
            raise ValueError(f"Initialization mismatch for {root=}, {system=}")

    count = 0
    for data, expected, _ in seeded_cases():
        run(rust, data, expected)
        run(rattle, data, expected)
        run(production, data, raw_draws(expected, len(expected) - 48))
        count += 1
    return {"native_starts": len(starts), "prefixes": count}


def parity(rust, rattle, production, full):
    digest = hashlib.sha256()

    def verify(data, expected, size):
        run(rust, data, expected)
        run(rattle, data, expected)
        run(production, data, raw_draws(expected, size))
        digest.update(data)
        digest.update(expected)

    boundary = boundary_case()
    verify(boundary, oracle(boundary), 9)
    count = transformed = 0
    for shape in ((3, 5), (3, 4, 5)):
        size = math.prod(shape)
        rng = random.Random(SEED + size)
        signs = [rng.choice([-1, 1]) for _ in range(size)]
        for rule in ("metropolis", "gibbs"):
            for k in range(1, 5):
                for temp in [0.1, 1.25, 2.27, 4.0] if full else [1.25]:
                    table = native_table(production, len(shape), rule, temp)
                    # Replay each prefix from the same initial state.
                    for steps in range(9 if full else 2):
                        data = fixture(shape, k, steps, rule, temp, SEED + k, table)
                        expected = oracle(data)
                        verify(data, expected, size)
                        if k == 4 and temp == 1.25:
                            for mask in (signs, [-1] * size):
                                changed, predicted = gauge_transform(
                                    data, expected, mask
                                )
                                verify(changed, predicted, size)
                                transformed += 1
                        count += 1
    print("Matched", count, "trajectory prefixes", digest.hexdigest(), flush=True)
    return {
        "prefixes": count,
        "sha256": digest.hexdigest(),
        "strict_boundary": True,
        "gauge_cases": transformed,
    }


def median_upper(ratios, comparisons):
    """One-sided median bound via the exact sign test with Bonferroni correction."""
    n = len(ratios)
    for rank in range(1, n + 1):
        tail = sum(math.comb(n, j) for j in range(rank, n + 1)) / 2**n
        if comparisons * tail <= 0.05:
            return sorted(ratios)[rank - 1]
    raise ValueError("too few pairs for requested confidence")


def benchmark(rust, rattle, production, original, full):
    rows = []
    order = random.Random(SEED)
    binaries = {"r": rust, "s": rattle, "t": production, "o": original}
    for index, (shape, k, rule, temp) in enumerate(CASES if full else CASES[:1]):
        sites = math.prod(shape)
        sweeps = (1 << 24) // (sites * k) if full else 64
        table = native_table(production, len(shape), rule, temp)
        data = fixture(shape, k, sweeps, rule, temp, SEED + index, table)
        expected = subprocess.check_output([rust], input=data, timeout=60)
        if len(expected) != (sites + 48) * k:
            raise ValueError("unexpected output length")
        run(rattle, data, expected)
        run(original, data, expected)
        stream = raw_draws(expected, sites)
        run(production, data, stream)
        # Pair each long run with its exact prefix to subtract launch, parsing
        # and setup, especially the production adapter's geometry allocation.
        shorter = data[:20] + struct.pack("<I", sweeps // 8) + data[24:]
        prefix = subprocess.check_output([rust], input=shorter, timeout=60)
        short_stream = raw_draws(prefix, sites)
        # All 24 permutations preserve the original four repeats of every
        # relative order of the three gate binaries.
        orders = ["".join(p) for p in itertools.permutations(binaries)]
        order.shuffle(orders)
        if not full:
            orders = orders[:2]
        aa = []
        if index == 0:
            aa = [
                [run(rust, data, expected), run(rust, data, expected)] for _ in range(6)
            ]
        samples, raw = [], []
        for i, sequence in enumerate(orders):
            times = {}
            for key in sequence:
                long = (data, stream if key == "t" else expected)
                short = (shorter, short_stream if key == "t" else prefix)
                pair = (short, long) if i % 2 else (long, short)
                durations = [run(binaries[key], *item) for item in pair]
                times[key] = durations[::-1] if i % 2 else durations
            raw.append([times[key] for key in binaries])
            samples.append([a - b for a, b in raw[-1]])
        row = dict(
            shape=shape,
            systems=k,
            sweeps=sweeps,
            rule=rule,
            temperature=temp,
            seed=SEED + index,
            input_sha256=hashlib.sha256(data).hexdigest(),
            output_sha256=hashlib.sha256(expected).hexdigest(),
            orders=orders,
            short_sweeps=sweeps // 8,
            long_short_ns_rust_rattle_production_original=raw,
            rust_aa_ns=aa,
        )
        if full:
            if min(map(min, samples)) <= 0:
                raise RuntimeError("Invalid nonpositive time after setup subtraction")
            for name, col in (("rust", 0), ("production", 2)):
                ratios = [s[1] / s[col] for s in samples]
                bound = median_upper(ratios, len(CASES) * 2)
                row[name] = dict(
                    median=median(ratios), upper=bound, passed=bound <= 1.03
                )
            row["vs_original"] = median(s[1] / s[3] for s in samples)
            print(
                shape,
                k,
                rule,
                temp,
                row["rust"],
                row["production"],
                row["vs_original"],
                flush=True,
            )
        rows.append(row)
    return rows


def check(rust, rattle, production, original, full):
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    model = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    matches = parity(rust, rattle, production, full)
    balances = []
    for ndim in (2, 3):
        for rule in ("metropolis", "gibbs"):
            for temp in (0.1, 0.7, 1.25, 2.27, 4.0):
                table = native_table(production, ndim, rule, temp)
                rounded = struct.unpack("<f", struct.pack("<f", temp))[0]
                bounds = balance_bounds(table, rounded)
                balances.append(
                    dict(ndim=ndim, rule=rule, nominal=temp, table=table, **bounds)
                )
    rows = benchmark(rust, rattle, production, original, full)
    return dict(cpu=cpu, model=model, parity=matches, balance=balances, timings=rows)
