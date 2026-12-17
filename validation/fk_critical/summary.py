"""Check the run matrix and report the two finite-sample comparisons."""

import csv
import math
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, median, stdev

SIZES = (8, 16, 32, 64)
MODELS = {"cm": (1, 2, 2.5, 3, 4), "sw": (2, 3, 4)}
RULES = ("fixed", "proxy", "pilot")
BLOCKS = (64, 256, 1024)


def read_runs(filename):
    cells = defaultdict(list)
    seeds = set()
    with Path(filename).open(newline="") as stream:
        for raw in csv.DictReader(stream):
            algo = raw.pop("algorithm")
            key = (algo, float(raw.pop("q")), int(raw.pop("L")))
            row = {k: float(v) for k, v in raw.items() if v != ""}
            seed = int(row["seed"])
            batch = {seed, seed + 1, seed + 2} if algo == "cm" else {seed}
            if seeds & batch or not all(map(math.isfinite, row.values())):
                raise ValueError(f"duplicate seed or nonfinite entry at {key}")
            seeds.update(batch)
            if not math.isclose(row["M"], 2 * key[2] ** 2 * row["density"]):
                raise ValueError(f"inconsistent open bond count at {key}")
            if algo == "cm":
                step = math.sqrt(math.log(2)) / row["pilot_sd"]
                target = key[1] * math.exp(step if key[1] <= 2 else -step)
                if not (1 <= target <= 4 and math.isclose(target, row["target"])):
                    raise ValueError(f"bad target at {key}")
                if not all(1 / 16384 <= row[r + "_fraction"] <= 1 for r in RULES):
                    raise ValueError(f"bad weight fraction at {key}")
            cells[key].append(row)
    expected = [(a, q, L) for a in MODELS for q, L in product(MODELS[a], SIZES)]
    if set(cells) != set(expected):
        raise ValueError("unexpected or missing cells")
    for key in expected:
        if sorted(row["replica"] for row in cells[key]) != list(range(8)):
            raise ValueError(f"incomplete replicas at {key}")
    return {key: cells[key] for key in expected}


def discrepancy(rows, obs):
    delta = [r[obs + "_weighted"] - r[obs + "_direct"] for r in rows]
    return mean(delta), stdev(delta) / math.sqrt(len(delta))


def calibration(cells):
    print(
        "q L | median fraction (fixed proxy pilot) | median abs miss (same order) | wrap diff SE | density diff SE"
    )
    errors = defaultdict(list)
    for (algo, q, size), rows in cells.items():
        if algo != "cm":
            continue
        fractions = [[r[k + "_fraction"] for r in rows] for k in RULES]
        misses = [[abs(v - 0.5) for v in f] for f in fractions]
        for rule, values in zip(RULES, misses, strict=True):
            errors[rule].extend(values)
        print(
            f"{q:g} {size}",
            *(f"{median(v):.4f}" for v in fractions + misses),
            *(
                f"{x:.5f}"
                for obs in ("wrap", "density")
                for x in discrepancy(rows, obs)
            ),
        )
    for rule in RULES:
        print(rule, "pooled median absolute miss", median(errors[rule]))
    for rule in RULES[:2]:
        print(
            "pilot closer than",
            rule,
            sum(a < b for a, b in zip(errors["pilot"], errors[rule], strict=True)),
        )
        print(
            "cells with smaller median miss than",
            rule,
            sum(
                median(errors["pilot"][i : i + 8]) < median(errors[rule][i : i + 8])
                for i in range(0, len(errors[rule]), 8)
            ),
        )
    targets = [r["target"] for key in cells if key[0] == "cm" for r in cells[key]]
    print("pilot targets, min and max", min(targets), max(targets))
    for obs in ("wrap", "density"):
        for where in ("", "_direct"):
            drift = [
                abs(r[obs + where + "_drift"])
                for k in cells
                if k[0] == "cm"
                for r in cells[k]
            ]
            print(
                obs + where,
                "absolute half difference, median and max",
                median(drift),
                max(drift),
            )


def dynamics(cells):
    print(
        "algorithm q L | median M256 X256 | median paired M/X at 64 256 1024 | wins at 256 | median abs half shifts in sample SDs, M X"
    )
    for (algo, q, size), rows in cells.items():
        ratios = [[r[f"M_{b}"] / r[f"X_{b}"] for r in rows] for b in BLOCKS]
        print(
            algo,
            f"{q:g} {size}",
            *(f"{median(r[k + '_256'] for r in rows):.3f}" for k in ("M", "X")),
            *(f"{median(v):.3f}" for v in ratios),
            sum(x > 1 for x in ratios[1]),
            *(
                f"{median(abs(r[k + '_drift']) / math.sqrt(r[k + '_var']) for r in rows):.4f}"
                for k in ("M", "X")
            ),
        )
    for b in BLOCKS:
        ratios = [
            r[f"M_{b}"] / r[f"X_{b}"] for key in cells if key[1] > 1 for r in cells[key]
        ]
        print(
            "q > 1, block",
            b,
            "wins, total, min, max",
            sum(x > 1 for x in ratios),
            len(ratios),
            min(ratios),
            max(ratios),
        )
    print(
        "q = 1, median bond variance per site",
        median(
            r["M_var"] / key[2] ** 2 for key in cells if key[1] == 1 for r in cells[key]
        ),
    )


if __name__ == "__main__":
    data = read_runs(
        sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("runs.csv")
    )
    calibration(data)
    dynamics(data)
