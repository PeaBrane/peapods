"""Fixed-design critical FK studies. Write CSV to standard output."""

import csv
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from peapods import Potts, RandomCluster, scaling

SIZES = (8, 16, 32, 64)
CHAINS = (
    ("cm", 1),
    ("cm", 2),
    ("cm", 2.5),
    ("cm", 3),
    ("cm", 4),
    ("sw", 2),
    ("sw", 3),
    ("sw", 4),
)
BLOCKS = (64, 256, 1024)
REPLICAS = 8
WARM = 4096
STEPS = 16384


def draw(algorithm, size, q, seed, steps=STEPS):
    cls = Potts if algorithm == "sw" else RandomCluster
    model = cls((size, size), q, critical=True, seed=seed, algorithm=algorithm)
    data = model.sample(steps, warmup_sweeps=WARM)
    count = data["n_open"].astype(float)
    return {
        "M": count,
        "X": data["n_clusters"] + count / 2,
        "wrap": data["span"][:, 0].astype(float),
        "density": data["bond_density"],
    }


def run(job):
    cell, ((algorithm, q), size, replica) = job
    seed = 40_000_000 + 10 * cell
    data = draw(algorithm, size, q, seed)
    row = dict(algorithm=algorithm, q=q, L=size, replica=replica, seed=seed)
    for name, x in data.items():
        row[name] = x.mean()
        row[name + "_drift"] = x[STEPS // 2 :].mean() - x[: STEPS // 2].mean()
        if name in ("X", "M"):
            variance = x.var(ddof=1)
            row[name + "_var"] = variance
            for b in BLOCKS:
                means = x.reshape(-1, b).mean(axis=1)
                row[f"{name}_{b}"] = b * means.var(ddof=1) / variance

    if algorithm == "sw":
        return row

    pilot = draw("cm", size, q, seed + 1, 4096)
    sd = pilot["X"].std(ddof=1)
    row["pilot_sd"] = sd
    direction = 1 if q <= 2 else -1
    for name, step in (
        ("fixed", 0.2),
        ("proxy", 3.8 / size),
        ("pilot", math.sqrt(math.log(2)) / sd),
    ):
        target = q * math.exp(direction * step)
        if not 1 <= target <= 4:
            raise ValueError(f"target outside study range: {target}")
        logw = direction * step * data["X"]
        w = np.exp(logw - logw.max())
        w /= w.sum()
        row[name + "_fraction"] = 1 / (STEPS * np.sum(w**2))
        if name != "pilot":
            continue
        row["target"] = target
        # Also check the reduction to one statistic against both counts.
        other = scaling.fk_weights(
            data["M"].astype(int),
            (data["X"] - data["M"] / 2).astype(int),
            q=q,
            p=math.sqrt(q) / (1 + math.sqrt(q)),
            target_q=target,
            target_p=math.sqrt(target) / (1 + math.sqrt(target)),
        )
        np.testing.assert_allclose(other.weights, w, rtol=1e-10, atol=1e-16)
        direct = draw("cm", size, target, seed + 2)
        for obs in ("wrap", "density"):
            row[obs + "_weighted"] = np.sum(w * data[obs])
            row[obs + "_direct"] = direct[obs].mean()
            row[obs + "_direct_drift"] = (
                direct[obs][STEPS // 2 :].mean() - direct[obs][: STEPS // 2].mean()
            )
    return row


def main():
    jobs = enumerate(product(CHAINS, SIZES, range(REPLICAS)))
    with ProcessPoolExecutor(4) as pool:
        writer = None
        for row in pool.map(run, jobs):
            if not all(math.isfinite(v) for k, v in row.items() if k != "algorithm"):
                raise ValueError("nonfinite output")
            if writer is None:
                writer = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
