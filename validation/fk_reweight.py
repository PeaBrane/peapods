"""How far does a critical q=2 sample reach? Run with python validation/fk_reweight.py.

The fixed-p and critical shifts have different targets. Compare only their
weight concentration. For the critical shift, also compare direct simulations.
Every row is reported, including runs with poor overlap. Standard errors are
estimated across four independent paired differences, not across sweeps.
"""

import numpy as np
from peapods import Potts, RandomCluster, scaling

REPLICAS = 4
SCHEDULE = dict(n_sweeps=16384, warmup_sweeps=2048)


def summary(samples, weights=None):
    return np.average(
        np.column_stack((samples["bond_density"], samples["span"][:, 0])),
        axis=0,
        weights=weights,
    )


def trial(length, replica):
    seed = 1000 * length + 10 * replica
    shape = (length, length)
    source = Potts(shape, 2, critical=True, seed=seed)
    samples = source.sample(**SCHEDULE)
    for i, q in enumerate((2.5, 3), start=1):
        cls = RandomCluster if q == 2.5 else Potts
        target = cls(shape, q, critical=True, seed=seed + i)
        direct = summary(target.sample(**SCHEDULE))

        def shift(p):
            return scaling.fk_weights(
                samples["n_open"],
                samples["n_clusters"],
                q=source.q,
                p=source.p,
                target_q=q,
                target_p=p,
            )

        fixed = shift(source.p)
        critical = shift(target.p)
        delta = summary(samples, critical.weights) - direct
        yield (fixed.fraction, critical.fraction, *direct, *delta)


def adaptive_shift(length):
    # On the critical curve the log weight is log(q'/q) * (k + m/2)
    # up to a constant. A Gaussian approximation predicts half the weight
    # ESS at this log step. Check that prediction on independent draws.
    shape = (length, length)
    seed = 1_000_000 + 10 * length
    pilot = Potts(shape, 2, critical=True, seed=seed)
    data = pilot.sample(4096, warmup_sweeps=2048)
    sigma = (data["n_clusters"] + 0.5 * data["n_open"]).std(ddof=1)
    target = 2 * np.exp(np.sqrt(np.log(2)) / sigma)
    p = np.sqrt(target) / (1 + np.sqrt(target))
    fractions = []
    for r in range(REPLICAS):
        model = Potts(shape, 2, critical=True, seed=seed + r + 1)
        test = model.sample(8192, warmup_sweeps=2048)
        w = scaling.fk_weights(
            test["n_open"],
            test["n_clusters"],
            q=2,
            p=model.p,
            target_q=target,
            target_p=p,
        )
        fractions.append(w.fraction)
    print(
        f"{length:2}   {target:.4f}    {np.median(fractions):.1%} [{min(fractions):.1%}, {max(fractions):.1%}]",
        flush=True,
    )


def main():
    print(
        " L    q  fixed ESS%    critical ESS% [min,max]    direct density,wrap    density diff ± SE   wrap diff ± SE"
    )
    for length in (8, 16, 32):
        rows = np.array([list(trial(length, r)) for r in range(REPLICAS)])
        for q, results in zip((2.5, 3), rows.transpose(1, 0, 2)):
            fixed, crit = 100 * results[:, :2].T
            density, wrap, dm, dw = results[:, 2:].mean(axis=0)
            em, ew = results[:, 4:].std(axis=0, ddof=1) / np.sqrt(REPLICAS)
            print(
                f"{length:2}  {q:3.1f}    {np.median(fixed):7.3f}    "
                f"{np.median(crit):7.3f} [{min(crit):6.3f},{max(crit):6.3f}]    "
                f"{density:.5f}, {wrap:.5f}       {dm:+.5f} ± {em:.5f}    {dw:+.5f} ± {ew:.5f}",
                flush=True,
            )

    print(" L   pilot q   held-out critical ESS fraction [min, max]")
    for length in (8, 16, 32, 64):
        adaptive_shift(length)


if __name__ == "__main__":
    main()
