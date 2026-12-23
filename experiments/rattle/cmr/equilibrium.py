"""Exact stationary energy for the eager four-edge model in tests/matrix.rs.

Run with Python 3.10+ (standard library only). No simulated draws or PRNG.
"""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from math import prod

EDGES = ((0, 1, 1), (1, 2, 1), (2, 3, -1), (3, 0, 1))
STATES = list(product(product((-1, 1), repeat=4), repeat=2))


def defects(s):
    return {i for i, (u, v, j) in enumerate(EDGES) if s[u] * s[v] != j}


def energy(pair):
    # Mean of the two total energies. Each unsatisfied edge costs two.
    return sum(len(defects(s)) for s in pair) - 4


def component(seed, edges):
    seen = {seed}
    for _ in range(3):  # A simple path has at most three bonds.
        for u, v in edges:
            if u in seen or v in seen:
                seen.update((u, v))
    return seen


def row(pair, d, p, r):
    # The common denominator includes four independent edge draws, one
    # uniform seed among the four active sites and one uniform flip choice.
    a, b = map(defects, pair)
    cuts = [[p, r, 0][(i in a) + (i in b)] for i in range(4)]
    out = Counter()
    for mask in product((False, True), repeat=4):
        count = prod(c if on else d - c for c, on in zip(cuts, mask))
        if not count:
            continue
        grey = [edge[:2] for edge, on in zip(EDGES, mask) if on]
        blue = [EDGES[i][:2] for i, on in enumerate(mask) if on and i not in a | b]
        for seed in range(4):
            inner = component(seed, blue)
            outer = component(seed, grey)
            for flip in ((True, False), (False, True), (True, True)):
                target = tuple(
                    tuple(
                        -s if (i in inner) ^ (f and i in outer) else s
                        for i, s in enumerate(rep)
                    )
                    for rep, f in zip(pair, flip)
                )
                out[target] += count
    if out.total() != 12 * d**4:
        raise ValueError("incomplete transition row")
    return out


def group(pair):
    # Each replica has either one unsatisfied edge or one satisfied edge.
    # Use their minority-edge separation only to propose a small system.
    counts = []
    marks = []
    for rep in pair:
        bad = defects(rep)
        counts.append(len(bad))
        (mark,) = bad if len(bad) == 1 else set(range(4)) - bad
        marks.append(mark)
    gap = abs(marks[0] - marks[1])
    return (*sorted(counts), min(gap, 4 - gap))


def solve(rows, scale):
    blocks = defaultdict(list)
    for x in STATES:
        blocks[group(x)].append(x)
    groups = list(blocks.values())
    n = len(groups)
    # Solve for probability per microstate in each block. Use a single
    # destination per block here, then check every destination below.
    system = [
        [sum(rows[x][y] for x in block) - scale * (y in block) for block in groups]
        + [0]
        for y in (block[0] for block in groups[:-1])
    ]
    system.append([len(block) for block in groups] + [1])
    for col in range(n):
        pivot = next(i for i in range(col, n) if system[i][col])
        system[col], system[pivot] = system[pivot], system[col]
        unit = [Fraction(v, system[col][col]) for v in system[col]]
        for i, line in enumerate(system):
            if i != col:
                system[i] = [a - line[col] * b for a, b in zip(line, unit)]
        system[col] = unit
    pi = {x: line[-1] for block, line in zip(groups, system) for x in block}
    if min(pi.values()) <= 0 or sum(pi.values()) != 1:
        raise ValueError("invalid probability vector")
    incoming = Counter()
    for x, transitions in rows.items():
        for y, count in transitions.items():
            incoming[y] += pi[x] * count
    if any(incoming[y] != scale * pi[y] for y in STATES):
        raise ValueError("full stationarity check failed")
    return pi


def measure(q, d, p, r):
    if not (0 < p < d and 0 < r < d):
        raise ValueError("need a positive chance to close every bond")
    rows = {x: row(x, d, p, r) for x in STATES}
    pi = solve(rows, 12 * d**4)
    # Independently compute the equilibrium reference from the Hamiltonian.
    h = {s: -sum(j * s[u] * s[v] for u, v, j in EDGES) for s in {a for a, _ in STATES}}
    weights = {(a, b): q ** ((h[a] + h[b]) // 2) for a, b in STATES}
    z = sum(weights.values())
    target = {x: w / z for x, w in weights.items()}
    mean = sum(pi[x] * energy(x) for x in STATES)
    exact = sum(target[a, b] * (h[a] + h[b]) / 2 for a, b in STATES)
    if exact != 2 * (q**2 - 1) / (q**2 + 1):
        raise ValueError("inconsistent reference energy")
    tv = sum(abs(pi[x] - target[x]) for x in STATES) / 2
    return mean - exact, tv


def main():
    cases = [(Fraction(1, 2), 4, 3, r) for r in (2, 1)]
    q = Fraction(2, 3)
    for bits in (2, 4, 8, 16, 32, 62):
        d = 1 << bits
        cases.append((q, d, round(d * (1 - q**2)), round(d * (1 - q))))
    print("q,D,p,r,energy_error,total_variation")
    for q, d, p, r in cases:
        error, tv = measure(q, d, p, r)
        if q == Fraction(1, 2) and (tv == 0) != (r == 2):
            raise ValueError("failed balanced or perturbed control")
        print(q, d, p, r, error, tv, sep=",")


if __name__ == "__main__":
    main()
