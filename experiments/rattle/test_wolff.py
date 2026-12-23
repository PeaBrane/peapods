"""Independent scalar replay plus a comparison with the live Peapods cluster search."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .fixtures import _HEADER, _geometry, _next_u64, _totals, make_case
    from .replay import rust_body
    from .test_seeded import stream
else:
    from fixtures import _HEADER, _geometry, _next_u64, _totals, make_case
    from replay import rust_body
    from test_seeded import stream

HERE = Path(__file__).resolve().parent
CRATE = HERE.parents[1] / "spin-sim" / "src"
D = 1 << 62


def example(h, w, root, system, threshold):
    n = h * w
    data = make_case((h, w), 1, 1, "gibbs", 2.25, root)
    bonds = list(memoryview(data)[_HEADER.size : _HEADER.size + 2 * n].cast("b"))
    spins = list(memoryview(data)[-n:].cast("b"))
    edges, _ = _geometry((h, w), bonds)
    rng = stream(root, system)
    x = _next_u64(rng) >> 2
    assert x < D - D % n
    seed = x % n
    live = []
    parent = list(range(n))

    def label(v):
        while parent[v] != v:
            v = parent[v]
        return v

    for i in range(n):
        y, x = divmod(i, w)
        for axis, j in enumerate((((y + 1) % h) * w + x, y * w + (x + 1) % w)):
            draw = _next_u64(rng) >> 2
            aligned = bonds[2 * i + axis] * spins[i] * spins[j] > 0
            live.append(aligned and draw < threshold)
            if live[-1]:
                parent[label(i)] = label(j)

    member = [label(i) == label(seed) for i in range(n)]
    out = [-s if hit else s for s, hit in zip(spins, member)]
    before, m0 = _totals(spins, edges)
    after, m1 = _totals(out, edges)
    args = [
        w,
        root,
        system,
        threshold,
        [s > 0 for s in spins],
        bonds,
        live,
        [s > 0 for s in out],
        rng,
    ]
    values = ",".join(
        ("&" if 4 <= i <= 7 else "") + json.dumps(x) for i, x in enumerate(args)
    )
    return f"replay({values}, ({seed},{sum(member)},{before - after},{m1 - m0}));"


def harness():
    rt = (HERE / "wolff/src/main.rt").read_text()
    body = rust_body(rt).replace("fn main()", "fn demo()")
    # Compile the actual DFS verbatim. Bind only its activation callback to
    # a frozen mask so that visitation order cannot change the random choices.
    utils = (CRATE / "clusters/utils.rs").read_text()
    begin = utils.index("pub(super) fn dfs_cluster(")
    dfs = utils[begin : utils.index("\n}", begin) + 2]
    geometry = json.dumps(str(CRATE / "geometry/mod.rs"))
    replay = (HERE / "wolff/tests/replay.rs").read_text()
    cases = []
    for h, w in [(3, 3), (3, 4), (5, 3), (7, 6)]:
        for root, system in [(0, 0), (42, 3), (42, 7), (2**64 - 1, 2**64 - 1)]:
            # Force both sides of a strict comparison on a satisfied bond.
            r = stream(root, system)
            _next_u64(r)
            data = make_case((h, w), 1, 1, "gibbs", 2.25, root)
            spin = memoryview(data)[-h * w :].cast("b")
            bond = memoryview(data)[_HEADER.size :].cast("b")
            for k in range(2 * h * w):
                tie = _next_u64(r) >> 2
                i = k // 2
                j = i // w * w + (i + 1) % w if k % 2 else (i + w) % (h * w)
                if spin[i] * spin[j] * bond[k] > 0:
                    break
            else:
                raise AssertionError("no satisfied bond in fixture")
            for threshold in [0, 1, D // 2, 3 * D // 4, D - 1, D, tie, tie + 1]:
                cases.append(example(h, w, root, system, threshold))
    return f"""{body}
#[allow(dead_code,unused_imports)]
#[path = {geometry}]
mod geometry;
mod production {{
    use super::Lattice;
    {dfs}
}}
{replay}
fn main() {{
    assert_eq!(demo(), 0);
    compare_all_graphs();
    check_transition_matrix();
    {"".join(cases)}
}}
"""


class WolffTests(unittest.TestCase):
    def test_cluster_and_seeded_move(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "replay"
            subprocess.run(
                [
                    "rustc",
                    "--edition=2021",
                    "-Aunused-variables",
                    "-O",
                    "-C",
                    "overflow-checks=yes",
                    "-",
                    "-o",
                    exe,
                ],
                input=harness(),
                text=True,
                check=True,
                timeout=40,
            )
            subprocess.run([exe], check=True, timeout=30)
