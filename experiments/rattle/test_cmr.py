"""Check lazy CMR replay and the exact-tape equilibrium cycle."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .replay import rust_body
    from .test_seeded import stream
else:
    from replay import rust_body
    from test_seeded import stream

HERE = Path(__file__).resolve().parent
CRATE = HERE.parents[1] / "spin-sim" / "src"


def section(source, start, end):
    i = source.index(start)
    return source[i : source.index(end, i)]


def harness():
    rt = rust_body((HERE / "cmr/src/main.rt").read_text()).split("fn main(")[0]
    geometry = json.dumps(str(CRATE / "geometry/mod.rs"))
    draws = (CRATE / "mcmc/mod.rs").read_text()
    utils = (CRATE / "clusters/utils.rs").read_text()
    overlap = (CRATE / "clusters/overlap.rs").read_text()
    fk = (CRATE / "clusters/fk.rs").read_text()
    replay = (HERE / "cmr/tests/replay.rs").read_text()

    # Supply seed and k at the two gen_range sites. Record the draw count
    # between phases without changing either traversal or its bond closures.
    step = section(overlap, "fn cmr_step(", "break 'update Some(tally);")
    setup = section(step, "let flip =", "let tally = 'update:").replace(
        "outs.moves.is_some()", "true"
    )
    blue = section(step, "let mut in_cluster =", "let in_blue =")
    grey = step[step.index("let in_blue =") :].replace(
        "let k: u8 = rng.gen_range(1..=3);", ""
    )
    snapshot = "let (blue_draws, blue_state) = (rng.draws, rng.state);\n"
    replay = replay.replace("// @cmr", setup + blue + snapshot + grey)
    # Give FK the same unit threshold as blue, bypassing temperature conversion.
    embedding = (
        section(fk, "fn bond_at(t: f32)", "fn coin(rng:")
        .replace("bond_at(t: f32)", "bond_at(sampler: BondSampler)")
        .replace("let sampler = BondSampler::new(2.0, t);", "")
    )
    replay = replay.replace(
        "// @fk", section(fk, "let mut in_cluster =", "// SAFETY: `temp_id`")
    )
    cases = [
        f"exercise({h}, {w}, {root}, {system}, {stream(root, system)});"
        for h, w in [(3, 3), (3, 4), (5, 3), (7, 6)]
        for root, system in [(0, 0), (42, 3), (42, 7), (2**64 - 1, 2**64 - 1)]
    ]
    return f"""{rt}
#[allow(dead_code, unused_imports)]
#[path = {geometry}]
mod geometry;
#[allow(dead_code)]
mod production {{
    use super::{{cmr, geometry::Lattice, stream}};
    {section(draws, "const TWO_POW_62:", "/// Uniform in [0, 1]")}
    {section(utils, "#[derive(Clone, Copy)]", "// --- Union-Find")}
    {section(utils, "pub(super) fn dfs_cluster(", "/// Activate forward bonds")}
    {section(overlap, "struct MoveTally", "impl SlotOutputs")}
    struct E;
    impl E {{ {embedding} }}
    {replay}
    pub fn run() {{
        regressions();
        {"".join(cases)}
    }}
}}
fn main() {{ production::run(); }}
"""


class CmrTests(unittest.TestCase):
    def test_lazy_moves(self):
        self.run_rust(harness())

    def test_exact_transition_matrix(self):
        rt = rust_body((HERE / "cmr/src/main.rt").read_text()).split("fn main(")[0]
        body = rt.replace(section(rt, "fn draw(", "fn satisfied("), "")
        self.run_rust(body + "\n" + (HERE / "cmr/tests/matrix.rs").read_text())

    def test_equilibrium_cycle(self):
        rt = rust_body((HERE / "cmr/src/main.rt").read_text()).split("fn main(")[0]
        self.run_rust(rt + "\n" + (HERE / "cmr/tests/cycle.rs").read_text())

    def test_overlapping_blocks(self):
        rt = rust_body((HERE / "cmr/src/main.rt").read_text()).split("fn main(")[0]
        self.run_rust(rt + "\n" + (HERE / "cmr/tests/ladder.rs").read_text())

    def run_rust(self, source):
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
                input=source,
                text=True,
                check=True,
                timeout=40,
            )
            subprocess.run([exe], check=True, timeout=30)
