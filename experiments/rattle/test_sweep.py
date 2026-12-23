"""Run the 2D contract program's executable body against the scalar oracle."""

import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .fixtures import _HEADER, _STATE, _next_u64, make_case, oracle
else:
    from fixtures import _HEADER, _STATE, _next_u64, make_case, oracle

HERE = Path(__file__).resolve().parent


def sample(h, w, rule, seed):
    n = h * w
    data = make_case((h, w), 1, 1, rule, 2.25, seed)
    offset = _HEADER.size + 2 * n
    bonds = list(memoryview(data)[_HEADER.size : offset].cast("b"))
    state = list(_STATE.unpack_from(data, offset))
    draws = [_next_u64(state) >> 2 for _ in range(n)]
    row = list(struct.unpack_from("<9q", data, offset + _STATE.size))
    up = [int(b == 1) for b in data[-n:]]
    expected = oracle(data)
    target = [int(b == 1) for b in expected[-n:]]
    interaction, dm = struct.unpack_from("<qq", expected, _STATE.size)
    return (
        f"verify({w},{h},&{up},&{bonds[1::2]},&{bonds[::2]},&{draws},&{row},"
        f"&{target},({-interaction},{dm}));"
    )


class SweepTests(unittest.TestCase):
    def test_reference_and_recount(self):
        source = (HERE / "sweep/src/main.rt").read_text()
        # Only contract clauses, attributes and the Rattle entry point differ.
        body = "\n".join(
            line
            for line in source.split("fn main(")[0].splitlines()
            if not line.strip().startswith(
                ("#[total]", "requires ", "ensures ", "ghost ", "prove!")
            )
        )
        cases = [
            sample(h, w, rule, seed)
            for h, w in [(3, 3), (3, 4), (5, 3), (6, 7)]
            for rule in ["metropolis", "gibbs"]
            for seed in range(4)
        ]
        harness = """
fn verify(w: usize, h: usize, initial: &[u8], r: &[i8], d: &[i8],
          draws: &[i64], row: &[i64], target: &[u8], deltas: (i64, i64)) {
    let bits = |v:&[u8]| v.iter().map(|&x| x==1).collect::<Vec<_>>();
    let mut state = bits(initial);
    let mut reference = state.clone();
    assert_eq!(check_sweep(w,h,&mut state,&mut reference,r,d,draws,row), deltas);
    assert_eq!(state, reference);
    assert_eq!(state, bits(target));
}
fn main() {
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "replay"
            subprocess.run(
                ["rustc", "--edition=2021", "-", "-o", exe],
                input=body + harness + "\n".join(cases) + "\n}",
                text=True,
                check=True,
                timeout=30,
            )
            subprocess.run([exe], check=True, timeout=5)
