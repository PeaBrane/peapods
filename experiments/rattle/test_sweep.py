"""Run the 2D contract program's executable body against the scalar oracle."""

import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .fixtures import _HEADER, _STATE, _next_u64, make_case, oracle
    from .replay import rust_body
    from .test_seeded import seeded_cases
else:
    from fixtures import _HEADER, _STATE, _next_u64, make_case, oracle
    from replay import rust_body
    from test_seeded import seeded_cases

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
        body = rust_body(source.split("fn main(")[0])
        cases = [
            sample(h, w, rule, seed)
            for h, w in [(3, 3), (3, 4), (5, 3), (6, 7)]
            for rule in ["metropolis", "gibbs"]
            for seed in range(4)
        ]
        cases.extend(call for _, _, call in seeded_cases())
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
fn verify_seed(w: usize, h: usize, initial: &[u8], r: &[i8], d: &[i8],
               root: u64, system: u64, random: bool, q: u32, gibbs: bool, k: u32,
               row: [i64;9], target: &[u8], expected: ([u64;4],i64,i64,i64,i64)) {
    let mut state: Vec<bool> = initial.iter().map(|&x| x==1).collect();
    let mut sites = vec![Site {neighbor: [u32::MAX;4], coupling: [-128;4]}; w*h];
    assert_eq!(thresholds(q,gibbs),row);
    let actual = seeded(w,h,&mut state,&mut sites,r,d,root,system,random,q,gibbs,k);
    assert_eq!(actual, expected);
    assert!(state.iter().zip(target).all(|(&s,&x)| s == (x==1)));
}
// Single-site flux imbalance, measured in units of one 62-bit draw.
// Multiply by the denominator of (q/65536)^g to avoid rounding in the test.
fn check_cutoff_pairs() {
    for gibbs in [false, true] {
        for q in 0..=65536 {
            let row = thresholds(q, gibbs);
            assert!(row.windows(2).all(|pair| pair[0] <= pair[1]));
            for g in 1..=4 {
                let den = 1u128 << (16 * g);
                let uphill = row[4 - g] as u128 * den;
                let reverse = row[4 + g] as u128 * (q as u128).pow(g as u32);
                assert!(uphill.abs_diff(reverse) < den, "q={q} g={g} gibbs={gibbs}");
            }
        }
    }
}
fn main() {
    check_cutoff_pairs();
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "replay"
            subprocess.run(
                ["rustc", "--edition=2021", "-Aunused-variables", "-", "-o", exe],
                input=body + harness + "\n".join(cases) + "\n}",
                text=True,
                check=True,
                timeout=30,
            )
            subprocess.run([exe], check=True, timeout=5)
