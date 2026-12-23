"""Cross-check the checked specialization and the timed program with a scalar replay."""

import struct
import subprocess
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

if __package__:
    from .fixtures import (
        _HEADER,
        _MASK,
        _STATE,
        _geometry,
        _next_u64,
        _totals,
        make_case,
        oracle,
    )
else:
    from fixtures import (
        _HEADER,
        _MASK,
        _STATE,
        _geometry,
        _next_u64,
        _totals,
        make_case,
        oracle,
    )

HERE = Path(__file__).resolve().parent


def stream(root, system):
    gamma = 0x9E3779B97F4A7C15

    def mix(word):
        word = (word + gamma) & _MASK
        word = ((word ^ (word >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
        word = ((word ^ (word >> 27)) * 0x94D049BB133111EB) & _MASK
        return word ^ (word >> 31)

    seed = mix(root ^ 0x53A917E14C2D8B6F ^ mix(system))
    return [mix(seed + gamma * i) for i in range(4)]


def cutoffs(q, gibbs):
    for gain in range(-4, 5):
        weight = Fraction(q, 65536) ** abs(gain)
        probability = weight if gain < 0 else Fraction(1)
        if gibbs:
            probability /= 1 + weight
        yield int((1 << 62) * probability)


def seeded_case(h, w, root, system, randomize, q, gibbs, sweeps):
    n = h * w
    source = make_case((h, w), 1, sweeps, "gibbs", 2.25, root)
    offset = _HEADER.size + 2 * n
    state = stream(root, system)
    spins = source[-n:]
    if randomize:
        spins = bytes(1 if _next_u64(state) >> 63 else 255 for _ in range(n))
    row = list(cutoffs(q, gibbs))
    data = source[:offset] + struct.pack("<4Q9q", *state, *row) + spins
    result = oracle(data)
    rng = list(_STATE.unpack_from(result))
    interaction, dm = struct.unpack_from("<qq", result, _STATE.size)
    bonds = list(memoryview(source)[_HEADER.size : offset].cast("b"))
    edges, _ = _geometry((h, w), bonds)
    final_interaction, final_m = _totals(memoryview(result)[-n:].cast("b"), edges)
    initial = [int(b == 1) for b in source[-n:]]
    final = [int(b == 1) for b in result[-n:]]
    call = (
        f"verify_seed({w},{h},&{initial},&{bonds[1::2]},&{bonds[::2]},"
        f"{root},{system},{str(randomize).lower()},{q},{str(gibbs).lower()},"
        f"{sweeps},{row},&{final},({rng},{-interaction},{dm},{-final_interaction},{final_m}));"
    )
    return data, result, call


def seeded_cases():
    configurations = [
        (3, 3, 0, 0, 0),
        (4, 3, _MASK, 0, 1),
        (3, 4, 42, 7, 24576),
        (5, 3, 42, 8, 32768),
        (4, 7, 1, _MASK, 65535),
        (3, 5, _MASK, _MASK, 65536),
    ]
    for h, w, root, system, q in configurations:
        for gibbs in (False, True):
            for randomize in (False, True):
                for k in (0, 1, 2, 5, 7):
                    yield seeded_case(h, w, root, system, randomize, q, gibbs, k)


class SeededTests(unittest.TestCase):
    def test_timed_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "timed"
            subprocess.run(
                ["rustc", "--edition=2021", "-O", HERE / "kernel.rs", "-o", exe],
                check=True,
                timeout=30,
            )
            for index, (data, result, _) in enumerate(seeded_cases()):
                with self.subTest(case=index):
                    actual = subprocess.check_output([exe], input=data, timeout=5)
                    self.assertEqual(actual, result)
