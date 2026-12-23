import math
import struct
import unittest

if __package__:
    from .fixtures import _next_u64, boundary_case, gauge_transform, make_case, oracle
else:
    from fixtures import _next_u64, boundary_case, gauge_transform, make_case, oracle


class FixtureTests(unittest.TestCase):
    def test_gauge_on_unequal_axes(self):
        data = make_case((3, 4, 5), 3, 5, "gibbs", 1.25, 21)
        expected = oracle(data)
        signs = [-1 if i in (0, 4, 15, 40) else 1 for i in range(60)]
        changed, predicted = gauge_transform(data, expected, signs)
        self.assertNotEqual(changed[24:204], data[24:204])
        self.assertEqual(oracle(changed), predicted)
        self.assertEqual(gauge_transform(changed, predicted, signs), (data, expected))

    def test_xoshiro256_star_star_reference(self):
        # rand_xoshiro 0.6.0, xoshiro256starstar.rs::tests::reference
        state = [1, 2, 3, 4]
        expected = [
            11520,
            0,
            1509978240,
            1215971899390074240,
            1216172134540287360,
            607988272756665600,
            16172922978634559625,
            8476171486693032832,
            10595114339597558777,
            2904607092377533576,
        ]
        self.assertEqual([_next_u64(state) for _ in expected], expected)

    def test_strict_threshold_and_per_system_rows(self):
        # Zero field. The first two draws are 2880 and 0, the rest exceed 2881.
        data = boundary_case()
        after_nine = (
            0x8000CA17068A83A6,
            0x50188C0E140A02C4,
            0x9040D40312848384,
            0xB01C2A0B03C3E3B1,
        )
        first = struct.pack("<4Qqq9b", *after_nine, 0, -2, 1, -1, *([1] * 7))
        second = struct.pack("<4Qqq9b", *after_nine, 0, -4, -1, -1, *([1] * 7))
        self.assertEqual(oracle(data), first + second)

    def test_3d_wrap_and_immediate_updates(self):
        # Three unsatisfied bonds wrap into (0, 0, 0), one per axis. The origin
        # flips first, satisfying all three before the other ends are visited.
        bonds = [0] * 180
        bonds[40 * 3], bonds[15 * 3 + 1], bonds[4 * 3 + 2] = 1, -1, 1
        spins = [1] * 60
        spins[0] = spins[15] = -1
        row = [0] * 7 + [1 << 62] * 6
        data = struct.pack("<6I180b", 3, 3, 4, 5, 1, 2, *bonds)
        data += struct.pack("<4Q13q60b", 1, 2, 3, 4, *row, *spins)
        spins[0] = 1
        self.assertEqual(oracle(data)[32:], struct.pack("<qq60b", 6, 2, *spins))

    def test_two_full_flips_cancel_and_advance_rng(self):
        data = struct.pack("<6I", 2, 3, 3, 1, 1, 2) + bytes(18)
        data += struct.pack("<4Q9q9b", 1, 2, 3, 4, *([1 << 62] * 9), *([1] * 9))
        after_eighteen = (
            0xE8C9ABB8E29616D4,
            0xDAEEF053B448D8B4,
            0xCC9A22B7B6128FE5,
            0x08DF2EC73BA4F97E,
        )
        expected = struct.pack("<4Qqq9b", *after_eighteen, 0, 0, *([1] * 9))
        self.assertEqual(oracle(data), expected)

    def test_zero_sweeps_preserve_each_unaligned_system(self):
        data = make_case((3, 3, 3), 3, 0, "gibbs", 2.0, 9)
        self.assertEqual(struct.unpack_from("<6I", data), (3, 3, 3, 3, 3, 0))
        expected = bytearray()
        for record in struct.iter_unpack("<32s104x27s", data[24 + 81 :]):
            state, spins = record
            expected.extend(state + bytes(16) + spins)
        self.assertEqual(len(expected), 3 * (32 + 16 + 27))
        self.assertEqual(oracle(data), expected)

    def test_generated_tables_and_independent_systems(self):
        for rule in ("metropolis", "gibbs"):
            with self.subTest(rule=rule):
                args = ((3, 4), 4, 5, rule, 1.25, 17)
                data = make_case(*args)
                self.assertEqual(make_case(*args), data)
                self.assertEqual(set(struct.unpack_from("<24b", data, 24)), {-1, 0, 1})
                row = struct.unpack_from("<9q", data, 24 + 24 + 32)
                for gain, threshold in zip(range(-4, 5), row):
                    odds = math.exp(2 * gain / 1.25)
                    p = min(odds, 1) if rule == "metropolis" else odds / (1 + odds)
                    self.assertAlmostEqual(threshold / (1 << 62), p, places=14)
                # Changing K leaves the shared bonds and first stream unchanged.
                solo = make_case((3, 4), 1, 5, rule, 1.25, 17)
                output = oracle(data)
                self.assertEqual(output[:60], oracle(solo))
                records = struct.iter_unpack("<32s16x12x", output)
                self.assertEqual(len(set(records)), 4)


if __name__ == "__main__":
    unittest.main()
