import json
import struct
import unittest
from decimal import Decimal, localcontext
from fractions import Fraction

if __package__:
    from .balance import balance_bounds
else:
    from balance import balance_bounds

N = 1 << 62


class BalanceTests(unittest.TestCase):
    def test_saturation_and_signed_count(self):
        table = [N // 4, -1, 17, (1 << 63) - 1, N // 2]
        result = json.loads(json.dumps(balance_bounds(table, 2.0)))
        first, second = result["pairs"]
        self.assertEqual((first["minus"], first["plus"]), (0, N))
        self.assertEqual((first["sign"], second["sign"]), (-1, 1))
        with localcontext() as ctx:
            ctx.prec = 110
            expected = [-Decimal(-1).exp(), Decimal("0.25") - Decimal(-2).exp() / 2]
        for pair, value in zip(result["pairs"], expected, strict=True):
            self.assertLess(Fraction(pair["lo"]), value)
            self.assertGreater(Fraction(pair["hi"]), value)
        self.assertEqual(Fraction(result["max_abs_upper"]), -Fraction(first["lo"]))

    def test_one_draw_changes_sign_at_binary32_temperature(self):
        t = struct.unpack("<f", struct.pack("<f", 0.7))[0]
        with localcontext() as ctx:
            ctx.prec = 110
            weight = (-2 / Decimal.from_float(t)).exp()
            threshold = int(weight * N)
        for count, sign in [(threshold, -1), (threshold + 1, 1)]:
            result = balance_bounds([0, count, 0, N, 0], t)
            pair = result["pairs"][0]
            self.assertEqual(Fraction(result["temperature"]), Fraction(t))
            self.assertEqual(pair["sign"], sign)
            expected = Fraction(count, N) - Fraction(weight)
            self.assertLess(Fraction(pair["lo"]), expected)
            self.assertGreater(Fraction(pair["hi"]), expected)

    def test_forbidden_moves_and_underflow(self):
        table = [0, 1, 0, 0, N, N, N, 0, 0]
        r = balance_bounds(table, 1 / 32)
        a, b, c, d = r["pairs"]
        self.assertTrue(-Fraction(1, N) < Fraction(a["lo"]) < Fraction(a["hi"]) < 0)
        self.assertLess(Fraction(b["hi"]), 0)
        self.assertEqual((c["lo"], c["hi"]), (str(Fraction(1, N)),) * 2)
        self.assertEqual((d["lo"], d["hi"], d["sign"]), ("0", "0", 0))
        # Even when exp(-2/T) would underflow binary64, it is strictly positive.
        cold = balance_bounds(table, 1 / 1024)["pairs"][0]
        self.assertLess(Fraction(cold["lo"]), 0)
        self.assertEqual((cold["hi"], cold["sign"]), ("0", -1))

    def test_invalid_input(self):
        for t in (0.0, -1.0, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                balance_bounds([0] * 9, t)
        for row in ([0] * 8, [0] * 4 + [1 << 63], [0] * 4 + [0.5]):
            with self.assertRaises(ValueError):
                balance_bounds(row, 1.0)


if __name__ == "__main__":
    unittest.main()
