"""Single-site balance intervals for a supplied unit-coupling lookup row."""

from fractions import Fraction

_DRAWS = 1 << 62
_BITS = 256
_SCALE = 1 << _BITS


def _weight_bounds(x: Fraction) -> tuple[Fraction, Fraction]:
    """Strictly enclose exp(-x) for x > 0 using only rational arithmetic."""
    if x >= _BITS:
        # e > 2. Avoid Taylor work or enormous denominators at very low T.
        return Fraction(0), Fraction(1, _SCALE)

    squares = 0
    while x > 1:
        x /= 2
        squares += 1

    term = total = Fraction(1)
    for k in range(1, 61):
        term *= x / k
        total += term
    # The first omitted term is x^61/61! and later ratios are at most 1/62.
    tail_bound = 2 * term * x / 61
    # Reciprocation swaps endpoints. Round outwards on each squaring.
    lo = _SCALE // (total + tail_bound)
    hi = -(-_SCALE // total)
    for _ in range(squares):
        lo = lo * lo // _SCALE
        hi = -(-hi * hi // _SCALE)
    return Fraction(lo, _SCALE), Fraction(hi, _SCALE)


def balance_bounds(thresholds: list[int], temperature: float) -> dict:
    """Check all g > 0 in a row indexed by gain + 2d, using the exact input T.

    For a uniform draw in [0, 2^62), minus/plus count accepted draws at -g/+g.
    Dividing the net uphill flux by the lower-energy state's Boltzmann mass
    gives p(-g) - exp(-2g/T) p(+g), enclosed by rational strings lo and hi.
    Sign is null if unresolved. Gain zero balances against itself. This checks
    the lookup only, independent of gain reachability, PRNG or sweep order.
    """
    if not 0 < temperature < float("inf"):
        raise ValueError("expected positive finite temperature")
    if len(thresholds) < 5 or len(thresholds) % 4 != 1:
        raise ValueError("expected a row of 4d + 1 thresholds")
    if any(type(t) is not int or not -(1 << 63) <= t < (1 << 63) for t in thresholds):
        raise ValueError("expected signed 64-bit integer thresholds")

    t = Fraction(temperature)
    counts = [min(_DRAWS, max(0, threshold)) for threshold in thresholds]
    offset = len(counts) // 2
    pairs = []
    max_abs_upper = Fraction(0)
    for g in range(1, offset + 1):
        minus, plus = counts[offset - g], counts[offset + g]
        weight_lo, weight_hi = _weight_bounds(2 * g / t)
        lo = (minus - weight_hi * plus) / _DRAWS
        hi = (minus - weight_lo * plus) / _DRAWS
        max_abs_upper = max(max_abs_upper, -lo, hi)
        # With plus > 0 the bounds are strict even if an endpoint is zero.
        sign = None
        if minus == plus == 0:
            sign = 0
        elif lo >= 0:
            sign = 1
        elif hi <= 0:
            sign = -1
        pairs.append(
            dict(g=g, minus=minus, plus=plus, lo=str(lo), hi=str(hi), sign=sign)
        )
    return dict(
        temperature=str(t),
        draws=_DRAWS,
        pairs=pairs,
        max_abs_upper=str(max_abs_upper),
    )
