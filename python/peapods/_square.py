"""Common square geometry for exact and sampled observables."""

from numbers import Integral


def _lattice(shape, boundary):
    height, width = shape
    if any(not isinstance(n, Integral) or n < 2 for n in (height, width)):
        raise ValueError("shape must contain two integers >= 2")
    if boundary not in ("open", "periodic"):
        raise ValueError("boundary must be 'open' or 'periodic'")
    return int(height), int(width), boundary == "periodic"


def _marks(points, height, width):
    marks = []
    for row, col in () if points is None else points:
        if len(marks) == 9:
            raise ValueError("at most 9 marked points are supported")
        if not (
            isinstance(row, Integral)
            and not isinstance(row, bool)
            and isinstance(col, Integral)
            and not isinstance(col, bool)
            and 0 <= row < height
            and 0 <= col < width
        ):
            raise ValueError("points must be in-bounds (row, column) pairs")
        marks.append(int(row) * width + int(col))
    return marks
