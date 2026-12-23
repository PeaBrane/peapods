"""Shared binary inputs and a small-lattice scalar reference for the sweep pilot."""

import math
import random
import struct
from itertools import product

_HEADER = struct.Struct("<6I")
_STATE = struct.Struct("<4Q")
_MASK = (1 << 64) - 1


def boundary_case():
    """Two zero-field systems. Only the second should accept the first draw."""
    data = struct.pack("<6I", 2, 3, 3, 1, 2, 1) + bytes(18)
    for threshold in (2880, 2881):
        row = [0] * 9
        row[4] = threshold
        data += struct.pack("<4Q9q9b", 1, 2, 3, 4, *row, *([1] * 9))
    return data


def _threshold(rule: str, gain: int, temperature: float) -> int:
    # Evaluate only nonpositive exponentials, including at very low temperatures.
    weight = math.exp(-2 * abs(gain) / temperature)
    if rule == "metropolis":
        probability = weight if gain < 0 else 1.0
    else:
        probability = (weight if gain < 0 else 1.0) / (1.0 + weight)
    return int(probability * (1 << 62))


def make_case(
    shape: tuple[int, ...],
    systems: int,
    sweeps: int,
    rule: str,
    temperature: float,
    seed: int,
) -> bytes:
    """Freeze inputs once for all kernels, sharing bonds and temperature.

    Python's Random supplies the initial spins, bonds and explicit xoshiro states.
    The lookup uses binary64 math and caps Metropolis probabilities at one.
    Production uses domain-separated seeds and binary32 lookup construction.
    """
    ndim = len(shape)
    if ndim not in (2, 3) or not all(3 <= n <= 256 for n in shape):
        raise ValueError("expected two or three dimensions of length 3..256")
    if not (1 <= systems <= 4 and 0 <= sweeps <= 100_000):
        raise ValueError("expected 1..4 systems and 0..100000 sweeps")
    if rule not in ("metropolis", "gibbs"):
        raise ValueError("expected metropolis or gibbs")
    if not (math.isfinite(temperature) and temperature > 0):
        raise ValueError("expected positive finite temperature")

    dims = (*shape, 1) if ndim == 2 else shape
    data = bytearray(_HEADER.pack(ndim, *dims, systems, sweeps))
    rng = random.Random(seed)
    size = math.prod(shape)
    # 0xff encodes -1 in the signed byte arrays.
    data.extend(rng.choice((0xFF, 0, 1)) for _ in range(size * ndim))
    gains = range(-2 * ndim, 2 * ndim + 1)
    row = struct.pack(
        f"<{len(gains)}q", *(_threshold(rule, g, temperature) for g in gains)
    )
    for _ in range(systems):
        data.extend(rng.randbytes(_STATE.size))
        data.extend(row)
        data.extend(rng.choice((0xFF, 1)) for _ in range(size))
    return bytes(data)


def _rotl(word: int, bits: int) -> int:
    return ((word << bits) | (word >> (64 - bits))) & _MASK


def _next_u64(state: list[int]) -> int:
    """Advance xoshiro256** from its four raw words."""
    a, b, c, d = state
    state[:] = a ^ d ^ b, b ^ c ^ a, c ^ a ^ ((b << 17) & _MASK), _rotl(d ^ b, 45)
    return (_rotl((5 * b) & _MASK, 7) * 9) & _MASK


def _geometry(shape, bonds):
    # Enumerate each forward edge once. The local field uses both incidences.
    coords = product(*(range(n) for n in shape))
    index = {point: i for i, point in enumerate(coords)}
    edges = []
    neighbors = [[] for _ in index]
    for point, i in index.items():
        for axis, length in enumerate(shape):
            coupling = bonds[i * len(shape) + axis]
            if not coupling:
                continue
            target = list(point)
            target[axis] = (target[axis] + 1) % length
            j = index[tuple(target)]
            edges.append((i, j, coupling))
            neighbors[i].append((j, coupling))
            neighbors[j].append((i, coupling))
    return edges, neighbors


def _totals(spins, edges):
    interaction = sum(bond * spins[i] * spins[j] for i, j, bond in edges)
    return interaction, sum(spins)


def gauge_transform(
    data: bytes, output: bytes, signs: list[int]
) -> tuple[bytes, bytes]:
    """Predict a second trajectory without rerunning the acceptance logic."""
    ndim, d0, d1, d2, systems, _ = _HEADER.unpack_from(data)
    shape = (d0, d1, d2)[:ndim]
    size = math.prod(shape)
    if len(signs) != size or any(s not in (-1, 1) for s in signs):
        raise ValueError("one sign per site required")
    changed, predicted = bytearray(data), bytearray(output)
    src, dst = memoryview(changed).cast("b"), memoryview(predicted).cast("b")
    for axis, extent in enumerate(shape):
        stride = math.prod(shape[axis + 1 :])
        for i in range(size):
            coord = (i // stride) % extent
            j = i + stride if coord + 1 < extent else i - (extent - 1) * stride
            src[_HEADER.size + i * ndim + axis] *= signs[i] * signs[j]
    cursor = _HEADER.size + size * ndim
    for system in range(systems):
        cursor += _STATE.size + 8 * (4 * ndim + 1)
        end = system * (_STATE.size + 16 + size) + _STATE.size + 16
        delta_m = 0
        for i, sign in enumerate(signs):
            src[cursor + i] *= sign
            dst[end + i] *= sign
            delta_m += dst[end + i] - src[cursor + i]
        struct.pack_into("<q", predicted, end - 8, delta_m)
        cursor += size
    return bytes(changed), bytes(predicted)


def oracle(data: bytes) -> bytes:
    """Run trusted small fixtures one system at a time, checking every sweep."""
    ndim, d0, d1, d2, systems, sweeps = _HEADER.unpack_from(data)
    shape = (d0, d1, d2)[:ndim]
    size = math.prod(shape)
    signed = memoryview(data).cast("b")
    cursor = _HEADER.size + size * ndim
    edges, neighbors = _geometry(shape, signed[_HEADER.size : cursor])
    row = struct.Struct(f"<{4 * ndim + 1}q")
    output = bytearray()
    for system in range(systems):
        state = list(_STATE.unpack_from(data, cursor))
        cursor += _STATE.size
        thresholds = row.unpack_from(data, cursor)
        cursor += row.size
        spins = list(signed[cursor : cursor + size])
        cursor += size
        initial_interaction, initial_m = _totals(spins, edges)
        delta_interaction = delta_m = 0
        for sweep in range(sweeps):
            for i, incident in enumerate(neighbors):
                field = sum(bond * spins[j] for j, bond in incident)
                gain = -spins[i] * field
                draw = _next_u64(state) >> 2
                if draw < thresholds[gain + 2 * ndim]:
                    spins[i] = -spins[i]
                    delta_interaction += 2 * gain
                    delta_m += 2 * spins[i]
            expected = initial_interaction + delta_interaction, initial_m + delta_m
            if _totals(spins, edges) != expected:
                raise AssertionError(f"observable mismatch at {system=}, {sweep=}")
        output.extend(struct.pack("<4Qqq", *state, delta_interaction, delta_m))
        output.extend(struct.pack(f"<{size}b", *spins))
    if cursor != len(data):
        raise ValueError("fixture length mismatch")
    return bytes(output)
