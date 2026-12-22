"""Real spherical harmonics (ACN order, N3D) and their rotation, for any ambisonic order."""
from math import factorial

import numpy as np

# Rows: our front, left and up axes, written in Habitat world coordinates (x, y up, z).
HABITAT_TO_RIR = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], dtype=float)


def order_of(channels):
    order = round(channels ** 0.5) - 1
    if order < 0 or (order + 1) ** 2 != channels:
        raise ValueError(f'{channels} channels is not a full ambisonic order')
    return order


def acn_degrees(order):
    """Degree l of every ACN channel: 0, 1, 1, 1, 2, ..."""
    return np.array([l for l in range(order + 1) for _ in range(2 * l + 1)])


def sh_n3d(order, directions):
    """N3D spherical harmonics, [channels, directions], for vectors (x front, y left, z up).

    Ambisonic convention, without the Condon-Shortley phase: channels 1-3 are
    sqrt(3) times y, z, x.
    """
    v = np.atleast_2d(np.asarray(directions, dtype=float))
    x, y, z = (v / np.linalg.norm(v, axis=1, keepdims=True)).T
    # Legendre functions divided by cos(elevation)^m; the factor is put back by `plane`.
    p = {}
    for m in range(order + 1):
        p[m, m] = np.full_like(z, np.prod(np.arange(1, 2 * m, 2), initial=1.0))
        for l in range(m + 1, order + 1):
            before = p[l - 2, m] if l - 2 >= m else 0
            p[l, m] = ((2 * l - 1) * z * p[l - 1, m] - (l + m - 1) * before) / (l - m)
    out = np.empty(((order + 1) ** 2, len(z)))
    for l in range(order + 1):
        for m in range(-l, l + 1):
            a = abs(m)
            norm = np.sqrt((2 * l + 1) * (2 if m else 1) * factorial(l - a) / factorial(l + a))
            plane = (x + 1j * y) ** a     # cos(elevation)^a * exp(i a azimuth)
            out[l * l + l + m] = norm * p[l, a] * (plane.imag if m < 0 else plane.real)
    return out


def rotation(order, matrix):
    """[channels, channels] matrix that turns a sound field: a source at v moves to matrix @ v."""
    n = 200
    k = np.arange(n) + 0.5
    z, azimuth = 1 - 2 * k / n, np.pi * (1 + 5 ** 0.5) * k
    r = np.sqrt(1 - z ** 2)
    v = np.stack([r * np.cos(azimuth), r * np.sin(azimuth), z], axis=1)
    out = np.linalg.lstsq(sh_n3d(order, v).T, sh_n3d(order, v @ np.asarray(matrix).T).T, rcond=None)[0].T
    out[np.abs(out) < 1e-12] = 0
    return out
