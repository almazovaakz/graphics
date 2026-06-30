"""Small vector helpers built on NumPy 3-element float arrays.

We represent points, directions and colors as np.ndarray of shape (3,).
These helpers keep the rest of the code readable.
"""

import numpy as np


def vec(x, y, z):
    """Build a 3-element float64 vector (point, direction, or color)."""
    return np.array([x, y, z], dtype=np.float64)


def normalize(v):
    """Return v scaled to unit length.

    Guards against the zero vector (length 0) by returning it unchanged,
    so we never divide by zero.
    """
    n = np.linalg.norm(v)
    if n == 0:
        return v
    return v / n


def reflect(d, n):
    """Reflect incoming direction d about surface normal n.

    Both d and n should be unit vectors. Returns r = d - 2(d·n)n.
    """
    return d - 2.0 * np.dot(d, n) * n


def clamp01(v):
    """Clamp every component into the [0, 1] range (e.g. for colors)."""
    return np.clip(v, 0.0, 1.0)
