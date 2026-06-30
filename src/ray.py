"""Ray and intersection record types."""

from src.vec import normalize


class Ray:
    """A ray with an origin point and a unit direction."""

    __slots__ = ("origin", "direction")

    def __init__(self, origin, direction):
        self.origin = origin
        self.direction = normalize(direction)

    def at(self, t):
        """Point along the ray at distance t."""
        return self.origin + t * self.direction


class Hit:
    """Records an intersection between a ray and an object.

    t        - distance along the ray
    point    - world-space hit point
    normal   - unit surface normal at the hit (faces against the ray)
    material - the surface material at the hit
    """

    __slots__ = ("t", "point", "normal", "material")

    def __init__(self, t, point, normal, material):
        self.t = t
        self.point = point
        self.normal = normal
        self.material = material
