"""Light sources used by the Phong shading model."""


class PointLight:
    """An omnidirectional light located at a single point in space.

    It emits `color` (RGB in 0..1) scaled by `intensity`. The shader uses
    the direction from a surface to `position` for the diffuse and specular
    terms, and casts a shadow ray toward `position` to test for occlusion.
    """

    def __init__(self, position, color, intensity=1.0):
        self.position = position    # world-space location, np.array (3,)
        self.color = color          # light color, np.array (3,) in 0..1
        self.intensity = intensity  # scalar brightness multiplier
