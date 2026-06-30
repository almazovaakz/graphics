"""Phong material description.

Holds the surface color plus the coefficients used by the Phong
lighting model and a reflectivity term used for recursive reflections.
"""

from src.vec import vec


class Material:
    """Surface appearance parameters for the Phong lighting model.

    The three coefficients weight the terms of the Phong sum:
      - ambient (ka):  constant base light, fakes indirect illumination
      - diffuse (kd):  matte, view-independent shading (Lambert)
      - specular (ks): the bright highlight, tightened by `shininess`
    `shininess` is the specular exponent: larger = smaller, sharper
    highlight. `reflectivity` blends in a recursive mirror reflection
    (0 = matte, 1 = perfect mirror).
    """

    __slots__ = ("color", "ambient", "diffuse", "specular", "shininess",
                 "reflectivity")

    def __init__(self, color, ambient=0.1, diffuse=0.9, specular=0.5,
                 shininess=50.0, reflectivity=0.0):
        self.color = color              # base color, np.array (3,) in 0..1
        self.ambient = ambient          # ambient coefficient
        self.diffuse = diffuse          # diffuse coefficient
        self.specular = specular        # specular coefficient
        self.shininess = shininess      # Phong specular exponent
        self.reflectivity = reflectivity  # 0 = matte, 1 = perfect mirror


def matte(color):
    """A dull, non-reflective surface (uses the default Phong coefficients)."""
    return Material(color, reflectivity=0.0)


def shiny(color, reflectivity=0.4):
    """A glossy surface: stronger, tighter highlight plus mirror reflection."""
    return Material(color, specular=0.8, shininess=120.0,
                    reflectivity=reflectivity)
