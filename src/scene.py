"""A scene is a collection of objects plus lights and a background color."""

import numpy as np

from src.constants import EPS
from src.vec import vec


class Scene:
    """Everything the renderer needs to trace a ray: geometry and lighting.

    Holds the list of objects to intersect, the lights that illuminate them,
    a background color for rays that hit nothing, and a global ambient light
    that is scaled per-material by its ambient coefficient.
    """

    def __init__(self, objects=None, lights=None, background=None,
                 ambient_light=None):
        self.objects = objects or []
        self.lights = lights or []
        # Color returned for rays that miss every object (the "sky").
        self.background = background if background is not None else vec(0, 0, 0)
        # Global ambient term multiplied by each material's ambient coeff.
        self.ambient_light = (ambient_light if ambient_light is not None
                              else vec(1, 1, 1))

    def closest_hit(self, ray, t_min, t_max=np.inf):
        """Return the nearest Hit among all objects, or None."""
        best = None
        closest = t_max
        for obj in self.objects:
            hit = obj.intersect(ray, t_min, closest)
            if hit is not None:
                closest = hit.t
                best = hit
        return best

    def in_shadow(self, point, normal, light_dir, light_dist):
        """True if anything blocks `point` from a light along light_dir.

        The shadow ray starts slightly off the surface ALONG THE NORMAL so the
        surface never shadows itself (prevents shadow acne at grazing angles).
        """
        from src.ray import Ray
        offset_origin = point + normal * EPS
        shadow_ray = Ray(offset_origin, light_dir)
        hit = self.closest_hit(shadow_ray, 0.0, light_dist)
        return hit is not None
