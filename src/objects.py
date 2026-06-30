"""Scene primitives and their ray-intersection logic."""

import numpy as np

from src.constants import EPS
from src.ray import Hit
from src.vec import normalize


class Sphere:
    """A sphere defined by a center, radius, and surface material."""

    def __init__(self, center, radius, material):
        self.center = center
        self.radius = float(radius)
        self.material = material

    def intersect(self, ray, t_min=EPS, t_max=np.inf):
        """Find where the ray enters/exits this sphere.

        Derivation: a point on the ray is p(t) = o + t*d. It lies on the
        sphere when |p(t) - c|^2 = r^2. Substituting and expanding gives a
        quadratic in t:

            (d·d) t^2 + 2 (oc·d) t + (oc·oc - r^2) = 0,   where oc = o - c

        We match this to a*t^2 + 2*half_b*t + c = 0 (using the "half b"
        form, which drops the factor of 2 from the usual quadratic formula
        and is slightly cheaper). The discriminant `disc` tells us how many
        real roots exist:
            disc < 0  -> ray misses the sphere
            disc >= 0 -> two roots t = (-half_b -+ sqrt(disc)) / a, the
                         entry and exit distances.
        Returns a Hit for the nearest root within [t_min, t_max], else None.
        """
        oc = ray.origin - self.center
        # a = d·d = 1 because direction is normalized, but keep it explicit.
        a = np.dot(ray.direction, ray.direction)
        half_b = np.dot(oc, ray.direction)
        c = np.dot(oc, oc) - self.radius * self.radius
        disc = half_b * half_b - a * c
        if disc < 0:
            return None

        sqrt_d = np.sqrt(disc)
        # Try the nearer (entry) root first, then the farther (exit) root;
        # the nearer one may be behind the ray origin or past t_max.
        for t in ((-half_b - sqrt_d) / a, (-half_b + sqrt_d) / a):
            if t_min <= t <= t_max:
                point = ray.at(t)
                # Outward normal is the unit vector from center to the hit.
                outward_normal = normalize(point - self.center)
                # Flip to face against the incoming ray (handles rays inside
                # the sphere, e.g. from recursive reflections).
                if np.dot(outward_normal, ray.direction) > 0:
                    outward_normal = -outward_normal
                return Hit(t, point, outward_normal, self.material)
        return None


class Plane:
    """An infinite plane defined by a point and a normal."""

    def __init__(self, point, normal, material):
        self.point = point
        self.normal = normalize(normal)
        self.material = material

    def intersect(self, ray, t_min=EPS, t_max=np.inf):
        """Find where the ray crosses the plane.

        A point lies on the plane when (p - point)·normal = 0. Substituting
        p(t) = o + t*d and solving for t gives:

            t = ((point - o)·normal) / (d·normal)

        The denominator d·normal is the cosine of the angle between the ray
        and the plane normal; when it is ~0 the ray is parallel to the plane
        and never meets it.
        """
        denom = np.dot(self.normal, ray.direction)
        if abs(denom) < 1e-8:
            return None  # ray parallel to plane
        t = np.dot(self.point - ray.origin, self.normal) / denom
        if not (t_min <= t <= t_max):
            return None
        point = ray.at(t)
        # Flip the normal to face the camera if we hit the plane's back side,
        # so shading is correct from either side.
        n = self.normal if denom < 0 else -self.normal
        return Hit(t, point, n, self.material)
