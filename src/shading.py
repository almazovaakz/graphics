"""Phong lighting model with shadow rays.

Color = ambient + sum over lights of (diffuse + specular), where lights
that are occluded contribute nothing (hard shadows).
"""

import numpy as np

from src.ray import Ray
from src.vec import normalize, reflect
from src.constants import EPS

MAX_DEPTH = 5


def phong(scene, hit, ray):
    """Compute the Phong-shaded color at a hit point (no reflections)."""
    m = hit.material
    n = hit.normal
    # Direction from the surface back toward the camera/eye.
    view_dir = normalize(-ray.direction)

    # Ambient term: constant base illumination.
    color = m.ambient * scene.ambient_light * m.color

    for light in scene.lights:
        to_light = light.position - hit.point
        light_dist = np.linalg.norm(to_light)
        light_dir = to_light / light_dist

        # Skip this light if something blocks the path to it.
        if scene.in_shadow(hit.point, n, light_dir, light_dist):
            continue

        radiance = light.color * light.intensity

        # Diffuse (Lambert): proportional to cos angle between n and light.
        n_dot_l = np.dot(n, light_dir)
        if n_dot_l > 0:
            color = color + m.diffuse * n_dot_l * radiance * m.color

            # Specular (Phong): reflect light about normal, compare to view.
            r = reflect(-light_dir, n)
            r_dot_v = np.dot(r, view_dir)
            if r_dot_v > 0:
                spec = m.specular * (r_dot_v ** m.shininess)
                color = color + spec * radiance

    return color


def ray_color(scene, ray, depth=0):
    """Trace a ray and return its color, recursing for reflections.

    Combines local Phong shading with a reflected ray weighted by the
    material's reflectivity, up to MAX_DEPTH bounces.
    """
    hit = scene.closest_hit(ray, EPS)
    if hit is None:
        return scene.background

    local = phong(scene, hit, ray)

    refl = hit.material.reflectivity
    if refl > 0 and depth < MAX_DEPTH:
        reflect_dir = reflect(ray.direction, hit.normal)
        reflect_ray = Ray(hit.point, reflect_dir)
        reflected = ray_color(scene, reflect_ray, depth + 1)
        # Blend: matte part keeps local color, mirror part shows reflection.
        local = (1.0 - refl) * local + refl * reflected

    return local
