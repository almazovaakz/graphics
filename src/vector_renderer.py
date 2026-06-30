"""Fully NumPy-vectorized whole-image ray tracer.

This module renders the entire image by operating on arrays of rays at
once (shape (N, 3)) instead of tracing one ray at a time. It reproduces
the same image as the scalar renderer (`render_parallel(..., trace=ray_color)`)
to within rounding, replicating the Phong lighting model from `src.shading`
exactly: ambient + per-light diffuse/specular with shadow rays, plus
iterative reflections blended by `material.reflectivity` up to MAX_DEPTH.

Public API:
    render_vectorized(scene, camera, width, height, samples=1) -> (H, W, 3)
"""

import os
import sys
import time

import numpy as np

# Allow running as `python src/vector_renderer.py` from the project root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.constants import EPS
from src.objects import Plane, Sphere

MAX_DEPTH = 5


def _normalize_rows(v):
    """Return v with each row scaled to unit length (zero rows left alone)."""
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return v / norms


def _gather_materials(objects):
    """Stack per-object material fields into arrays indexed by object index.

    Returns a dict of arrays of shape (K,) or (K, 3) where K = len(objects).
    """
    return {
        "color": np.array([o.material.color for o in objects], dtype=np.float64),
        "ambient": np.array([o.material.ambient for o in objects], dtype=np.float64),
        "diffuse": np.array([o.material.diffuse for o in objects], dtype=np.float64),
        "specular": np.array([o.material.specular for o in objects], dtype=np.float64),
        "shininess": np.array([o.material.shininess for o in objects], dtype=np.float64),
        "reflectivity": np.array([o.material.reflectivity for o in objects], dtype=np.float64),
    }


def _sphere_candidate_t(obj, O, D, t_min):
    """Nearest sphere-intersection t > t_min for each ray (inf where none).

    Mirrors Sphere.intersect: solve the quadratic and take the nearest root
    in range (entry root first, then exit root).
    """
    oc = O - obj.center
    a = np.einsum("ij,ij->i", D, D)  # = 1 for unit D, kept explicit
    half_b = np.einsum("ij,ij->i", oc, D)
    c = np.einsum("ij,ij->i", oc, oc) - obj.radius * obj.radius
    disc = half_b * half_b - a * c
    valid = disc >= 0.0
    sqrt_d = np.sqrt(np.where(valid, disc, 0.0))
    t0 = (-half_b - sqrt_d) / a
    t1 = (-half_b + sqrt_d) / a
    t = np.full(O.shape[0], np.inf)
    # Prefer the nearer root if it is in range, else the farther root.
    use1 = valid & (t1 >= t_min)
    t = np.where(use1, t1, t)
    use0 = valid & (t0 >= t_min)
    t = np.where(use0, t0, t)
    return t


def _plane_candidate_t(obj, O, D, t_min):
    """Nearest plane-intersection t >= t_min for each ray (inf where none)."""
    denom = D @ obj.normal
    parallel = np.abs(denom) < 1e-8
    safe_denom = np.where(parallel, 1.0, denom)
    t = ((obj.point - O) @ obj.normal) / safe_denom
    bad = parallel | (t < t_min)
    return np.where(bad, np.inf, t)


def _candidate_t(obj, O, D, t_min):
    if isinstance(obj, Sphere):
        return _sphere_candidate_t(obj, O, D, t_min)
    return _plane_candidate_t(obj, O, D, t_min)


def _closest_hit_batch(scene, O, D, t_min=EPS):
    """Nearest-hit data for a batch of rays.

    Returns (best_t, best_obj, point, normal):
      best_t   (N,)   distance to nearest hit (inf for misses)
      best_obj (N,)   index into scene.objects (-1 for misses)
      point    (N,3)  world-space hit point (undefined for misses)
      normal   (N,3)  unit normal, flipped to face against D (undefined misses)
    """
    n_rays = O.shape[0]
    best_t = np.full(n_rays, np.inf)
    best_obj = np.full(n_rays, -1, dtype=np.int64)

    for k, obj in enumerate(scene.objects):
        t = _candidate_t(obj, O, D, t_min)
        better = t < best_t
        best_t = np.where(better, t, best_t)
        best_obj = np.where(better, k, best_obj)

    point = np.zeros((n_rays, 3))
    normal = np.zeros((n_rays, 3))
    hit = best_t < np.inf
    point[hit] = O[hit] + best_t[hit, None] * D[hit]

    # Compute normals per object for the rays whose nearest hit is that object.
    for k, obj in enumerate(scene.objects):
        sel = hit & (best_obj == k)
        if not np.any(sel):
            continue
        if isinstance(obj, Sphere):
            nrm = _normalize_rows(point[sel] - obj.center)
        else:  # Plane
            nrm = np.broadcast_to(obj.normal, (np.count_nonzero(sel), 3)).copy()
        # Flip to face against the incoming ray direction.
        facing = np.einsum("ij,ij->i", nrm, D[sel])
        nrm[facing > 0] *= -1.0
        normal[sel] = nrm

    return best_t, best_obj, point, normal


def _occluded_batch(scene, O, D, max_dist):
    """True where any object blocks the ray within (0, max_dist] per ray.

    Mirrors Scene.in_shadow / closest_hit with t_min=0.0, t_max=light_dist.
    """
    occ = np.zeros(O.shape[0], dtype=bool)
    for obj in scene.objects:
        if isinstance(obj, Sphere):
            oc = O - obj.center
            a = np.einsum("ij,ij->i", D, D)
            half_b = np.einsum("ij,ij->i", oc, D)
            c = np.einsum("ij,ij->i", oc, oc) - obj.radius * obj.radius
            disc = half_b * half_b - a * c
            valid = disc >= 0.0
            sqrt_d = np.sqrt(np.where(valid, disc, 0.0))
            t0 = (-half_b - sqrt_d) / a
            t1 = (-half_b + sqrt_d) / a
            in0 = valid & (t0 >= 0.0) & (t0 <= max_dist)
            in1 = valid & (t1 >= 0.0) & (t1 <= max_dist)
            occ |= in0 | in1
        else:  # Plane
            denom = D @ obj.normal
            parallel = np.abs(denom) < 1e-8
            safe_denom = np.where(parallel, 1.0, denom)
            t = ((obj.point - O) @ obj.normal) / safe_denom
            occ |= (~parallel) & (t >= 0.0) & (t <= max_dist)
    return occ


def _phong_batch(scene, mats, point, normal, oi, D):
    """Vectorized Phong shading (no reflections) for a batch of hits.

    point, normal, D: (M, 3); oi: (M,) object indices. Returns (M, 3) color.
    """
    color = np.array(mats["color"])[oi]
    ka = mats["ambient"][oi][:, None]
    kd = mats["diffuse"][oi][:, None]
    ks = mats["specular"][oi][:, None]
    shin = mats["shininess"][oi]

    view_dir = -D  # D is unit, so -D is the unit view direction

    # Ambient term.
    out = ka * scene.ambient_light[None, :] * color

    for light in scene.lights:
        to_light = light.position[None, :] - point
        light_dist = np.linalg.norm(to_light, axis=1)
        safe_dist = np.where(light_dist == 0.0, 1.0, light_dist)
        light_dir = to_light / safe_dist[:, None]

        # Shadow rays from the offset surface point toward the light.
        shadow_origin = point + normal * EPS
        occluded = _occluded_batch(scene, shadow_origin, light_dir, light_dist)
        vis = ~occluded

        radiance = light.color * light.intensity  # (3,)

        n_dot_l = np.einsum("ij,ij->i", normal, light_dir)
        diff_mask = vis & (n_dot_l > 0.0)

        # Diffuse (Lambert).
        diff = kd * np.maximum(n_dot_l, 0.0)[:, None] * radiance[None, :] * color
        out += np.where(diff_mask[:, None], diff, 0.0)

        # Specular (Phong): r = reflect(-light_dir, normal).
        r = -light_dir + 2.0 * n_dot_l[:, None] * normal
        r_dot_v = np.einsum("ij,ij->i", r, view_dir)
        spec_mask = diff_mask & (r_dot_v > 0.0)
        base = np.maximum(r_dot_v, 0.0)
        spec = (ks[:, 0] * (base ** shin))[:, None] * radiance[None, :]
        out += np.where(spec_mask[:, None], spec, 0.0)

    return out


def _trace_batch(scene, O, D):
    """Iteratively trace a batch of rays with reflections; return (N,3) color.

    Reproduces the scalar blend `local = (1-refl)*local + refl*reflected`
    via a per-ray throughput, looping up to MAX_DEPTH bounces. Only rays
    with reflective hits keep bouncing.
    """
    n_rays = O.shape[0]
    mats = _gather_materials(scene.objects)
    result = np.zeros((n_rays, 3))

    # Active set, tracked by index into `result` so we can compact each bounce.
    idx = np.arange(n_rays)
    O_a = O.copy()
    D_a = D.copy()
    T_a = np.ones((n_rays, 3))  # throughput (product of reflectivity so far)

    for depth in range(MAX_DEPTH + 1):
        if idx.size == 0:
            break

        best_t, best_obj, point, normal = _closest_hit_batch(scene, O_a, D_a)
        miss = best_t == np.inf
        hit = ~miss

        # Missed rays contribute the (throughput-weighted) background.
        if np.any(miss):
            result[idx[miss]] += T_a[miss] * scene.background[None, :]

        if not np.any(hit):
            break

        oi = best_obj[hit]
        local = _phong_batch(scene, mats, point[hit], normal[hit], oi, D_a[hit])

        refl = mats["reflectivity"][oi]
        can_recurse = (depth < MAX_DEPTH) & (refl > 0.0)

        # Terminal hits: add full (throughput-weighted) local color.
        term = ~can_recurse
        if np.any(term):
            hidx = idx[hit][term]
            result[hidx] += T_a[hit][term] * local[term]

        # Reflective hits: add the matte part, then continue the bounce.
        if np.any(can_recurse):
            rmask = can_recurse
            ridx = idx[hit][rmask]
            r_refl = refl[rmask][:, None]
            r_T = T_a[hit][rmask]
            r_local = local[rmask]
            r_point = point[hit][rmask]
            r_normal = normal[hit][rmask]
            r_D = D_a[hit][rmask]

            result[ridx] += r_T * (1.0 - r_refl) * r_local

            # Set up the next bounce for the reflective rays only.
            new_T = r_T * r_refl
            new_O = r_point
            d_dot_n = np.einsum("ij,ij->i", r_D, r_normal)[:, None]
            new_D = r_D - 2.0 * d_dot_n * r_normal

            idx = ridx
            O_a = new_O
            D_a = new_D
            T_a = new_T
        else:
            break

    return result


def render_vectorized(scene, camera, width, height, samples=1):
    """Return an (H, W, 3) float64 LINEAR image in 0..1, fully vectorized.

    `samples` is supersamples per pixel for anti-aliasing (a perfect square).
    The output matches the scalar renderer's sampling exactly: an n x n
    subgrid per pixel (n = round(sqrt(samples))) averaged together. The image
    is returned in linear space (the caller's to_uint8 applies gamma).
    """
    n = max(1, int(round(samples ** 0.5)))

    # Build all sample screen coordinates in (j, i, sj, si) order so the flat
    # result reshapes cleanly for averaging.
    js = np.arange(height)
    is_ = np.arange(width)
    sjs = np.arange(n)
    sis = np.arange(n)
    J, I, SJ, SI = np.meshgrid(js, is_, sjs, sis, indexing="ij")

    du = (SI + 0.5) / n
    dv = (SJ + 0.5) / n
    u = (2.0 * (I + du) / width - 1.0).ravel()
    v = (1.0 - 2.0 * (J + dv) / height).ravel()

    # Primary ray directions via the camera basis, then normalized.
    dirs = (camera.forward[None, :]
            + u[:, None] * camera.horizontal[None, :]
            + v[:, None] * camera.vertical[None, :])
    dirs = _normalize_rows(dirs)
    origins = np.broadcast_to(camera.eye, dirs.shape).copy()

    colors = _trace_batch(scene, origins, dirs)

    # Average the n*n subsamples per pixel back into the (H, W, 3) image.
    image = colors.reshape(height, width, n * n, 3).mean(axis=2)
    return image


if __name__ == "__main__":
    from src.camera import Camera
    from src.main import build_scene
    from src.renderer import render_parallel
    from src.shading import ray_color
    from src.vec import vec

    # --- Main render + sanity checks -------------------------------------
    w, h = 200, 150
    scene = build_scene()
    camera = Camera(eye=vec(0, 0.5, 1.5), look_at=vec(0, 0.1, -1),
                    up=vec(0, 1, 0), fov_deg=60.0, aspect=w / h)

    t0 = time.time()
    img = render_vectorized(scene, camera, w, h, samples=1)
    t_vec = time.time() - t0

    assert img.shape == (h, w, 3), f"bad shape {img.shape}"
    assert np.all(np.isfinite(img)), "non-finite values in image"
    assert img.min() >= 0.0 and img.max() <= 2.0, \
        f"values out of range [{img.min()}, {img.max()}]"

    # Not all background: there must be variety (object pixels present).
    bg = scene.background
    is_bg = np.all(np.isclose(img, bg[None, None, :], atol=1e-6), axis=2)
    frac_bg = is_bg.mean()
    assert frac_bg < 0.95, f"image looks all-background ({frac_bg:.2%})"

    # Check sphere colors appear (red/blue/green spheres are in the scene).
    flat = img.reshape(-1, 3)
    reddish = np.any((flat[:, 0] > 0.3) & (flat[:, 0] > flat[:, 2] + 0.1))
    greenish = np.any((flat[:, 1] > 0.3) & (flat[:, 1] > flat[:, 0] + 0.1))
    assert reddish and greenish, "expected sphere colors not found"

    print(f"[200x150] shape={img.shape} min={img.min():.4f} "
          f"max={img.max():.4f} background_frac={frac_bg:.2%}")
    print(f"[200x150] vectorized render: {t_vec:.3f}s")

    # --- Correctness: compare to scalar renderer on a tiny image ---------
    tw, th = 60, 45
    cam2 = Camera(eye=vec(0, 0.5, 1.5), look_at=vec(0, 0.1, -1),
                  up=vec(0, 1, 0), fov_deg=60.0, aspect=tw / th)

    img_vec = render_vectorized(scene, cam2, tw, th, samples=1)
    img_scalar = render_parallel(scene, cam2, tw, th, trace=ray_color, samples=1)

    diff = np.abs(img_vec - img_scalar)
    mad_per_channel = diff.reshape(-1, 3).mean(axis=0)
    mad = diff.mean()
    print(f"[60x45] mean abs diff per channel: "
          f"R={mad_per_channel[0]:.6f} "
          f"G={mad_per_channel[1]:.6f} "
          f"B={mad_per_channel[2]:.6f}")
    print(f"[60x45] overall mean abs diff: {mad:.6f}  (max: {diff.max():.6f})")
    assert mad < 0.05, f"mean abs diff too large: {mad}"

    # --- Timing comparison at 200x150 ------------------------------------
    t0 = time.time()
    _ = render_parallel(scene, camera, w, h, trace=ray_color, samples=1)
    t_par = time.time() - t0
    print(f"[200x150] timing  vectorized={t_vec:.3f}s  "
          f"parallel={t_par:.3f}s  speedup={t_par / t_vec:.1f}x")

    print("SELF-TEST PASSED")
