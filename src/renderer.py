"""Scalar (per-pixel) renderer.

One ray is traced per sample, one pixel at a time. The actual shading is
supplied as a `trace(scene, ray) -> color` callback (normally `ray_color`
from src.shading), which keeps this module independent of the lighting
model. Includes a single-process renderer, a multiprocessing renderer, and
helpers for anti-aliasing and output conversion.
"""

import os
from multiprocessing import Pool

import numpy as np

from src.constants import EPS


def trace_normal(scene, ray):
    """Debug tracer: color hits by surface normal, else background.

    Normal components lie in [-1, 1]; the 0.5*(n+1) remap puts them in
    [0, 1] so they display as RGB (a standard normal-visualization trick).
    """
    hit = scene.closest_hit(ray, EPS)
    if hit is None:
        return scene.background
    return 0.5 * (hit.normal + 1.0)


def render_row(scene, camera, width, height, trace, j, n):
    """Render a single scanline j into a (width, 3) array.

    `n` is the AA sub-sample grid size per axis (n*n samples per pixel).
    """
    row = np.zeros((width, 3), dtype=np.float64)
    for i in range(width):
        color = np.zeros(3)
        for sj in range(n):
            for si in range(n):
                # Sample positions within the pixel for anti-aliasing.
                du = (si + 0.5) / n
                dv = (sj + 0.5) / n
                u = 2.0 * (i + du) / width - 1.0
                v = 1.0 - 2.0 * (j + dv) / height
                ray = camera.ray_through(u, v)
                color += trace(scene, ray)
        row[i] = color / (n * n)
    return row


def render(scene, camera, width, height, trace, samples=1, progress=None):
    """Render the scene to an (H, W, 3) float array in 0..1 (single process).

    `trace(scene, ray)` returns the color for a single ray.
    `samples` is the number of supersamples per pixel for anti-aliasing
    (samples=1 means one ray through the pixel center).
    `progress(row)` is called after each scanline if provided.
    """
    image = np.zeros((height, width, 3), dtype=np.float64)
    n = max(1, int(round(samples ** 0.5)))

    for j in range(height):
        image[j] = render_row(scene, camera, width, height, trace, j, n)
        if progress is not None:
            progress(j)

    return image


# --- Parallel rendering -----------------------------------------------------
# Workers receive the scene/camera once via an initializer to avoid pickling
# them for every row. Each task then just carries a row index.

_WORKER = {}


def _init_worker(scene, camera, width, height, trace, n):
    _WORKER.update(scene=scene, camera=camera, width=width, height=height,
                   trace=trace, n=n)


def _render_row_task(j):
    w = _WORKER
    return j, render_row(w["scene"], w["camera"], w["width"], w["height"],
                         w["trace"], j, w["n"])


def render_parallel(scene, camera, width, height, trace, samples=1,
                    processes=None, progress=None):
    """Same as render() but spreads scanlines across a process pool."""
    image = np.zeros((height, width, 3), dtype=np.float64)
    n = max(1, int(round(samples ** 0.5)))
    processes = processes or os.cpu_count()

    init_args = (scene, camera, width, height, trace, n)
    with Pool(processes=processes, initializer=_init_worker,
              initargs=init_args) as pool:
        done = 0
        # imap_unordered keeps workers busy; we place rows by their index.
        for j, row in pool.imap_unordered(_render_row_task, range(height),
                                          chunksize=4):
            image[j] = row
            done += 1
            if progress is not None:
                progress(done)

    return image


def to_uint8(image):
    """Convert a 0..1 linear float image to gamma-corrected uint8.

    Our lighting math is computed in linear space, but displays expect
    sRGB-ish values, so we raise each channel to the power 1/2.2 (the
    standard gamma) to brighten the mid-tones. The +0.5 rounds to the
    nearest integer before casting to bytes.
    """
    gamma = np.clip(image, 0.0, 1.0) ** (1.0 / 2.2)
    return (gamma * 255.0 + 0.5).astype(np.uint8)
