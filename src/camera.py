"""Pinhole camera that generates primary rays through an image plane.

Uses a right-handed coordinate system, Y-up, camera looking from `eye`
toward `look_at`. The image plane is placed one unit in front of the eye,
sized by the vertical field of view.
"""

import numpy as np

from src.ray import Ray
from src.vec import normalize, vec


class Camera:
    """Pinhole camera: turns screen coordinates into world-space rays.

    Args:
        eye:     camera position.
        look_at: point the camera is aimed at.
        up:      approximate world up (e.g. (0,1,0)); need not be exact.
        fov_deg: vertical field of view in degrees.
        aspect:  image width / height, used to widen the horizontal FOV.
    """

    def __init__(self, eye, look_at, up, fov_deg, aspect):
        self.eye = eye

        # Build an orthonormal camera basis (right, true_up, forward) with
        # cross products. `forward` points at the target; `right` is
        # perpendicular to both forward and the rough `up`; `true_up` is then
        # exactly perpendicular to both, fixing any tilt in the input `up`.
        forward = normalize(look_at - eye)
        right = normalize(np.cross(forward, up))
        true_up = np.cross(right, forward)

        # The image plane sits 1 unit ahead. A pixel at the top edge is at
        # vertical angle fov/2 from the forward axis, so its height on that
        # plane is tan(fov/2). Width scales by the aspect ratio so pixels
        # stay square.
        half_h = np.tan(np.radians(fov_deg) / 2.0)
        half_w = half_h * aspect

        self.forward = forward
        self.horizontal = right * half_w
        self.vertical = true_up * half_h

    def ray_through(self, u, v):
        """Ray for normalized screen coords u,v in [-1, 1].

        u runs left->right, v runs bottom->top. The direction is the forward
        axis nudged by u,v across the image plane's half-extents, so the
        edges (u,v = +/-1) land exactly at the FOV limits.
        """
        direction = (self.forward
                     + u * self.horizontal
                     + v * self.vertical)
        return Ray(self.eye, direction)
