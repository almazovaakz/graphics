"""Shared numerical constants used across the renderer.

Defined in one place so threshold tuning stays consistent everywhere.
"""

# Small offset used to push secondary rays (shadow, reflection) off the
# surface they start on. Without it, floating-point rounding lets a ray
# immediately re-hit its own surface, producing speckled "acne" artifacts.
EPS = 1e-4
