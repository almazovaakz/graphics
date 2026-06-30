"""Entry point: build a scene and render it to output/render.png.

Usage:
    python src/main.py [--width W] [--height H] [--samples N] [--single]

--samples is supersamples per pixel for anti-aliasing (use a perfect
square like 1, 4, 9, 16). --single forces the single-process renderer.
"""

import argparse
import os
import sys
import time

from PIL import Image

# Allow running as `python src/main.py` from the project root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.camera import Camera
from src.light import PointLight
from src.material import Material, matte, shiny
from src.objects import Plane, Sphere
from src.renderer import render, render_parallel, to_uint8
from src.scene import Scene
from src.shading import ray_color
from src.vec import vec
from src.vector_renderer import render_vectorized


def build_scene():
    """Construct the demo scene: four spheres, a floor, and two lights.

    Materials are chosen to exercise every feature: matte vs. glossy
    surfaces, a near-mirror sphere for reflections, and a lightly
    reflective floor. Returns a ready-to-render Scene.
    """
    objects = [
        Sphere(vec(-1.1, 0.0, -1.0), 0.5, shiny(vec(0.85, 0.2, 0.2), 0.4)),
        Sphere(vec(0.2, -0.1, -1.3), 0.5, shiny(vec(0.2, 0.4, 0.9), 0.5)),
        Sphere(vec(1.2, 0.0, -1.0), 0.5, matte(vec(0.2, 0.8, 0.3))),
        # A small mirror sphere floating behind, to show off reflections.
        Sphere(vec(0.0, 0.9, -2.2), 0.6,
               Material(vec(0.9, 0.9, 0.9), specular=0.9, shininess=200.0,
                        reflectivity=0.8)),
        # Lightly reflective floor.
        Plane(vec(0, -0.5, 0), vec(0, 1, 0),
              Material(vec(0.75, 0.75, 0.78), diffuse=0.7, specular=0.2,
                       shininess=30.0, reflectivity=0.25)),
    ]
    lights = [
        PointLight(vec(-3, 4, 0), vec(1, 1, 1), intensity=0.9),
        PointLight(vec(3, 2, 1), vec(0.4, 0.4, 0.5), intensity=0.5),
    ]
    return Scene(objects=objects, lights=lights, background=vec(0.5, 0.7, 1.0))


def parse_args():
    """Parse command-line options (image size, AA samples, renderer mode)."""
    p = argparse.ArgumentParser(description="Simple ray tracer")
    p.add_argument("--width", type=int, default=800)
    p.add_argument("--height", type=int, default=600)
    p.add_argument("--samples", type=int, default=4,
                   help="supersamples per pixel (perfect square)")
    p.add_argument("--single", action="store_true",
                   help="use the single-process scalar renderer")
    p.add_argument("--vectorized", action="store_true",
                   help="use the fast NumPy-vectorized renderer")
    return p.parse_args()


def main():
    """Build the scene and camera, render it, and save the PNG."""
    args = parse_args()
    width, height = args.width, args.height
    scene = build_scene()
    camera = Camera(eye=vec(0, 0.5, 1.5), look_at=vec(0, 0.1, -1),
                    up=vec(0, 1, 0), fov_deg=60.0,
                    aspect=width / height)

    if args.vectorized:
        mode = "vectorized"
    elif args.single:
        mode = "single"
    else:
        mode = "parallel"
    print(f"Rendering {width}x{height}, {args.samples} sample(s)/pixel"
          f" [{mode}]...")

    # Print progress as a whole-number percent, redrawn in place with '\r'.
    # last_pct is a one-element list so the nested function can mutate it
    # (a closure can read an outer variable but not rebind a plain int).
    last_pct = [-1]

    def progress(done):
        pct = int(100.0 * done / height)
        if pct != last_pct[0]:          # only redraw when the percent changes
            last_pct[0] = pct
            print(f"\r  {pct:3d}%", end="", flush=True)

    # Renderer selection:
    #   --vectorized: fast whole-image NumPy renderer (no per-row progress)
    #   --single:     simple single-process scalar path (debugging/profiling)
    #   default:      multiprocessing scalar path across CPU cores
    t = time.time()
    if args.vectorized:
        image = render_vectorized(scene, camera, width, height,
                                  samples=args.samples)
    elif args.single:
        image = render(scene, camera, width, height, trace=ray_color,
                       samples=args.samples, progress=progress)
    else:
        image = render_parallel(scene, camera, width, height, trace=ray_color,
                                samples=args.samples, progress=progress)
    print(f"\r  done in {time.time() - t:.1f}s")

    out_dir = os.path.join(os.path.dirname(__file__), "..", "output")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.normpath(os.path.join(out_dir, "render.png"))
    Image.fromarray(to_uint8(image)).save(out_path)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
