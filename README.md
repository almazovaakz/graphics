# Ray Tracer

A from-scratch CPU ray tracer in Python. It renders spheres and planes with
the **Phong lighting model**, hard shadows, recursive reflections, and
anti-aliasing. No graphics library is used for the rendering itself — only
NumPy for vector math and Pillow/Pygame for saving and displaying the
resulting pixels.

![example render](output/render.png)

## Features

- Pinhole camera with configurable position, target, field of view
- Primitives: spheres and infinite planes (nearest-hit resolution)
- **Phong lighting**: ambient + diffuse + specular, multiple point lights
- Hard shadows via shadow rays
- Recursive reflections (mirror / glossy surfaces), depth-capped
- Supersampling anti-aliasing
- Gamma-correct output (2.2)
- Three renderers: single-process, multiprocessing, and a fully
  NumPy-vectorized whole-image renderer (~15× faster, bit-identical output)
- Optional Pygame viewer that builds the image up live

## Setup

```bash
python3 -m venv venv
venv/bin/pip install -r requirements.txt
```

## Usage

Render to `output/render.png`:

```bash
venv/bin/python src/main.py                       # 800x600, 4x AA, parallel
venv/bin/python src/main.py --vectorized          # fast NumPy renderer (~2s)
venv/bin/python src/main.py --width 1280 --height 720 --samples 9
venv/bin/python src/main.py --single              # single process
```

Interactive viewer (press `R` to re-render, `S` to save, `Esc`/`Q` to quit):

```bash
venv/bin/python src/viewer.py --samples 1
```

## How it works

For every pixel a *primary ray* is shot from the camera through the image
plane into the scene. We find the closest object the ray hits, then compute
the color at that point:

1. **Intersection.** Ray–sphere is a quadratic `|o + t·d − c|² = r²` solved
   for the nearest positive root. Ray–plane is a single division.
2. **Phong shading** (`src/shading.py`). For each light we add:
   - *ambient*: `ka · ambient_light · color`
   - *diffuse*: `kd · max(0, n·l) · light · color`
   - *specular*: `ks · max(0, r·v)^shininess · light`, where `r` is the
     light direction reflected about the normal `n` and `v` points at the eye.
   A *shadow ray* toward each light is tested first; blocked lights are skipped.
3. **Reflection.** If the material is reflective, a secondary ray is traced in
   the mirror direction `r = d − 2(d·n)n` and blended in by `reflectivity`.
   Recursion is capped at `MAX_DEPTH` bounces.
4. **Anti-aliasing.** Each pixel is sampled on an `n×n` sub-grid and averaged.

Coordinate system: right-handed, Y-up, camera looks toward −Z.

## Project layout

| File | Responsibility |
|------|----------------|
| `src/vec.py`      | vector helpers (normalize, reflect, clamp) |
| `src/ray.py`      | `Ray` and `Hit` records |
| `src/objects.py`  | `Sphere`, `Plane` and their intersection math |
| `src/material.py` | `Material` (Phong coefficients + reflectivity) |
| `src/light.py`    | `PointLight` |
| `src/scene.py`    | object/light container, closest-hit and shadow tests |
| `src/camera.py`   | pinhole camera and primary-ray generation |
| `src/shading.py`  | Phong model + recursive `ray_color` |
| `src/renderer.py` | scalar scanline + parallel renderers, AA, gamma |
| `src/vector_renderer.py` | fully NumPy-vectorized whole-image renderer |
| `src/constants.py` | shared constants (`EPS`) |
| `src/main.py`     | scene definition and CLI |
| `src/viewer.py`   | Pygame live viewer |

## Performance

There are two complementary speed strategies:

- **`renderer.py`** keeps the math scalar and readable (one ray at a time),
  so the code maps directly onto the formulas above. `render_parallel`
  distributes scanlines across all CPU cores.
- **`vector_renderer.py`** is a fully NumPy-vectorized whole-image renderer:
  it builds every primary ray as an array and traces them all at once with
  boolean masks (iterative, not recursive, reflection bounces). It produces
  output bit-identical to the scalar path but renders the 800×600 4× AA
  scene in ~2 s versus ~30 s — roughly a 15× speedup. Select it with
  `--vectorized`.

The scalar renderer is kept as the readable reference implementation; the
vectorized one is the fast path.

## Possible extensions

- Triangle meshes + a BVH acceleration structure
- Refraction / transparency (Snell's law, Fresnel)
- Soft shadows and depth of field (distributed ray tracing)
- Textures and procedural materials
