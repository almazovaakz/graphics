"""Pygame viewer that renders the scene and shows it in a window.

The render runs in a background thread and the partial result is blitted
to the screen as scanlines complete, so you watch the image build up.

Usage:
    python src/viewer.py [--width W] [--height H] [--samples N]

Controls:
    R      re-render
    S      save current image to output/render.png
    ESC/Q  quit
"""

import argparse
import os
import sys
import threading

import numpy as np
import pygame

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.camera import Camera
from src.renderer import render_row, to_uint8
from src.shading import ray_color
from src.vec import vec
from src.main import build_scene


def render_into(buffer, lock, scene, camera, width, height, samples, stop):
    """Render row by row into a shared uint8 buffer (H, W, 3)."""
    n = max(1, int(round(samples ** 0.5)))
    for j in range(height):
        if stop.is_set():
            return
        row = render_row(scene, camera, width, height, ray_color, j, n)
        with lock:
            buffer[j] = to_uint8(row)


def main():
    """Open a window, render the scene in a background thread, and display it.

    The render runs off the main thread so the window stays responsive; the
    worker writes finished scanlines into a shared `buffer` and the main loop
    blits that buffer every frame, so the image visibly fills in top to
    bottom. Pressing R restarts the render, S saves it, Esc/Q quits.
    """
    p = argparse.ArgumentParser(description="Ray tracer viewer")
    p.add_argument("--width", type=int, default=600)
    p.add_argument("--height", type=int, default=450)
    p.add_argument("--samples", type=int, default=1)
    args = p.parse_args()
    width, height = args.width, args.height

    pygame.init()
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Ray Tracer")
    clock = pygame.time.Clock()

    scene = build_scene()
    camera = Camera(eye=vec(0, 0.5, 1.5), look_at=vec(0, 0.1, -1),
                    up=vec(0, 1, 0), fov_deg=60.0, aspect=width / height)

    # The worker thread writes finished rows into `buffer`; the main loop
    # reads it to draw. `lock` guards that shared access so we never display
    # a half-written row. `stop` is an Event used to signal the current
    # worker to abort early (e.g. when the user re-renders or quits).
    buffer = np.zeros((height, width, 3), dtype=np.uint8)
    lock = threading.Lock()
    stop = threading.Event()

    def start_render():
        """Abort any in-flight render and launch a fresh one.

        Each render gets its own stop Event so the old worker (which may
        still be running) can be told to quit independently of the new one.
        """
        stop.set()                # tell the previous worker to stop
        new_stop = threading.Event()
        buffer[:] = 0             # clear to black before redrawing
        t = threading.Thread(
            target=render_into,
            args=(buffer, lock, scene, camera, width, height,
                  args.samples, new_stop),
            daemon=True)          # daemon=True so it dies with the program
        t.start()
        return new_stop

    stop = start_render()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_r:
                    stop = start_render()
                elif event.key == pygame.K_s:
                    from PIL import Image
                    out = os.path.join(os.path.dirname(__file__), "..",
                                       "output", "render.png")
                    out = os.path.normpath(out)
                    os.makedirs(os.path.dirname(out), exist_ok=True)
                    with lock:
                        Image.fromarray(buffer.copy()).save(out)
                    print(f"Saved {out}")

        # pygame surfaces are (W, H) so transpose axes 0 and 1.
        with lock:
            surf = pygame.surfarray.make_surface(buffer.swapaxes(0, 1))
        screen.blit(surf, (0, 0))
        pygame.display.flip()
        clock.tick(30)

    stop.set()
    pygame.quit()


if __name__ == "__main__":
    main()
