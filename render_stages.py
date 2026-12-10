"""Render the four build stages of the tiny ray tracer and report rays and time.
    python3 render_stages.py
"""
import time
from PIL import Image
from tiny_raytracer import render

W, H = 640, 360
for stage in ["hit", "light", "shadow", "full"]:
    stats = {}
    t0 = time.time()
    img = render(W, H, stage=stage, stats=stats)
    dt = time.time() - t0
    Image.fromarray(img).save(f"renders/{stage}.png")
    print(f"{stage:7s} {W}x{H}  rays={stats.get('rays', W*H):>10,}  time={dt:5.2f}s")
