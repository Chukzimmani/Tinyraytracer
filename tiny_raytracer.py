"""
tiny_raytracer: a tiny ray tracer written from an empty file with nothing but NumPy.

Every pixel fires one ray from the camera. For each ray we ask four questions:
  1. What does it hit first?            -> a quadratic equation (spheres) or a line-plane test (the street)
  2. How bright is that spot?           -> a dot product between the surface normal and the light direction
  3. Is the light blocked?              -> fire a second ray at the light (shadows)
  4. What does a shiny surface show?    -> reflect the ray and trace again (reflections)

Math With Chukz · "How GTA 6 Graphics Work: I Built a Tiny Ray Tracer to Find Out"
"""
import numpy as np

EPS = 1e-4
FAR = 1e9


def normalize(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def dot(a, b):
    return np.sum(a * b, axis=-1)


# ---------------------------------------------------------------- objects
class Sphere:
    def __init__(self, center, radius, color, shine=0.0):
        self.c = np.array(center, float)
        self.r = float(radius)
        self.color = np.array(color, float)
        self.shine = shine  # 0 = matte paint, 1 = perfect mirror

    def hit(self, O, D):
        """Distance t along each ray O + tD to the sphere, or FAR for a miss.
        Points on the sphere satisfy |O + tD - C|^2 = r^2, which is a quadratic in t:
            a t^2 + b t + c = 0   with  a = D.D = 1,  b = 2 D.(O-C),  c = |O-C|^2 - r^2
        The discriminant b^2 - 4ac decides everything: negative = miss, otherwise hit."""
        oc = O - self.c
        b = 2 * dot(D, oc)
        c = dot(oc, oc) - self.r ** 2
        disc = b * b - 4 * c
        sq = np.sqrt(np.maximum(disc, 0))
        t1 = (-b - sq) / 2
        t2 = (-b + sq) / 2
        t = np.where(t1 > EPS, t1, t2)
        return np.where((disc >= 0) & (t > EPS), t, FAR)

    def normal(self, P):
        return normalize(P - self.c)

    def color_at(self, P):
        return np.broadcast_to(self.color, P.shape)


class Street:
    """The ground plane y = level, painted with dark tiles, and wet (shiny)."""
    def __init__(self, level=-1.0, shine=0.45):
        self.y = level
        self.shine = shine

    def hit(self, O, D):
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (self.y - O[..., 1]) / D[..., 1]
        return np.where((t > EPS) & np.isfinite(t), t, FAR)

    def normal(self, P):
        n = np.zeros_like(P); n[..., 1] = 1
        return n

    def color_at(self, P):
        tile = (np.floor(P[..., 0] * 1.0) + np.floor(P[..., 2] * 1.0)) % 2
        dark, light = np.array([0.04, 0.04, 0.06]), np.array([0.11, 0.10, 0.14])
        return np.where(tile[..., None] > 0, light, dark)


class Light:
    def __init__(self, pos, color, power=1.0):
        self.p = np.array(pos, float)
        self.color = np.array(color, float) * power


# ---------------------------------------------------------------- scene
def vice_city_scene():
    """A tiny neon street at night: wet tiles, a chrome ball, painted balls, two neon lights."""
    objects = [
        Street(level=-1.0, shine=0.45),
        Sphere([0.0, 0.0, -5.0], 1.0, [0.85, 0.85, 0.90], shine=0.85),   # chrome ball (the "car")
        Sphere([-2.3, -0.35, -4.2], 0.65, [1.00, 0.25, 0.60], shine=0.05),  # pink paint
        Sphere([2.2, -0.4, -4.0], 0.6, [0.15, 0.85, 0.95], shine=0.05),    # cyan paint
        Sphere([1.0, -0.72, -2.9], 0.28, [1.00, 0.70, 0.15], shine=0.30),  # small amber ball
    ]
    lights = [
        Light([-4.0, 4.0, -1.0], [1.0, 0.35, 0.75], 1.0),   # pink neon sign
        Light([4.0, 3.0, -2.0], [0.30, 0.85, 1.0], 0.9),    # cyan neon sign
    ]
    return objects, lights


def sky(D):
    """Night sky: deep purple overhead fading to a pink-orange glow at the horizon."""
    t = np.clip(D[..., 1] * 2.2, 0, 1)[..., None]
    horizon = np.array([0.70, 0.22, 0.38])
    top = np.array([0.02, 0.01, 0.07])
    return horizon * (1 - t) + top * t


# ---------------------------------------------------------------- camera
def camera_rays(width, height, fov_deg=60.0):
    aspect = width / height
    scale = np.tan(np.radians(fov_deg) / 2)
    xs = (2 * (np.arange(width) + 0.5) / width - 1) * aspect * scale
    ys = (1 - 2 * (np.arange(height) + 0.5) / height) * scale
    X, Y = np.meshgrid(xs, ys)
    D = normalize(np.stack([X, Y, -np.ones_like(X)], axis=-1))
    O = np.zeros_like(D)
    return O, D


# ---------------------------------------------------------------- the tracer
def nearest_hit(objects, O, D):
    ts = np.stack([o.hit(O, D) for o in objects])          # (n_objects, ...)
    idx = np.argmin(ts, axis=0)
    t = np.min(ts, axis=0)
    return t, idx


def trace(objects, lights, O, D, stage="full", depth=0, max_depth=3, stats=None):
    """stage: 'hit' (silhouettes) | 'light' (dot product) | 'shadow' | 'full' (with reflections)."""
    if stats is not None:
        stats["rays"] = stats.get("rays", 0) + D[..., 0].size
    t, idx = nearest_hit(objects, O, D)
    miss = t >= FAR
    out = sky(D)
    if stage == "hit":
        is_ball = (idx > 0)[..., None]
        out = np.where(is_ball, np.array([1.0, 1.0, 1.0]), np.array([0.05, 0.03, 0.12]))
        return np.where((~miss[..., None]) & (~is_ball), np.array([0.16, 0.14, 0.22]), out)
    P = O + D * np.where(miss, 0, t)[..., None]
    N = np.zeros_like(P); base = np.zeros_like(P); shine = np.zeros(P.shape[:-1])
    for k, o in enumerate(objects):
        m = idx == k
        if not m.any():
            continue
        N[m] = o.normal(P[m])
        base[m] = o.color_at(P[m])
        shine[m] = o.shine
    color = base * 0.03  # a little ambient city glow
    for L in lights:
        to_light = L.p - P
        dist = np.linalg.norm(to_light, axis=-1)
        Ldir = to_light / dist[..., None]
        lambert = np.maximum(dot(N, Ldir), 0)          # the dot product: how directly the light hits
        lit = np.ones_like(lambert)
        if stage in ("shadow", "full"):
            if stats is not None:
                stats["rays"] += int(lambert.size)
            ts, _ = nearest_hit(objects, P + N * EPS * 10, Ldir)
            lit = (ts >= dist).astype(float)              # blocked before the light -> shadow
        fall = 1.0 / (1 + 0.02 * dist ** 2)
        color = color + base * L.color * (lambert * lit * fall * 2.2)[..., None]
        if stage == "full":  # a small specular highlight on shiny things
            H = normalize(Ldir - D)
            spec = np.maximum(dot(N, H), 0) ** 60 * shine * lit
            color = color + L.color * spec[..., None] * 0.9
    if stage == "full" and depth < max_depth and (shine > 0.01).any():
        R = normalize(D - 2 * dot(D, N)[..., None] * N)  # reflection: r = d - 2(d.n)n
        refl = trace(objects, lights, P + N * EPS * 10, R, stage, depth + 1, max_depth, stats)
        color = color * (1 - shine[..., None]) + refl * shine[..., None]
    return np.where(miss[..., None], out, color)


def render(width=640, height=360, stage="full", max_depth=3, stats=None):
    objects, lights = vice_city_scene()
    O, D = camera_rays(width, height)
    img = trace(objects, lights, O, D, stage, 0, max_depth, stats)
    img = 1 - np.exp(-img * 1.3)  # soft tone mapping so neon does not clip
    return (np.clip(img, 0, 1) ** (1 / 1.5) * 255).astype(np.uint8)


if __name__ == "__main__":
    import sys, time
    from PIL import Image
    w, h = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (1280, 720)
    stats = {}
    t0 = time.time()
    img = render(w, h, "full", stats=stats)
    Image.fromarray(img).save("neon_street.png")
    print(f"{w}x{h}: {stats['rays']:,} rays in {time.time() - t0:.2f} s -> neon_street.png")
