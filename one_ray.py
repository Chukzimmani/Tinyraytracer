"""Follow ONE ray through the tiny ray tracer, printing every number (these are the numbers in the video).
    python3 one_ray.py
"""
import numpy as np
from tiny_raytracer import Sphere, normalize, dot

np.set_printoptions(precision=3, suppress=True)
O = np.array([0.0, 0.0, 0.0])
ball = Sphere([0, 0, -5], 1.0, [0.85, 0.85, 0.9])

def solve(D, label):
    D = normalize(np.array(D, float))
    oc = O - ball.c
    a, b, c = dot(D, D), 2 * dot(D, oc), dot(oc, oc) - ball.r ** 2
    disc = b * b - 4 * a * c
    print(f"\n{label}: D = {D}")
    print(f"  a = {a:.3f}, b = {b:.3f}, c = {c:.3f}, discriminant = b^2 - 4ac = {disc:.3f}")
    if disc < 0:
        print("  negative -> no real solution -> the ray MISSES the ball")
        return None
    t = (-b - np.sqrt(disc)) / (2 * a)
    P = O + t * D
    print(f"  t = (-b - sqrt(disc)) / 2a = {t:.3f}  -> hit point P = {P}")
    return D, P

D, P = solve([0, 0, -1], "Ray 1 (straight ahead)")
solve([0.3, 0, -1], "Ray 2 (a little to the right)")

N = ball.normal(P)
light = np.array([-4.0, 4.0, -1.0])           # the pink neon sign
L = normalize(light - P)
print(f"\nNormal at P = {N},  direction to pink light = {L}")
print(f"Brightness = N . L = {dot(N, L):.3f}  ({dot(N, L)*100:.0f}% of full brightness)")

R = D - 2 * dot(D, N) * N
print(f"\nReflection: R = D - 2(D.N)N = {R}  (bounces straight back toward the camera)")

# shadow: a point on the street just behind the pink ball, looking toward the pink light
from tiny_raytracer import vice_city_scene, nearest_hit, FAR
objs, lights = vice_city_scene()
S = np.array([-2.05, -1.0, -4.68])  # the street just behind the pink ball
for lt, name in [(lights[0], "pink"), (lights[1], "cyan")]:
    Ld = normalize(lt.p - S); dist = np.linalg.norm(lt.p - S)
    t, idx = nearest_hit(objs, S[None] + Ld[None] * 1e-3, Ld[None])
    blocked = t[0] < dist
    print(f"Street point {S} -> {name} light: distance {dist:.2f}, first thing hit at t = {t[0] if t[0]<FAR else 'nothing'}, "
          f"{'IN SHADOW' if blocked else 'lit'}")
