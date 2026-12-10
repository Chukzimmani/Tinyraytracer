# Tiny Ray Tracer

![A neon street at night, rendered by this tiny ray tracer](renders/hero_1280x720.png)

A ray tracer written from an empty file with nothing but **NumPy**, for the Math With Chukz video
**"How GTA 6 Graphics Work: I Built a Tiny Ray Tracer to Find Out"**.

It draws a small neon street at night (wet tiles, a chrome ball, painted balls and two neon lights) using four pieces of maths:

| Question | Maths | Code |
|---|---|---|
| Does the ray hit a ball? | the quadratic formula; the discriminant `b² − 4ac` decides hit or miss | `Sphere.hit` |
| How bright is that spot? | the dot product `N · L` | `trace` (lambert) |
| Is the light blocked? | a second ray fired at the light | `trace` (shadow rays) |
| What does a shiny surface show? | `r = d − 2(d·n)n`, then trace again | `trace` (reflections) |

## Run it

```bash
pip install -r requirements.txt
python3 tiny_raytracer.py            # renders neon_street.png at 1280x720 and prints rays + time
python3 render_stages.py             # renders the four build stages into renders/
python3 one_ray.py                   # follows ONE ray and prints every number used in the video
```

## Try it yourself

Open `vice_city_scene()` in `tiny_raytracer.py` and move the lights, change the colours, add your own balls, or make the street more or less wet with `Street(shine=...)`.

Made by Chukz · [Math With Chukz on YouTube](https://www.youtube.com/@mathwithchukz)

## The four build stages

| Hit test | Lighting | Shadows | Reflections |
|---|---|---|---|
| ![hit](renders/hit.png) | ![light](renders/light.png) | ![shadow](renders/shadow.png) | ![full](renders/full.png) |

Rendered with `python3 render_stages.py` (640 × 360). The full 1280 × 720 picture fires 11,059,200 rays.
