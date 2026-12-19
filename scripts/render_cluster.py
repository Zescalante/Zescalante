#!/usr/bin/env python3
"""Render GitHub repos as a galaxy cluster.

Each repo becomes a galaxy:
  * size        -> how much work went into it (your commits + lines added)
  * colour      -> how recently you committed (blue = star-forming / active,
                   red = quenched / dormant), like real galaxy colours
  * morphology  -> how the work was spread out in time
                   spiral     = sustained development (3+ weeks)
                   elliptical = a focused stretch (10-20 days)
                   irregular  = a short burst
                   BCG        = the flagship repo at the centre
  * infalling   -> repos owned by someone else that you contributed to
                   (and forks) fall into the cluster trailing tidal tails
  * supernova   -> a real supernova from last night's Rubin alerts
                   (data/transient.json, see fetch_transient.py), placed
                   in the galaxy of the most recently updated repo

Light profiles are Sersic models: the BCG is a double-Sersic fit
(de Vaucouleurs core + exponential intracluster light), ellipticals carry
faint merger shells, spirals have a diffuse stellar halo and a dust lane
when seen edge-on. The image is convolved with a Gaussian PSF and stretched
with the Lupton et al. (2004) asinh scheme.

Usage: python scripts/render_cluster.py [--data data/repos.json]
                                         [--config cluster.yml]
                                         [--out assets/cluster.webp]
"""
import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
W, H = 1600, 800
FONT_DIR = ROOT / "assets" / "fonts"
ARC_BLUE = np.array((0.55, 0.75, 1.3), np.float32)


# ----------------------------------------------------------------- helpers
def seeded(name, salt=""):
    h = hashlib.sha256((name + salt).encode()).hexdigest()
    return np.random.default_rng(int(h[:16], 16))


def b_n(n):
    return 2 * n - 1 / 3 + 4 / (405 * n) + 46 / (25515 * n * n)


def recency_colour(days):
    """Blue for recent work, white around a month, red for long-dormant."""
    t = np.clip(math.log10(days + 1) / math.log10(1500), 0, 1)
    stops = [
        (0.00, (0.45, 0.68, 1.30)),
        (0.25, (0.62, 0.80, 1.18)),
        (0.47, (1.00, 0.97, 0.92)),
        (0.72, (1.25, 0.95, 0.68)),
        (1.00, (1.40, 0.82, 0.52)),
    ]
    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        if t <= t1:
            f = (t - t0) / (t1 - t0)
            return np.array([a + f * (b - a) for a, b in zip(c0, c1)], np.float32)
    return np.array(stops[-1][1], np.float32)


class Canvas:
    def __init__(self, w=None, h=None):
        self.w, self.h = w or W, h or H
        self.img = np.zeros((self.h, self.w, 3), np.float32)

    def grid(self, x0, y0, half):
        xa, xb = max(int(x0 - half), 0), min(int(x0 + half) + 1, self.w)
        ya, yb = max(int(y0 - half), 0), min(int(y0 + half) + 1, self.h)
        if xa >= xb or ya >= yb:
            return None
        yy, xx = np.mgrid[ya:yb, xa:xb].astype(np.float32)
        return (ya, yb, xa, xb), xx - x0, yy - y0

    @staticmethod
    def taper(dx, dy, half):
        """Smoothly fade a profile to zero before the edge of its cutout."""
        t = np.clip((np.sqrt(dx * dx + dy * dy) / half - 0.55) / 0.45, 0, 1)
        return 1 - t * t * (3 - 2 * t)

    @staticmethod
    def rotate(dx, dy, pa, q):
        c, s = math.cos(pa), math.sin(pa)
        return dx * c + dy * s, (-dx * s + dy * c) / q

    def add(self, region, profile, colour):
        ya, yb, xa, xb = region
        self.img[ya:yb, xa:xb] += profile[..., None] * colour[None, None, :]

    def sersic(self, x0, y0, re, n, q, pa, amp, colour, extent=None):
        extent = extent or (11.0 if n >= 3 else 6.0)
        g = self.grid(x0, y0, re * extent)
        if g is None:
            return
        region, dx, dy = g
        u, v = self.rotate(dx, dy, pa, q)
        r = np.sqrt(u * u + v * v) + 0.3
        prof = amp * np.exp(-b_n(n) * ((r / re) ** (1 / n) - 1))
        prof *= self.taper(dx, dy, re * extent)
        self.add(region, prof.astype(np.float32), colour)

    def shells(self, x0, y0, re, n, q, pa, amp, colour, rng, count=3, start=1.4):
        """Interleaved merger shells: sharp-edged arcs alternating either side
        of the major axis, each a fraction of the local surface brightness."""
        half = re * (start + 1.1 * count + 1.5)
        g = self.grid(x0, y0, half)
        if g is None:
            return
        region, dx, dy = g
        qs = min(q * 1.08, 0.97)
        u, v = self.rotate(dx, dy, pa, qs)
        r = np.sqrt(u * u + v * v) + 0.3
        ang = np.arctan2(v, u)
        local = amp * np.exp(-b_n(n) * ((r / re) ** (1 / n) - 1))
        total = np.zeros_like(r)
        rk = re * start
        for k in range(count):
            rk *= rng.uniform(1.35, 1.6)
            side = 0 if k % 2 == 0 else math.pi
            dang = np.angle(np.exp(1j * (ang - side - rng.normal(0, 0.15))))
            window = np.clip(np.cos(dang), 0, 1) ** 2.2
            width = rk * 0.10
            inside = np.exp(-np.clip(rk - r, 0, None) / width)
            edge = np.where(r <= rk, inside, np.exp(-(r - rk) / (width * 0.12)))
            total += edge * window * rng.uniform(0.3, 0.5)
        prof = local * total * self.taper(dx, dy, half)
        self.add(region, prof.astype(np.float32), colour)

    def gauss(self, x0, y0, sigma, amp, colour):
        g = self.grid(x0, y0, sigma * 4)
        if g is None:
            return
        region, dx, dy = g
        prof = amp * np.exp(-(dx * dx + dy * dy) / (2 * sigma * sigma))
        self.add(region, prof.astype(np.float32), colour)

    def spiral_disk(self, x0, y0, h, q, pa, amp, colour, rng, arms=2, pitch_deg=16,
                    contrast=1.0):
        g = self.grid(x0, y0, h * 6)
        if g is None:
            return []
        region, dx, dy = g
        u, v = self.rotate(dx, dy, pa, q)
        r = np.sqrt(u * u + v * v) + 0.5
        theta = np.arctan2(v, u)
        k = 1.0 / math.tan(math.radians(pitch_deg))
        phase0 = rng.uniform(0, 2 * math.pi)
        phase = arms * (theta - np.log(r / h) * k) + phase0
        arm = ((1 + np.cos(phase)) / 2) ** 4
        inner = np.clip(r / (0.7 * h), 0, 1)  # arms fade into the bulge
        mod = 0.15 + 0.85 * (inner * arm + (1 - inner) * 0.5)
        mod = contrast * mod + (1 - contrast) * 0.55  # arms wash out edge-on
        prof = amp * np.exp(-r / h) * mod * self.taper(dx, dy, h * 6)
        self.add(region, prof.astype(np.float32), colour)
        # star-forming knots along the arms (returned in image coords)
        c, s = math.cos(pa), math.sin(pa)
        knots = []
        for _ in range(int(14 + 10 * arms)):
            rr = h * math.exp(rng.uniform(math.log(0.6), math.log(3.2)))
            j = rng.integers(arms)
            th = math.log(rr / h) * k + (2 * math.pi * j - phase0) / arms
            th += rng.normal(0, 0.12)
            uu, vv = rr * math.cos(th), rr * math.sin(th) * q
            knots.append((x0 + uu * c - vv * s, y0 + uu * s + vv * c, rr / h))
        return knots


# ------------------------------------------------------------- data/layout
def classify(r, cfg, user):
    if r["name"] == cfg.get("flagship"):
        return "bcg"
    if r["name"] in (cfg.get("overrides") or {}):
        return cfg["overrides"][r["name"]]
    if r["span"] >= 21:
        return "spiral"
    if r["span"] >= 10:
        return "elliptical"
    return "irregular"


def load(data_path, config_path):
    data = json.loads(Path(data_path).read_text())
    cfg = yaml.safe_load(Path(config_path).read_text()) if Path(config_path).exists() else {}
    cfg = cfg or {}
    user = data.get("user", "")
    today = dt.date.fromisoformat(data.get("generated", dt.date.today().isoformat()))
    repos = []
    for r in data["repos"]:
        excluded = {e.lower() for e in (cfg.get("exclude") or [])}
        if r["name"].lower() in excluded or r.get("commits", 0) == 0:
            continue
        r = dict(r)
        first = dt.date.fromisoformat(r["first"])
        last = dt.date.fromisoformat(r["last"])
        r["span"] = (last - first).days
        r["days"] = max((today - last).days, 0)
        r["infalling"] = r.get("fork", False) or (r.get("owner", user).lower() != user.lower())
        activity = r["commits"] + r.get("additions", 0) / 250
        sizes = {k.lower(): v for k, v in (cfg.get("size_scale") or {}).items()}
        r["radius"] = (12 + 9.5 * math.log2(1 + activity)) * sizes.get(r["name"].lower(), 1.0)
        r["kind"] = classify(r, cfg, user)
        langs = {k.lower(): v for k, v in (cfg.get("languages") or {}).items()}
        r["language"] = langs.get(r["name"].lower(), r.get("language"))
        labels = {k.lower(): v for k, v in (cfg.get("labels") or {}).items()}
        r["label"] = labels.get(r["name"].lower(), r["name"])
        repos.append(r)
    cap = cfg.get("max_members")
    if cap and len(repos) > cap:
        # keep the flagship, then recently active repos, then the biggest
        repos.sort(key=lambda r: (r["kind"] != "bcg", r["days"] > 90, -r["radius"]))
        dropped = [r["name"] for r in repos[cap:]]
        repos = repos[:cap]
        print(f"max_members={cap}: leaving out {', '.join(dropped)}")
    if not any(r["kind"] == "bcg" for r in repos) and repos:
        max(repos, key=lambda r: r["radius"])["kind"] = "bcg"
    for r in repos:
        if r["kind"] == "bcg":
            r["radius"] = 1.3 * max(x["radius"] for x in repos)
            r["infalling"] = False
    return repos, today, user


# header, colour-bar legend, compass, supernova caption
RESERVED = [(0, 0, 400, 90), (W - 360, H - 100, W, H), (W - 110, 0, W, 110), (0, H - 108, 640, H)]


def label_width(r):
    f_name = ImageFont.truetype(str(FONT_DIR / "DejaVuSans-Bold.ttf"), 23)
    f_meta = ImageFont.truetype(str(FONT_DIR / "DejaVuSansMono.ttf"), 17)
    d = ImageDraw.Draw(Image.new("L", (1, 1)))
    return max(d.textlength(r["label"], font=f_name), d.textlength(meta_text(r), font=f_meta))


def footprint(r, x, y):
    """Bounding box of a galaxy plus its two-line label underneath."""
    R = r["radius"]
    half = max(R, r["lw"] / 2)
    return (x - half, y - R, x + half, y + R * (0.9 if r["kind"] == "bcg" else 1.0) + 62)


def overlaps(a, b, pad):
    return not (a[2] + pad < b[0] or b[2] + pad < a[0] or a[3] + pad < b[1] or b[3] + pad < a[1])


def try_layout(repos, scale):
    for r in repos:
        r["radius"] = r["base_radius"] * scale
    bcg = next(r for r in repos if r["kind"] == "bcg")
    cx, cy = W * 0.5, H * 0.47
    bcg["x"], bcg["y"] = cx, cy
    boxes = [footprint(bcg, cx, cy)]
    others = sorted((r for r in repos if r is not bcg),
                    key=lambda r: hashlib.sha256(r["name"].encode()).hexdigest())
    n = max(len(others), 1)
    base = seeded("".join(r["name"] for r in others), "rot").uniform(0, 2 * math.pi)
    for i, r in enumerate(others):
        rng = seeded(r["name"], "pos")
        slot = base + 2 * math.pi * i / n
        for attempt in range(3000):
            spread = 0.35 + attempt / 600
            ang = slot + rng.normal(0, spread * math.pi / n)
            frac = rng.uniform(0.45, 1.0)
            x = cx + math.cos(ang) * frac * (W * 0.44)
            y = cy + math.sin(ang) * frac * (H * 0.42)
            box = footprint(r, x, y)
            if box[0] < 14 or box[1] < 14 or box[2] > W - 14 or box[3] > H - 10:
                continue
            if any(overlaps(box, b, 18) for b in boxes) or \
               any(overlaps(box, b, 6) for b in RESERVED):
                continue
            r["x"], r["y"] = x, y
            boxes.append(box)
            break
        else:
            return False
    return True


def layout(repos):
    """Place galaxies around the BCG, shrinking everything until they all fit."""
    for r in repos:
        r["base_radius"] = r["radius"]
        r["lw"] = label_width(r)
    scale = 1.0
    for _ in range(25):
        if try_layout(repos, scale):
            return repos
        scale *= 0.93
    raise RuntimeError("could not fit every galaxy; exclude some repos in cluster.yml")


# ---------------------------------------------------------------- drawing
def draw_background(cv):
    rng = np.random.default_rng(20261215)
    area = cv.w * cv.h / (1600 * 800)
    for _ in range(int(330 * area)):  # faint background galaxies
        x, y = rng.uniform(0, cv.w), rng.uniform(0, cv.h)
        col = np.array(rng.choice([(1.3, 0.85, 0.55), (1.0, 0.95, 0.9), (0.6, 0.75, 1.25)],
                                  p=[0.45, 0.3, 0.25]), np.float32)
        cv.sersic(x, y, rng.uniform(0.8, 3.0), rng.choice([1, 2.5]), rng.uniform(0.3, 1.0),
                  rng.uniform(0, math.pi), rng.uniform(0.004, 0.03), col, extent=5)
    stars = []
    for _ in range(int(85 * area)):  # foreground stars
        x, y = rng.uniform(0, cv.w), rng.uniform(0, cv.h)
        f = 0.02 * rng.pareto(1.6) + 0.01
        col = np.array(rng.choice([(1.1, 1.0, 0.9), (0.9, 0.95, 1.15), (1.25, 0.95, 0.75)]),
                       np.float32)
        cv.gauss(x, y, 0.8, min(f, 3.0), col)
        if f > 0.6:
            stars.append((x, y, min(f, 3.0), col))
    return stars


def draw_spikes(img, stars):
    h, w = img.shape[:2]
    for x, y, f, col in stars:
        L = int(18 + 22 * f)
        for dx, dy in ((1, 0), (0, 1)):
            for t in range(-L, L + 1):
                px, py = int(x + dx * t), int(y + dy * t)
                if 0 <= px < w and 0 <= py < h:
                    img[py, px] += col * 0.05 * f * math.exp(-abs(t) / (L * 0.35))


def draw_bcg(cv, x, y, R, col, warm, rng, pa):
    q = 0.78
    core = warm * 0.75 + col * 0.25
    re_core = R / 2.6
    # double Sersic: de Vaucouleurs core + exponential intracluster light
    cv.sersic(x, y, re_core, 4, q, pa, 0.8, core)
    cv.sersic(x, y, R * 2.2, 1, q * 0.85, pa + rng.normal(0, 0.08), 0.0085,
              warm * 0.9 + 0.1, extent=3.4)
    cv.shells(x, y, re_core, 4, q, pa, 0.8, core, rng, count=4, start=1.6)
    # gravitationally lensed arc of a blue background galaxy + counter-image
    ar = R * 1.75
    a0 = rng.uniform(-math.pi + 0.5, -0.5)  # upper half, clear of the label
    for t in np.linspace(-0.45, 0.45, 80):
        a = a0 + t
        cv.gauss(x + ar * math.cos(a), y + ar * math.sin(a), 2.0,
                 0.035 * math.exp(-(t / 0.28) ** 2), ARC_BLUE)
    for t in np.linspace(-0.15, 0.15, 25):
        a = a0 + math.pi + t
        cv.gauss(x + ar * 0.8 * math.cos(a), y + ar * 0.8 * math.sin(a), 1.6,
                 0.02 * math.exp(-(t / 0.1) ** 2), ARC_BLUE)
    # globular-cluster population
    for _ in range(50):
        rr, aa = R * abs(rng.normal(0, 1.2)) + R * 0.5, rng.uniform(0, 2 * math.pi)
        cv.gauss(x + rr * math.cos(aa), y + rr * math.sin(aa), 0.7,
                 rng.uniform(0.01, 0.05), warm)


def draw_spiral(cv, x, y, R, col, warm, rng, pa, cos_i):
    q0 = 0.12  # intrinsic disk thickness
    q = math.sqrt(cos_i ** 2 + q0 ** 2 * (1 - cos_i ** 2))
    h = R / 2.4
    layer = Canvas(cv.w, cv.h)
    # diffuse stellar halo / thick disk
    layer.sersic(x, y, R * 0.95, 1.5, min(q + 0.35, 0.95), pa, 0.04,
                 warm * 0.5 + col * 0.5, extent=4)
    layer.sersic(x, y, h * 0.4, 3, max(q, 0.62), pa, 1.0, warm * 0.6 + col * 0.4)
    boost = min(cos_i ** -0.5, 2.2)  # longer sightline through an inclined disk
    knots = layer.spiral_disk(x, y, h, q, pa, 0.9 * boost, col, rng, arms=2,
                              pitch_deg=rng.uniform(14, 22), contrast=0.25 + 0.75 * cos_i)
    blue = recency_colour(2) * 0.4 + col * 0.6
    for kx, ky, rel in knots:
        layer.gauss(kx, ky, rng.uniform(0.9, 1.8), rng.uniform(0.08, 0.25) / (0.5 + rel * 0.3),
                    blue)
    if cos_i < 0.6:
        # dust lane along the midplane, offset toward the near side
        g = layer.grid(x, y, h * 6)
        if g is None:
            cv.img += layer.img
            return
        region, dx, dy = g
        c, s = math.cos(pa), math.sin(pa)
        u = dx * c + dy * s
        v = -dx * s + dy * c
        depth = 0.7 * (1 - cos_i / 0.6) ** 0.6
        width = max(h * q0 * 0.7, 1.5) + h * cos_i * 0.25
        lane = np.exp(-((v - h * cos_i * 0.3) / width) ** 2) * np.exp(-(u / (h * 3.2)) ** 4)
        ya, yb, xa, xb = region
        layer.img[ya:yb, xa:xb] *= (1 - depth * lane)[..., None]
    cv.img += layer.img


def draw_galaxy(cv, r, cos_i=None):
    rng = seeded(r["name"], "shape")
    x, y, R = r["x"], r["y"], r["radius"]
    col = recency_colour(r["days"])
    warm = recency_colour(max(r["days"], 900))
    pa = rng.uniform(0, math.pi)
    kind = r["kind"]
    if kind == "bcg":
        draw_bcg(cv, x, y, R, col, warm, rng, pa)
    elif kind == "elliptical":
        q = rng.uniform(0.6, 0.92)
        re = R / 3.4
        cv.sersic(x, y, re, 4, q, pa, 0.75, col, extent=9)
        cv.shells(x, y, re, 4, q, pa, 0.75, col, rng, count=int(rng.integers(2, 5)))
    elif kind == "spiral":
        if cos_i is None:
            cos_i = rng.uniform(0.1, 1.0)
        draw_spiral(cv, x, y, R, col, warm, rng, pa, cos_i)
    else:  # irregular
        q = rng.uniform(0.45, 0.8)
        cv.sersic(x, y, R / 2.4, 1, q, pa, 0.12, col)
        c, s = math.cos(pa), math.sin(pa)
        for _ in range(int(14 + R / 2)):
            u, v = rng.normal(0, R * 0.36), rng.normal(0, R * 0.36 * q)
            cv.gauss(x + u * c - v * s, y + u * s + v * c, rng.uniform(0.8, max(1.2, R * 0.08)),
                     rng.uniform(0.04, 0.4), col * rng.uniform(0.85, 1.15))
    if r.get("infalling"):
        # tidal tail pointing away from the cluster centre
        ang = math.atan2(y - H * 0.47, x - W * 0.5)
        bend = rng.choice([-1, 1]) * 0.9
        for t in np.linspace(0.15, 1.0, 90):
            L = R * 3.6 * t
            a = ang + bend * t
            cv.gauss(x + L * math.cos(a), y + L * math.sin(a), 1.5 + 2.5 * t,
                     0.035 * (1 - t) ** 1.3, col)
        cv.sersic(x, y, R / 3, 1.5, 0.7, ang, 0.4, col)


def spiral_inclinations(repos):
    """Spread spirals over face-on, inclined and edge-on views."""
    spirals = sorted((r for r in repos if r["kind"] == "spiral"),
                     key=lambda r: hashlib.sha256(r["name"].encode()).hexdigest())
    views = [0.88, 0.12, 0.5, 0.97, 0.3, 0.7]
    out = {}
    for i, r in enumerate(spirals):
        out[r["name"]] = float(np.clip(views[i % len(views)]
                                       + seeded(r["name"], "inc").normal(0, 0.05), 0.04, 1))
    return out


def lupton(img, Q=22.0, stretch=0.09):
    I = img.mean(axis=2) + 1e-6
    f = np.arcsinh(Q * I / stretch) / Q
    out = 1.8 * img * (f / I)[..., None]
    m = out.max(axis=2, keepdims=True) + 1e-9
    out = np.where(m > 1, out / m, out)
    return np.clip(out, 0, 1)


def finish(cv, stars, seed=7):
    img = cv2.GaussianBlur(cv.img, (0, 0), 1.1)
    draw_spikes(img, stars)
    img += 0.10 * cv2.GaussianBlur(img, (0, 0), 9)  # soft bloom
    img += np.random.default_rng(seed).normal(0, 0.0012, img.shape).astype(np.float32)
    img += np.array([0.002, 0.0025, 0.004], np.float32)  # sky
    return (lupton(img) * 255).astype(np.uint8)


def meta_text(r):
    meta = f'{r["commits"]} commit{"s" if r["commits"] != 1 else ""}'
    if r.get("language"):
        meta += f' · {r["language"]}'
    if r.get("infalling") and not r.get("fork"):
        meta += " · contributor"
    elif r.get("fork"):
        meta += " · fork"
    return meta


def text(d, xy, s, font, fill, anchor="la"):
    x, y = xy
    d.text((x + 1, y + 1), s, font=font, fill=(0, 0, 0, 170), anchor=anchor)
    d.text((x, y), s, font=font, fill=fill, anchor=anchor)


# -------------------------------------------------------------- supernova
SN_COLOUR = np.array((0.85, 0.95, 1.25), np.float32)
TICK = (150, 215, 255, 235)


def load_transient(path, today):
    """Last night's supernova, if one was seen in the past week."""
    try:
        sn = json.loads(Path(path).read_text())
        age = (today - dt.date.fromisoformat(sn["date"])).days
    except (OSError, ValueError, KeyError):
        return None
    if not 0 <= age <= 7:
        return None
    sn["age"] = age
    return sn


def place_transient(sn, repos, user):
    """Put the supernova in the galaxy of the most recently updated repo."""
    hosts = [r for r in repos if r["name"].lower() != user.lower()] or repos
    host = min(hosts, key=lambda r: (r["days"], -r["radius"]))
    rng = seeded(sn["name"], "sn")
    ang = rng.uniform(0, 2 * math.pi)
    dist = host["radius"] * rng.uniform(0.6, 0.85)
    sn["x"] = host["x"] + dist * math.cos(ang)
    sn["y"] = host["y"] + dist * math.sin(ang) * 0.75
    sn["host"] = host["label"]


def draw_transient(cv, sn):
    cv.gauss(sn["x"], sn["y"], 1.9, 14.0, SN_COLOUR)
    cv.gauss(sn["x"], sn["y"], 5.0, 0.5, SN_COLOUR)


def annotate_transient(d, sn, fonts):
    f_bold, f_small, f_tag = fonts
    x, y, gap, L = sn["x"], sn["y"], 8, 16
    d.line([(x - gap - L, y), (x - gap, y)], fill=TICK, width=2)   # finder-chart ticks
    d.line([(x, y - gap - L), (x, y - gap)], fill=TICK, width=2)
    text(d, (x + 9, y - 12), sn["name"], f_tag, TICK, "ld")
    when = "Last night's" if sn["age"] <= 1 else "This week's"
    kind = f'Type {sn["type"].replace("SN ", "")} supernova' if sn.get("type") and \
        sn["type"].startswith("SN") else "supernova candidate"
    line2 = [kind]
    if sn.get("redshift"):
        line2.append(f'z = {sn["redshift"]:.3f}')
    line2.append(f'{sn["mag"]} mag ({sn["band"]}-band)' if sn.get("band") else f'{sn["mag"]} mag')
    line2.append(f'{sn["survey"]}, {sn["date"]}')
    if sn.get("lookback_gyr"):
        g = sn["lookback_gyr"]
        gyr = f"{g:.1f}" if g >= 1 else f"{g:.2f}"
        line3 = (f"lookback time {gyr} Gyr (flat ΛCDM, H₀ = 70) · "
                 f"data: {sn.get('broker', 'Fink')} broker")
    else:
        line3 = f"data: {sn.get('broker', 'Fink')} broker"
    bx, by = 30, H - 92
    d.line([(bx, by + 11), (bx + 14, by + 11)], fill=TICK, width=2)
    d.line([(bx + 7, by + 4), (bx + 7, by + 18)], fill=TICK, width=2)
    text(d, (bx + 24, by), f'{when} supernova: {sn["name"]}', f_bold, (234, 238, 246, 240))
    text(d, (bx, by + 30), " · ".join(line2), f_small, (165, 175, 192, 225))
    text(d, (bx, by + 54), line3, f_small, (165, 175, 192, 225))


def annotate(rgb, repos, today, user, sn=None):
    im = Image.fromarray(rgb).convert("RGBA")
    layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    f_name = ImageFont.truetype(str(FONT_DIR / "DejaVuSans-Bold.ttf"), 23)
    f_meta = ImageFont.truetype(str(FONT_DIR / "DejaVuSansMono.ttf"), 17)
    f_head = ImageFont.truetype(str(FONT_DIR / "DejaVuSansMono.ttf"), 20)
    bright, dim = (234, 238, 246, 240), (165, 175, 192, 225)
    for r in repos:
        y0 = r["y"] + r["radius"] * (1.0 if r["kind"] != "bcg" else 0.9) + 8
        text(d, (r["x"], y0), r["label"], f_name, bright, "ma")
        text(d, (r["x"], y0 + 29), meta_text(r), f_meta, dim, "ma")
    text(d, (30, 26), f"{user.upper()} CLUSTER", f_head, (224, 230, 240, 235))
    text(d, (30, 54), f"{len(repos)} members · updated {today.isoformat()}", f_meta, dim)
    # colour bar legend: last commit
    bx, by, bw, bh = W - 330, H - 50, 290, 8
    for i in range(bw):
        c = recency_colour(10 ** (i / bw * math.log10(1500)) - 1)
        c = np.clip(c / c.max(), 0, 1) * 235
        d.line([(bx + i, by), (bx + i, by + bh)], fill=tuple(int(v) for v in c) + (235,))
    text(d, (bx, by - 26), "last commit", f_meta, dim)
    text(d, (bx, by + 14), "now", f_meta, dim)
    text(d, (bx + bw, by + 14), "4 yr ago", f_meta, dim, "ra")
    # compass, for astronomers
    cxn, cyn, L = W - 50, 72, 34
    grey = (155, 165, 182, 210)
    d.line([(cxn, cyn), (cxn, cyn - L)], fill=grey, width=2)
    d.line([(cxn, cyn), (cxn - L, cyn)], fill=grey, width=2)
    text(d, (cxn, cyn - L - 4), "N", f_meta, grey, "md")
    text(d, (cxn - L - 6, cyn), "E", f_meta, grey, "rm")
    if sn:
        f_bold = ImageFont.truetype(str(FONT_DIR / "DejaVuSans-Bold.ttf"), 19)
        f_small = ImageFont.truetype(str(FONT_DIR / "DejaVuSansMono.ttf"), 15)
        f_tag = ImageFont.truetype(str(FONT_DIR / "DejaVuSansMono.ttf"), 15)
        annotate_transient(d, sn, (f_bold, f_small, f_tag))
    im = Image.alpha_composite(im, layer)
    mask = Image.new("L", im.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, W - 1, H - 1], radius=18, fill=255)
    im.putalpha(mask)
    return im


def render(data_path, config_path, out_path, transient_path=None):
    repos, today, user = load(data_path, config_path)
    layout(repos)
    incl = spiral_inclinations(repos)
    sn = load_transient(transient_path, today) if transient_path else None
    if sn:
        place_transient(sn, repos, user)
    cv = Canvas()
    stars = draw_background(cv)
    for r in sorted(repos, key=lambda r: r["kind"] != "bcg"):
        draw_galaxy(cv, r, incl.get(r["name"]))
    if sn:
        draw_transient(cv, sn)
    annotate(finish(cv, stars), repos, today, user, sn).save(out_path, quality=90, method=6)
    if sn:
        print(f'supernova {sn["name"]} drawn in {sn["host"]}')
    return repos


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=ROOT / "data" / "repos.json")
    ap.add_argument("--config", default=ROOT / "cluster.yml")
    ap.add_argument("--out", default=ROOT / "assets" / "cluster.webp")
    ap.add_argument("--transient", default=ROOT / "data" / "transient.json")
    a = ap.parse_args()
    for r in render(a.data, a.config, a.out, a.transient):
        print(f'{r["name"]:28s} {r["kind"]:10s} R={r["radius"]:5.1f} '
              f'last={r["days"]:4d}d span={r["span"]}d infalling={r["infalling"]}')
