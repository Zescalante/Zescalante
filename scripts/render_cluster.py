#!/usr/bin/env python3
"""Render GitHub repos as a galaxy cluster.

Each public repo becomes a galaxy:
  * size        -> how much work went into it (your commits + lines added)
  * colour      -> how recently you committed (blue = star-forming / active,
                   red = quenched / dormant), like real galaxy colours
  * morphology  -> how the work was spread out in time
                   spiral    = sustained development (weeks to months)
                   irregular = a short burst
                   elliptical= the flagship repo at the centre (the BCG)
  * forks       -> infalling galaxies with tidal tails (contributions to
                   someone else's codebase)

Light profiles are Sersic models, convolved with a Gaussian PSF, and the
colour image uses a Lupton et al. (2004) asinh stretch.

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
W, H = 1600, 640
FONT_DIR = ROOT / "assets" / "fonts"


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
    def __init__(self):
        self.img = np.zeros((H, W, 3), np.float32)

    def _grid(self, x0, y0, half):
        xa, xb = max(int(x0 - half), 0), min(int(x0 + half) + 1, W)
        ya, yb = max(int(y0 - half), 0), min(int(y0 + half) + 1, H)
        if xa >= xb or ya >= yb:
            return None
        yy, xx = np.mgrid[ya:yb, xa:xb].astype(np.float32)
        return (ya, yb, xa, xb), xx - x0, yy - y0

    @staticmethod
    def taper(dx, dy, half):
        """Smoothly fade a profile to zero before the edge of its cutout."""
        t = np.clip((np.sqrt(dx * dx + dy * dy) / half - 0.55) / 0.45, 0, 1)
        return 1 - t * t * (3 - 2 * t)

    def add(self, region, profile, colour):
        ya, yb, xa, xb = region
        self.img[ya:yb, xa:xb] += profile[..., None] * colour[None, None, :]

    def sersic(self, x0, y0, re, n, q, pa, amp, colour, extent=6.0):
        g = self._grid(x0, y0, re * extent)
        if g is None:
            return
        region, dx, dy = g
        c, s = math.cos(pa), math.sin(pa)
        u = dx * c + dy * s
        v = (-dx * s + dy * c) / q
        r = np.sqrt(u * u + v * v) + 0.3
        prof = amp * np.exp(-b_n(n) * ((r / re) ** (1 / n) - 1))
        prof *= self.taper(dx, dy, re * extent)
        self.add(region, prof.astype(np.float32), colour)

    def gauss(self, x0, y0, sigma, amp, colour):
        g = self._grid(x0, y0, sigma * 4)
        if g is None:
            return
        region, dx, dy = g
        prof = amp * np.exp(-(dx * dx + dy * dy) / (2 * sigma * sigma))
        self.add(region, prof.astype(np.float32), colour)

    def spiral_disk(self, x0, y0, h, q, pa, amp, colour, rng,
                    arms=2, pitch_deg=16, winding=1.0):
        g = self._grid(x0, y0, h * 6)
        if g is None:
            return []
        region, dx, dy = g
        c, s = math.cos(pa), math.sin(pa)
        u = dx * c + dy * s
        v = (-dx * s + dy * c) / q
        r = np.sqrt(u * u + v * v) + 0.5
        theta = np.arctan2(v, u)
        k = 1.0 / math.tan(math.radians(pitch_deg))
        phase0 = rng.uniform(0, 2 * math.pi)
        phase = arms * (theta - winding * np.log(r / h) * k) + phase0
        arm = ((1 + np.cos(phase)) / 2) ** 4
        inner = np.clip(r / (0.7 * h), 0, 1)  # arms fade into the bulge
        mod = 0.15 + 0.85 * (inner * arm + (1 - inner) * 0.5)
        prof = amp * np.exp(-r / h) * mod * self.taper(dx, dy, h * 6)
        self.add(region, prof.astype(np.float32), colour)
        # star-forming knots along the arms (returned in image coords)
        knots = []
        for _ in range(int(14 + 10 * arms)):
            rr = h * math.exp(rng.uniform(math.log(0.6), math.log(3.2)))
            j = rng.integers(arms)
            th = (winding * math.log(rr / h) * k) + (2 * math.pi * j - phase0) / arms
            th += rng.normal(0, 0.12)
            uu, vv = rr * math.cos(th), rr * math.sin(th) * q
            knots.append((x0 + uu * c - vv * s, y0 + uu * s + vv * c, rr / h))
        return knots


# ------------------------------------------------------------- data/layout
def load(data_path, config_path):
    data = json.loads(Path(data_path).read_text())
    cfg = yaml.safe_load(Path(config_path).read_text()) if Path(config_path).exists() else {}
    cfg = cfg or {}
    today = dt.date.fromisoformat(data.get("generated", dt.date.today().isoformat()))
    repos = []
    for r in data["repos"]:
        if r["name"] in (cfg.get("exclude") or []) or r.get("commits", 0) == 0:
            continue
        first = dt.date.fromisoformat(r["first"])
        last = dt.date.fromisoformat(r["last"])
        span = (last - first).days
        activity = r["commits"] + r.get("additions", 0) / 250
        if r["name"] == cfg.get("flagship"):
            kind = "bcg"
        elif r["name"] in (cfg.get("overrides") or {}):
            kind = cfg["overrides"][r["name"]]
        elif span >= 21:
            kind = "spiral"
        elif span >= 10:
            kind = "elliptical"
        else:
            kind = "irregular"
        repos.append(dict(
            r, kind=kind, span=span, days=(today - last).days,
            radius=10 + 7.5 * math.log2(1 + activity),
            label=(cfg.get("labels") or {}).get(r["name"], r["name"]),
        ))
    if not any(r["kind"] == "bcg" for r in repos) and repos:
        max(repos, key=lambda r: r["radius"])["kind"] = "bcg"
    for r in repos:
        if r["kind"] == "bcg":
            r["radius"] = 1.3 * max(x["radius"] for x in repos)
    return repos, today, data.get("user", "")


def layout(repos):
    bcg = next(r for r in repos if r["kind"] == "bcg")
    cx, cy = W * 0.5, H * 0.5
    bcg["x"], bcg["y"] = cx, cy
    placed = [bcg]
    others = sorted((r for r in repos if r is not bcg),
                    key=lambda r: hashlib.sha256(r["name"].encode()).hexdigest())
    n = max(len(others), 1)
    base = seeded("".join(r["name"] for r in others), "rot").uniform(0, 2 * math.pi)
    for i, r in enumerate(others):
        rng = seeded(r["name"], "pos")
        slot = base + 2 * math.pi * i / n
        for attempt in range(4000):
            spread = 0.35 + attempt / 1000
            ang = slot + rng.normal(0, spread * math.pi / n)
            frac = rng.uniform(0.6, 1.0)
            x = cx + math.cos(ang) * frac * (W * 0.40)
            y = cy + math.sin(ang) * frac * (H * 0.36)
            R = r["radius"]
            if not (R + 30 < x < W - R - 30 and R + 50 < y < H - R - 52):
                continue
            ok = all(math.hypot(x - p["x"], y - p["y"]) > (R + p["radius"]) * 1.15 + 70
                     for p in placed)
            if ok:
                r["x"], r["y"] = x, y
                placed.append(r)
                break
        else:
            r["x"], r["y"] = cx + (i + 1) * 120, cy
            placed.append(r)
    return placed


# ---------------------------------------------------------------- drawing
def draw_background(cv):
    rng = np.random.default_rng(20261215)
    # faint background galaxies
    for _ in range(260):
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        col = np.array(rng.choice([(1.3, 0.85, 0.55), (1.0, 0.95, 0.9), (0.6, 0.75, 1.25)],
                                  p=[0.45, 0.3, 0.25]), np.float32)
        cv.sersic(x, y, rng.uniform(0.8, 3.0), rng.choice([1, 2.5]), rng.uniform(0.3, 1.0),
                  rng.uniform(0, math.pi), rng.uniform(0.004, 0.03), col, extent=5)
    # foreground stars
    stars = []
    for _ in range(70):
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        f = 0.02 * rng.pareto(1.6) + 0.01
        col = np.array(rng.choice([(1.1, 1.0, 0.9), (0.9, 0.95, 1.15), (1.25, 0.95, 0.75)]),
                       np.float32)
        cv.gauss(x, y, 0.8, min(f, 3.0), col)
        if f > 0.6:
            stars.append((x, y, min(f, 3.0), col))
    return stars


def draw_spikes(cv, stars):
    for x, y, f, col in stars:
        L = int(18 + 22 * f)
        for dx, dy in ((1, 0), (0, 1)):
            for t in range(-L, L + 1):
                px, py = int(x + dx * t), int(y + dy * t)
                if 0 <= px < W and 0 <= py < H:
                    cv.img[py, px] += col * 0.05 * f * math.exp(-abs(t) / (L * 0.35))


def draw_galaxy(cv, r):
    rng = seeded(r["name"], "shape")
    x, y, R = r["x"], r["y"], r["radius"]
    col = recency_colour(r["days"])
    warm = recency_colour(max(r["days"], 900))
    pa = rng.uniform(0, math.pi)
    if r["kind"] == "bcg":
        q = 0.78
        cv.sersic(x, y, R * 2.2, 1.5, q * 0.92, pa, 0.012, warm * 0.9 + 0.1, extent=4.0)  # ICL
        cv.sersic(x, y, R / 2.6, 4, q, pa, 0.8, warm * 0.75 + col * 0.25, extent=8)
        # gravitationally lensed arc of a blue background galaxy
        ar = R * 1.75
        a0 = rng.uniform(0, 2 * math.pi)
        for t in np.linspace(-0.45, 0.45, 70):
            a = a0 + t
            cv.gauss(x + ar * math.cos(a), y + ar * math.sin(a), 2.0,
                     0.035 * math.exp(-(t / 0.28) ** 2), np.array((0.55, 0.75, 1.3), np.float32))
        for t in np.linspace(-0.15, 0.15, 25):  # fainter counter-image
            a = a0 + math.pi + t
            cv.gauss(x + ar * 0.8 * math.cos(a), y + ar * 0.8 * math.sin(a), 1.6,
                     0.02 * math.exp(-(t / 0.1) ** 2), np.array((0.55, 0.75, 1.3), np.float32))
        # a few dwarf companions / globular-cluster population
        for _ in range(40):
            rr, aa = R * abs(rng.normal(0, 1.2)) + R * 0.5, rng.uniform(0, 2 * math.pi)
            cv.gauss(x + rr * math.cos(aa), y + rr * math.sin(aa), 0.7,
                     rng.uniform(0.01, 0.05), warm)
    elif r["kind"] == "elliptical":
        cv.sersic(x, y, R / 2.8, 4, rng.uniform(0.6, 0.95), pa, 0.9, col)
    elif r["kind"] == "spiral":
        q = rng.uniform(0.62, 0.85)
        h = R / 2.4
        cv.sersic(x, y, h * 0.4, 3, min(q * 1.3, 0.95), pa, 1.0, warm * 0.6 + col * 0.4)
        knots = cv.spiral_disk(x, y, h, q, pa, 0.9, col, rng, arms=2,
                               pitch_deg=rng.uniform(14, 22))
        blue = recency_colour(min(r["days"], 3)) * 0.4 + col * 0.6
        for kx, ky, rel in knots:
            cv.gauss(kx, ky, rng.uniform(0.9, 1.8), rng.uniform(0.08, 0.25) / (0.5 + rel * 0.3),
                     blue)
    else:  # irregular
        q = rng.uniform(0.45, 0.8)
        cv.sersic(x, y, R / 2.4, 1, q, pa, 0.12, col)
        c, s_ = math.cos(pa), math.sin(pa)
        for _ in range(int(14 + R / 2)):
            u, v = rng.normal(0, R * 0.36), rng.normal(0, R * 0.36 * q)
            cv.gauss(x + u * c - v * s_, y + u * s_ + v * c, rng.uniform(0.8, max(1.2, R * 0.08)),
                     rng.uniform(0.04, 0.4), col * rng.uniform(0.85, 1.15))
    if r.get("fork"):
        # tidal tail pointing away from the cluster centre: infalling galaxy
        ang = math.atan2(r["y"] - H * 0.5, r["x"] - W * 0.5)
        bend = rng.choice([-1, 1]) * 0.9
        for t in np.linspace(0.15, 1.0, 90):
            L = R * 4.0 * t
            a = ang + bend * t
            cv.gauss(x + L * math.cos(a), y + L * math.sin(a), 1.5 + 2.5 * t,
                     0.035 * (1 - t) ** 1.3, col)
        cv.sersic(x, y, R / 3, 1.5, 0.7, ang, 0.6, col)


def lupton(img, Q=22.0, stretch=0.09):
    I = img.mean(axis=2) + 1e-6
    f = np.arcsinh(Q * I / stretch) / Q
    out = 1.8 * img * (f / I)[..., None]
    m = out.max(axis=2, keepdims=True) + 1e-9
    out = np.where(m > 1, out / m, out)
    return np.clip(out, 0, 1)


def annotate(rgb, repos, today, user):
    im = Image.fromarray(rgb).convert("RGBA")
    layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    f_name = ImageFont.truetype(str(FONT_DIR / "DejaVuSans-Bold.ttf"), 15)
    f_meta = ImageFont.truetype(str(FONT_DIR / "DejaVuSansMono.ttf"), 12)
    f_head = ImageFont.truetype(str(FONT_DIR / "DejaVuSansMono.ttf"), 13)
    for r in repos:
        y0 = r["y"] + r["radius"] * (1.05 if r["kind"] != "bcg" else 0.95) + 10
        name = r["label"]
        lang = r.get("language") or ""
        meta = f'{r["commits"]} commit{"s" if r["commits"] != 1 else ""}' + (f" · {lang}" if lang else "")
        if r.get("fork"):
            meta += " · fork"
        for text, font, fill, dy in ((name, f_name, (232, 236, 244, 235), 0),
                                     (meta, f_meta, (160, 170, 188, 220), 19)):
            tw = d.textlength(text, font=font)
            d.text((r["x"] - tw / 2 + 1, y0 + dy + 1), text, font=font, fill=(0, 0, 0, 160))
            d.text((r["x"] - tw / 2, y0 + dy), text, font=font, fill=fill)
    # header
    d.text((26, 20), f"{user.upper()} CLUSTER", font=f_head, fill=(220, 226, 238, 230))
    d.text((26, 39), f"{len(repos)} members · updated {today.isoformat()}", font=f_meta,
           fill=(140, 150, 168, 210))
    # colour bar legend: last commit
    bx, by, bw, bh = W - 236, H - 40, 200, 6
    for i in range(bw):
        days = 10 ** (i / bw * math.log10(1500)) - 1
        c = recency_colour(days)
        c = np.clip(c / c.max(), 0, 1) * 235
        d.line([(bx + i, by), (bx + i, by + bh)], fill=tuple(int(v) for v in c) + (230,))
    d.text((bx, by - 18), "last commit", font=f_meta, fill=(160, 170, 188, 220))
    d.text((bx, by + 10), "now", font=f_meta, fill=(140, 150, 168, 210))
    tw = d.textlength("4 yr ago", font=f_meta)
    d.text((bx + bw - tw, by + 10), "4 yr ago", font=f_meta, fill=(140, 150, 168, 210))
    # compass, for astronomers
    cxn, cyn = W - 44, 56
    d.line([(cxn, cyn), (cxn, cyn - 26)], fill=(150, 160, 178, 200), width=1)
    d.line([(cxn, cyn), (cxn - 26, cyn)], fill=(150, 160, 178, 200), width=1)
    d.text((cxn - 4, cyn - 42), "N", font=f_meta, fill=(150, 160, 178, 200))
    d.text((cxn - 42, cyn - 8), "E", font=f_meta, fill=(150, 160, 178, 200))
    im = Image.alpha_composite(im, layer)
    # rounded corners
    mask = Image.new("L", im.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, W - 1, H - 1], radius=16, fill=255)
    im.putalpha(mask)
    return im


def render(data_path, config_path, out_path):
    repos, today, user = load(data_path, config_path)
    layout(repos)
    cv = Canvas()
    stars = draw_background(cv)
    for r in sorted(repos, key=lambda r: r["kind"] != "bcg"):
        draw_galaxy(cv, r)
    img = cv2.GaussianBlur(cv.img, (0, 0), 1.1)
    draw_spikes(cv := type("C", (), {"img": img})(), stars)
    img = cv.img
    img += 0.10 * cv2.GaussianBlur(img, (0, 0), 9)            # soft bloom
    noise = np.random.default_rng(7).normal(0, 0.0012, img.shape).astype(np.float32)
    img = img + noise + np.array([0.002, 0.0025, 0.004], np.float32)  # sky
    rgb = (lupton(img) * 255).astype(np.uint8)
    annotate(rgb, repos, today, user).save(out_path, quality=90, method=6)
    return repos


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=ROOT / "data" / "repos.json")
    ap.add_argument("--config", default=ROOT / "cluster.yml")
    ap.add_argument("--out", default=ROOT / "assets" / "cluster.webp")
    a = ap.parse_args()
    for r in render(a.data, a.config, a.out):
        print(f'{r["name"]:28s} {r["kind"]:10s} R={r["radius"]:5.1f} '
              f'last={r["days"]:4d}d span={r["span"]}d')
