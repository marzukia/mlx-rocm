#!/usr/bin/env python3
"""Image gate v0 renderings (cloudy spec 12-08, PRE-REGISTERED in GATE-CHANGELOG
v1.2 with the md5s BEFORE the first graded run). Deterministic: fixed geometry,
fixed colors, fixed font, no randomness. Regenerating must reproduce the
committed PNGs byte-for-byte.
"""

import math

from PIL import Image, ImageDraw, ImageFont

SIZE = 512
W = (255, 255, 255)
RED = (220, 30, 30)
BLUE = (30, 60, 220)
GREEN = (30, 160, 60)
YELLOW = (230, 200, 30)
BLACK = (10, 10, 10)


def canvas():
    return Image.new("RGB", (SIZE, SIZE), W)


def v01():
    im = canvas()
    d = ImageDraw.Draw(im)
    for cx, cy in ((128, 128), (384, 128), (256, 384)):
        d.ellipse([cx - 64, cy - 64, cx + 64, cy + 64], fill=RED)
    return im


def v02():
    im = canvas()
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 255, 255], fill=BLUE)
    d.rectangle([256, 0, 511, 255], fill=GREEN)
    d.rectangle([0, 256, 255, 511], fill=RED)
    d.rectangle([256, 256, 511, 511], fill=YELLOW)
    return im


def star(cx, cy, r):
    pts = []
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5
        rr = r if i % 2 == 0 else r * 0.45
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return pts


def v04():
    im = canvas()
    d = ImageDraw.Draw(im)
    for cx, cy in ((128, 128), (384, 128), (256, 256), (128, 384), (384, 384)):
        d.polygon(star(cx, cy, 70), fill=BLACK)
    return im


def v05():
    im = canvas()
    d = ImageDraw.Draw(im)
    for cx, cy in ((170, 200), (342, 300)):
        d.polygon([(cx, cy - 90), (cx - 90, cy + 70), (cx + 90, cy + 70)], fill=BLACK)
    return im


def v03():
    im = canvas()
    d = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=140)
    d.text((SIZE // 2, SIZE // 2), "GATE42", fill=BLACK, font=font, anchor="mm")
    return im


if __name__ == "__main__":
    for name, fn in (
        ("v01", v01),
        ("v02", v02),
        ("v03", v03),
        ("v04", v04),
        ("v05", v05),
    ):
        fn().save(f"images/{name}.png")
        print("rendered", name)
