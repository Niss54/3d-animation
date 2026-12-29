#!/usr/bin/env python3
"""
LOVE HEART  -  a 3D heart made of "I love you" in many languages.

Style : words fly in from a scattered cloud and settle into a heart, the heart turns
        half way round, white glitter flashes on it, and the Python that draws it is
        typed live underneath (layout and timing measured from the 15 s clip).
Colour: lilac-pink words, white 4-point glitter, pure black background (17 s clip).

    pip install numpy opencv-python pillow pygments      (ffmpeg must be on PATH)

    python love_heart.py                        # -> love_heart.mp4  (720x1280, 30 fps, 15 s)
    python love_heart.py --scale 1.5            # 1080x1920
    python love_heart.py --no-code              # heart only (720x780)
    python love_heart.py --audio clip.mp4       # reuse the audio track of a clip
    python love_heart.py --preview 2.0 7.2      # save single frames as PNG
"""
from __future__ import annotations

import argparse
import inspect
import math
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pygments import lex
from pygments.lexers import PythonLexer
from pygments.token import Token

TAU = 2.0 * math.pi

# --------------------------------------------------------------------------- #
#  Look & timing (pixels are for a 720 x 1280 frame; --scale multiplies them)  #
# --------------------------------------------------------------------------- #
W, H = 720, 1280              # full frame
STAGE_H = 780                 # heart stage on top, code panel below
FPS, SECONDS = 30, 15.0

HEART_CX, HEART_CY = 360.0, 381.0   # heart centre on the stage
SCALE = 363.0                       # px per heart unit (half width = 1 unit)
CAM = 4.8                           # camera distance (heart units) -> perspective
SOFTNESS = 0.036                    # rounds the cusp and the tip of the outline
THICKNESS = 0.17                    # half thickness of the pillow-shaped heart

BASE_PX = 18.0                      # nominal word size
WEIGHT = 360                        # font weight of the words (light-regular)
ROW = 15.5 / SCALE                  # distance between text rows
INTRO_FLIGHT = 1.0                 # seconds a word needs to fly into place

DEPTH_DIM, BACK_DIM = 0.12, 0.33    # far / back-facing words get darker
INNER_DIM = 0.60                    # the two layers hidden inside the heart
# (distance from the middle in units of the surface depth, row offset, extra dimming)
LAYERS = ((1.0, 0.0, 1.0), (-1.0, 0.5, 1.0), (0.45, 0.30, INNER_DIM), (-0.45, 0.80, INNER_DIM))
KEY = np.array([-0.35, 0.45, 0.82]); KEY /= np.linalg.norm(KEY)
BRIGHT = np.array([236.0, 192.0, 212.0])      # lilac-pink of the 17 s clip
GLOW_TINT_1 = np.array([1.00, 0.62, 0.92])    # tight halo
GLOW_TINT_2 = np.array([0.95, 0.45, 0.85])    # wide halo
GLOW_1, GLOW_2 = 0.24, 0.32

N_AMBIENT, N_GLITTER, N_FLYERS = 34, 260, 70
GLITTER_SHARPNESS = 3.5

PANEL_TITLE = "love_heart.py"
CODE_COLS = 64

# word, font group, language tag (only used to pick the right CJK flavour)
PHRASES = [
    ("I love you", "latin", ""), ("Te amo", "latin", ""), ("Je t'aime", "latin", ""),
    ("Ich liebe dich", "latin", ""), ("Ti amo", "latin", ""), ("Eu te amo", "latin", ""),
    ("Amo te", "latin", ""), ("Jag älskar dig", "latin", ""), ("Ég elska þig", "latin", ""),
    ("Ik hou van jou", "latin", ""), ("Szeretlek", "latin", ""), ("Te iubesc", "latin", ""),
    ("Kocham cię", "latin", ""), ("Rakastan sinua", "latin", ""), ("Anh yêu em", "latin", ""),
    ("Is breá liom thú", "latin", ""), ("Nakupenda", "latin", ""), ("Səni sevirəm", "latin", ""),
    ("Я тебя люблю", "latin", ""), ("Я тебе кохаю", "latin", ""), ("Σ' αγαπώ", "latin", ""),
    ("我爱你", "cjk", "zh"), ("愛してる", "cjk", "ja"), ("사랑해요", "cjk", "ko"),
    ("मैं तुमसे प्यार करता हूँ", "devanagari", ""), ("אני אוהב אותך", "hebrew", ""),
    ("أحبك", "arabic", ""), ("ฉันรักคุณ", "thai", ""),
]


# --------------------------------------------------------------------------- #
#  small helpers                                                               #
# --------------------------------------------------------------------------- #
def smoothstep(a, b, x):
    u = np.clip((np.asarray(x, dtype=float) - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def ease_out(u):
    return 1.0 - (1.0 - np.clip(u, 0.0, 1.0)) ** 2


# Heart angle in degrees, measured frame by frame from the 15 s clip: the heart is
# already turned a little when the words land, creeps round slowly, cruises at about
# 18-20 deg/s and eases out to face the camera again (a heart looks the same at 180).
YAW_KEYS = [(0.0, -17.5), (1.0, -17.0), (1.5, -14.0), (2.0, -9.0), (2.5, -4.0), (3.0, 1.8),
            (3.5, 7.4), (4.0, 12.9), (4.5, 18.6), (5.0, 24.7), (5.5, 31.5), (6.0, 38.9),
            (6.5, 46.7), (7.0, 55.0), (7.5, 63.7), (8.0, 72.7), (8.5, 82.0), (9.0, 91.5),
            (9.5, 101.0), (10.0, 110.4), (10.5, 119.8), (11.0, 128.8), (11.5, 137.4),
            (12.0, 145.6), (12.5, 153.1), (13.0, 159.9), (13.5, 165.9), (14.0, 170.9),
            (14.5, 174.8), (15.0, 177.6), (16.0, 180.5), (40.0, 181.0)]


def yaw_at(t: float) -> float:
    """Catmull-Rom interpolation of YAW_KEYS, returned in radians."""
    ts = np.array([k[0] for k in YAW_KEYS])
    ys = np.array([k[1] for k in YAW_KEYS])
    i = int(np.clip(np.searchsorted(ts, t, side="right") - 1, 0, len(ts) - 2))
    u = (min(max(t, ts[0]), ts[-1]) - ts[i]) / (ts[i + 1] - ts[i])
    p0, p1, p2, p3 = ys[max(i - 1, 0)], ys[i], ys[i + 1], ys[min(i + 2, len(ys) - 1)]
    v = 0.5 * (2 * p1 + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u
               + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3)
    return math.radians(v)


# --------------------------------------------------------------------------- #
#  heart geometry                                                              #
# --------------------------------------------------------------------------- #
def heart_outline(samples: int = 720) -> np.ndarray:
    """Classic heart curve, resampled evenly and softened with a Gaussian."""
    t = np.linspace(0.0, TAU, 4096, endpoint=False)
    x = np.sin(t) ** 3
    y = (13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)) / 16
    step = np.hypot(np.diff(x, append=x[0]), np.diff(y, append=y[0]))
    length = np.concatenate([[0.0], np.cumsum(step)])
    even = np.linspace(0, length[-1], samples, endpoint=False)
    x = np.interp(even, length, np.append(x, x[0]))
    y = np.interp(even, length, np.append(y, y[0]))
    sigma = SOFTNESS * samples
    blur = np.exp(-0.5 * (np.fft.fftfreq(samples) * TAU * sigma) ** 2)
    x = np.real(np.fft.ifft(np.fft.fft(x) * blur))
    y = np.real(np.fft.ifft(np.fft.fft(y) * blur))
    scale = 1.0 / np.abs(x).max()
    y = (y - 0.5 * (y.max() + y.min())) * scale
    return np.stack([x * scale, y], axis=1)


def edge_distance(outline: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    a, b = outline, np.roll(outline, -1, axis=0)
    ab = b - a
    ab2 = (ab ** 2).sum(1)
    out = np.empty(len(x))
    for i in range(0, len(x), 512):
        p = np.stack([x[i:i + 512], y[i:i + 512]], 1)[:, None, :]
        t = np.clip(((p - a) * ab).sum(2) / ab2, 0.0, 1.0)
        d = p - (a + t[..., None] * ab)
        out[i:i + 512] = np.sqrt((d ** 2).sum(2)).min(1)
    return out


def heart_depth(outline: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return THICKNESS * np.sqrt(np.clip(edge_distance(outline, x, y) / 0.55, 0.0, 1.0))


def row_spans(outline: np.ndarray, y: float):
    """Horizontal intervals of the heart interior at height y."""
    a, b = outline, np.roll(outline, -1, axis=0)
    hit = (a[:, 1] <= y) != (b[:, 1] <= y)
    t = (y - a[hit, 1]) / (b[hit, 1] - a[hit, 1])
    xs = np.sort(a[hit, 0] + t * (b[hit, 0] - a[hit, 0]))
    return list(zip(xs[0::2], xs[1::2]))


# --------------------------------------------------------------------------- #
#  fonts                                                                       #
# --------------------------------------------------------------------------- #
FONT_NAMES = {
    "latin": ["OpenSans[wdth,wght].ttf", "SegoeUI.ttf", "segoeui.ttf", "NotoSans-Regular.ttf",
              "Roboto-Regular.ttf", "DejaVuSans.ttf", "arial.ttf", "Arial.ttf"],
    "cjk": ["NotoSansCJK-Regular.ttc", "NotoSansCJKsc-Regular.otf", "msyh.ttc", "YuGothR.ttc",
            "malgun.ttf", "PingFang.ttc", "wqy-microhei.ttc", "DroidSansFallbackFull.ttf"],
    "devanagari": ["NotoSansDevanagari-Regular.ttf", "Nirmala.ttf", "NirmalaUI.ttf", "Kohinoor.ttc"],
    "hebrew": ["DejaVuSans.ttf", "NotoSansHebrew-Regular.ttf", "segoeui.ttf", "arial.ttf"],
    "arabic": ["DejaVuSans.ttf", "NotoSansArabic-Regular.ttf", "segoeui.ttf", "arial.ttf"],
    "thai": ["NotoSansThai-Regular.ttf", "Loma.otf", "LeelawUI.ttf", "Tahoma.ttf"],
    "mono": ["DejaVuSansMono.ttf", "Consolas.ttf", "consola.ttf", "CascadiaMono.ttf",
             "LiberationMono-Regular.ttf", "Menlo.ttc", "Courier New.ttf"],
}
CJK_INDEX = {"ja": 0, "ko": 1, "zh": 2}      # order inside NotoSansCJK-Regular.ttc
NOTO_URL = ("https://github.com/notofonts/notofonts.github.io/raw/main/fonts/"
            "{n}/hinted/ttf/{n}-Regular.ttf")
SEARCH_DIRS = [Path(__file__).resolve().parent / "fonts", Path("fonts"),
               Path("/usr/share/fonts"), Path("/usr/local/share/fonts"), Path.home() / ".fonts",
               Path.home() / ".local/share/fonts", Path("C:/Windows/Fonts"),
               Path("/System/Library/Fonts"), Path("/Library/Fonts"),
               Path.home() / "Library/Fonts"]


class Fonts:
    def __init__(self):
        self.index, self.cache = {}, {}
        for d in SEARCH_DIRS:
            if d.is_dir():
                for root, _, files in os.walk(d):
                    for f in files:
                        self.index.setdefault(f, Path(root) / f)
        for group, noto in (("devanagari", "NotoSansDevanagari"), ("thai", "NotoSansThai")):
            if self.path(group) is None:                    # tiny download, only if missing
                self.download(noto)

    def download(self, name):
        dst = SEARCH_DIRS[0] / f"{name}-Regular.ttf"
        try:
            dst.parent.mkdir(exist_ok=True)
            urllib.request.urlretrieve(NOTO_URL.format(n=name), dst)
            self.index[dst.name] = dst
        except Exception as e:                              # offline: that script is skipped
            print(f"  (could not fetch {name}: {e})", file=sys.stderr)

    def path(self, group):
        for n in FONT_NAMES[group]:
            if n in self.index:
                return self.index[n]
        return None

    def get(self, group, lang, size):
        key = (group, lang, round(size, 2))
        if key not in self.cache:
            p = self.path(group)
            if p is None:
                self.cache[key] = None
                return None
            idx = CJK_INDEX.get(lang, 0) if (group == "cjk" and p.suffix == ".ttc") else 0
            font = ImageFont.truetype(str(p), size, index=idx)
            if group == "latin" and "wght" in p.name:      # variable font: pick the weight
                try:
                    axes = font.get_variation_axes()
                    font.set_variation_by_axes([
                        WEIGHT if "eight" in str(a["name"]) else a["default"] for a in axes])
                except Exception:
                    pass
            self.cache[key] = font
        return self.cache[key]


# --------------------------------------------------------------------------- #
#  word sprites (anti-aliased alpha masks, rendered on demand)                 #
# --------------------------------------------------------------------------- #
class WordSprites:
    PX_MIN, STEP = 4.0, 1.03

    def __init__(self, fonts: Fonts):
        self.fonts, self.cache = fonts, {}

    def level(self, px):
        return max(0, int(round(math.log(max(px, self.PX_MIN) / self.PX_MIN) / math.log(self.STEP))))

    def get(self, pi: int, px: float):
        lv = self.level(px)
        key = (pi, lv)
        if key not in self.cache:
            text, group, lang = PHRASES[pi]
            size = self.PX_MIN * self.STEP ** lv
            font = self.fonts.get(group, lang, size)
            l, t, r, b = font.getbbox(text, anchor="ls")
            pad = 2
            img = Image.new("L", (int(r - l) + 2 * pad + 1, int(b - t) + 2 * pad + 1), 0)
            ImageDraw.Draw(img).text((pad - l, pad - t), text, font=font, fill=255, anchor="ls")
            self.cache[key] = (img, pad - t, size)          # image, baseline row, true size
        return self.cache[key]


# --------------------------------------------------------------------------- #
#  the word heart                                                              #
# --------------------------------------------------------------------------- #
class WordHeart:
    """Words sit on the front and back surface of a pillow-shaped heart in text rows.
    Each word starts at a scattered spot (cylindrical coords) and flies to its anchor."""

    def __init__(self, rng, outline, widths_px):
        rows = []
        top, bottom = outline[:, 1].max() - 0.01, outline[:, 1].min() + 0.02
        for layer, offset, dim in LAYERS:
            y = top - offset * ROW
            while y > bottom:
                for xa, xb in row_spans(outline, y):
                    x = xa - rng.uniform(0.0, 12.0) / SCALE
                    limit = xb + 10.0 / SCALE            # words may poke out a little (ragged edge)
                    while True:
                        fit = [p for p in range(len(PHRASES)) if widths_px[p] * 0.84 / SCALE <= limit - x]
                        if not fit:
                            break
                        p = fit[int(rng.integers(len(fit)))]
                        m = rng.uniform(0.84, 1.18)
                        while widths_px[p] * m / SCALE > limit - x:
                            m *= 0.97
                        w = widths_px[p] * m / SCALE
                        rows.append((p, m, x + 0.5 * w, y + rng.normal(0, 0.004), layer, dim))
                        x += w + rng.uniform(-0.010, 0.012)
                y -= ROW * rng.uniform(0.97, 1.03)
        self.n = n = len(rows)
        self.phrase = np.array([r[0] for r in rows])
        self.size = np.array([r[1] for r in rows])
        ax = np.array([r[2] for r in rows])
        ay = np.array([r[3] for r in rows])
        layer = np.array([r[4] for r in rows])
        self.dim = np.array([r[5] for r in rows])
        d = heart_depth(outline, ax, ay)
        az = layer * d
        layer = np.sign(layer)                       # inner layers face the same way as their side
        e = 0.012
        dx = (heart_depth(outline, ax + e, ay) - heart_depth(outline, ax - e, ay)) / (2 * e)
        dy = (heart_depth(outline, ax, ay + e) - heart_depth(outline, ax, ay - e)) / (2 * e)
        nrm = np.stack([-dx, -dy, layer], 1)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        self.normal = nrm
        self.bright = rng.uniform(0.9, 1.06, n)
        # cylindrical coordinates of the anchors
        self.cyl = np.stack([np.hypot(ax, az), np.arctan2(az, ax), ay], 1)
        # scattered start: random screen position and depth, converted back to world space
        sz = rng.uniform(-2.3, 1.0, n)
        zoom = CAM / (CAM - sz)
        sx = (rng.uniform(-0.05, 1.05, n) * W - HEART_CX) / (SCALE * zoom)
        sy = -(rng.uniform(-0.03, 1.03, n) * STAGE_H - HEART_CY) / (SCALE * zoom)
        sa = np.arctan2(sz, sx)
        sa = self.cyl[:, 1] + (sa - self.cyl[:, 1] + math.pi) % TAU - math.pi
        self.scatter = np.stack([np.hypot(sx, sz), sa, sy], 1)
        self.start = rng.uniform(0.20, 1.05, n)

    def positions(self, t: float):
        """World position of every word at time t (before the heart turns)."""
        grow = ease_out((t - self.start) / INTRO_FLIGHT)
        r, a, y = (self.scatter[:, k] + (self.cyl[:, k] - self.scatter[:, k]) * grow
                   for k in range(3))
        return r * np.cos(a), y, r * np.sin(a), grow

    def shade(self, zr, normal_r, grow):
        depth = DEPTH_DIM + (1 - DEPTH_DIM) * smoothstep(-2.4, 0.25, zr) ** 1.3
        facing = normal_r[:, 2] * grow + (1.0 - grow)        # words in flight face the camera
        back = BACK_DIM + (1 - BACK_DIM) * smoothstep(-0.2, 0.4, facing)
        lit = 0.72 + 0.28 * np.maximum(normal_r @ KEY, 0.0)
        return depth * back * lit


# --------------------------------------------------------------------------- #
#  glitter                                                                     #
# --------------------------------------------------------------------------- #
class StarSprites:
    """4-point star with a soft core, cached by pixel radius."""

    def __init__(self):
        n = 241
        c = n // 2
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
        u, v = (xx - c) / c, (yy - c) / c
        r = np.hypot(u, v)

        def arm(a, b):
            return np.clip(1 - np.abs(a), 0, 1) ** 1.7 * np.exp(
                -0.5 * (b / (0.006 + 0.05 * np.clip(1 - np.abs(a), 0, 1) ** 1.6)) ** 2)

        star = np.maximum(arm(u, v), arm(v, u)) * 0.95
        star += 0.9 * np.exp(-(r / 0.075) ** 2) + 0.30 * np.exp(-(r / 0.26) ** 2)
        self.master = (star / star.max()).astype(np.float32)
        self.cache = {}

    def get(self, radius: int):
        if radius not in self.cache:
            s = 2 * radius + 1
            self.cache[radius] = cv2.resize(self.master, (s, s), interpolation=cv2.INTER_AREA)
        return self.cache[radius]

    def add(self, img, sx, sy, radius, amount, tint):
        radius = int(max(3, min(radius * 1.9, 110)))
        x0, y0 = int(round(sx)) - radius, int(round(sy)) - radius
        x1, y1 = x0 + 2 * radius + 1, y0 + 2 * radius + 1
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, img.shape[1]), min(y1, img.shape[0])
        if cx0 >= cx1 or cy0 >= cy1:
            return
        sp = self.get(radius)[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
        img[cy0:cy1, cx0:cx1] += sp[..., None] * (amount * tint)


class Sparkles:
    def __init__(self, rng, outline, heart: WordHeart):
        top, bottom = outline[:, 1].max(), outline[:, 1].min()
        # ambient twinkles around the heart (fixed on screen)
        amb = []
        while len(amb) < N_AMBIENT:
            sx, sy = rng.uniform(0.0, 1.0) * W, rng.uniform(0.0, 1.0) * STAGE_H
            ux, uy = (sx - HEART_CX) / SCALE, -(sy - HEART_CY) / SCALE
            if any(xa - 0.08 < ux < xb + 0.08 for xa, xb in row_spans(outline, uy)):
                continue
            amb.append((sx, sy))
        self.amb = np.array(amb)
        self.amb_rate = rng.uniform(0.25, 0.8, N_AMBIENT)
        self.amb_phase = rng.uniform(0, 1, N_AMBIENT)
        self.amb_size = rng.uniform(8.0, 24.0, N_AMBIENT)
        self.amb_gain = rng.uniform(0.8, 1.3, N_AMBIENT)
        # glitter that lives on the heart surface and turns with it
        pts = []
        while len(pts) < N_GLITTER:
            y = rng.uniform(bottom, top)
            sp = row_spans(outline, y)
            if not sp:
                continue
            xa, xb = sp[int(rng.integers(len(sp)))]
            pts.append((rng.uniform(xa, xb), y))
        pts = np.array(pts)
        side = np.where(rng.uniform(size=N_GLITTER) < 0.72, 1.0, -1.0)
        d = heart_depth(outline, pts[:, 0], pts[:, 1])
        self.gl = np.stack([pts[:, 0], pts[:, 1], side * (d + 0.015)], 1)
        e = 0.012
        dx = (heart_depth(outline, pts[:, 0] + e, pts[:, 1]) - heart_depth(outline, pts[:, 0] - e, pts[:, 1])) / (2 * e)
        dy = (heart_depth(outline, pts[:, 0], pts[:, 1] + e) - heart_depth(outline, pts[:, 0], pts[:, 1] - e)) / (2 * e)
        nrm = np.stack([-dx, -dy, side], 1)
        self.gl_n = nrm / np.linalg.norm(nrm, axis=1, keepdims=True)
        self.gl_rate = rng.uniform(0.5, 1.9, N_GLITTER)
        self.gl_phase = rng.uniform(0, 1, N_GLITTER)
        self.gl_size = rng.uniform(6.0, 22.0, N_GLITTER)
        self.gl_arrive = rng.uniform(1.0, 2.1, N_GLITTER)
        # sparkles that fly in during the intro
        self.fly_from = np.stack([rng.uniform(0, W, N_FLYERS), rng.uniform(0, STAGE_H, N_FLYERS)], 1)
        j = rng.integers(0, N_GLITTER, N_FLYERS)
        self.fly_to = np.stack([HEART_CX + self.gl[j, 0] * SCALE, HEART_CY - self.gl[j, 1] * SCALE], 1)
        self.fly_start = rng.uniform(0.02, 0.9, N_FLYERS)
        self.fly_size = rng.uniform(7.0, 26.0, N_FLYERS)
        self.fly_twinkle = rng.uniform(0, TAU, N_FLYERS)

    def items(self, t: float, yaw: float):
        """(x, y, radius, amount, tint) for every sparkle that is lit at time t."""
        out = []
        # ambient
        calm = smoothstep(0.9, 1.6, t)
        light = (0.5 + 0.5 * np.sin(TAU * (self.amb_rate * t + self.amb_phase))) ** 2
        for i in np.nonzero(light * calm > 0.03)[0]:
            out.append((*self.amb[i], self.amb_size[i], self.amb_gain[i] * light[i] * calm,
                        (1.0, 0.90, 0.97)))
        # glitter on the turning heart
        c, s = math.cos(yaw), math.sin(yaw)
        x, y, z = self.gl[:, 0], self.gl[:, 1], self.gl[:, 2]
        xr, zr = x * c + z * s, -x * s + z * c
        nz = -self.gl_n[:, 0] * s + self.gl_n[:, 2] * c
        zoom = CAM / (CAM - zr)
        sx, sy = HEART_CX + xr * SCALE * zoom, HEART_CY - y * SCALE * zoom
        arrive = smoothstep(self.gl_arrive, self.gl_arrive + 0.5, t)
        flash = (0.5 + 0.5 * np.sin(TAU * (self.gl_rate * t + self.gl_phase))) ** GLITTER_SHARPNESS
        seen = 0.18 + 0.82 * smoothstep(-0.15, 0.3, nz)
        amount = flash * arrive * seen
        for i in np.nonzero(amount > 0.04)[0]:
            out.append((sx[i], sy[i], self.gl_size[i] * zoom[i], min(1.3, amount[i] * 1.9), (1.0, 0.95, 1.0)))
        # intro flyers
        prog = (t - self.fly_start) / 0.85
        live = (prog > 0) & (prog < 1)
        e = ease_out(prog)
        fx = self.fly_from[:, 0] + (self.fly_to[:, 0] - self.fly_from[:, 0]) * e
        fy = self.fly_from[:, 1] + (self.fly_to[:, 1] - self.fly_from[:, 1]) * e
        lit = np.sin(math.pi * np.clip(prog, 0, 1)) * (0.6 + 0.4 * np.sin(18 * t + self.fly_twinkle))
        for i in np.nonzero(live)[0]:
            out.append((fx[i], fy[i], self.fly_size[i] * 1.5 * (0.55 + 0.45 * lit[i]), min(1.3, lit[i] * 2.4), (1.0, 0.96, 1.0)))
        return out


# --------------------------------------------------------------------------- #
#  the heart stage                                                             #
# --------------------------------------------------------------------------- #
class Stage:
    def __init__(self, k: float, ss: int, seed: int = 11):
        self.k, self.ss = k, ss
        self.w, self.h = int(round(W * k)), int(round(STAGE_H * k))
        rng = np.random.default_rng(seed)
        self.outline = heart_outline()
        self.fonts = Fonts()
        missing = [p[0] for p in PHRASES if self.fonts.path(p[1]) is None]
        if missing:
            print("  missing fonts, skipping:", ", ".join(missing), file=sys.stderr)
            PHRASES[:] = [p for p in PHRASES if p[0] not in missing]
        self.sprites = WordSprites(self.fonts)
        widths = [self.fonts.get(g, l, BASE_PX).getlength(t) for t, g, l in PHRASES]
        self.heart = WordHeart(rng, self.outline, widths)
        self.sparkles = Sparkles(rng, self.outline, self.heart)
        self.star = StarSprites()

    def draw_words(self, t: float, yaw: float) -> np.ndarray:
        hp, ss, f = self.heart, self.ss, self.k * self.ss
        x, y, z, grow = hp.positions(t)
        c, s = math.cos(yaw), math.sin(yaw)
        xr, zr = x * c + z * s, -x * s + z * c
        n = hp.normal
        nr = np.stack([n[:, 0] * c + n[:, 2] * s, n[:, 1], -n[:, 0] * s + n[:, 2] * c], 1)
        zoom = CAM / (CAM - zr)
        sx = (HEART_CX + xr * SCALE * zoom) * f
        sy = (HEART_CY - y * SCALE * zoom) * f
        seen = smoothstep(hp.start - 0.12, hp.start, t)
        lum = hp.shade(zr, nr, grow) * hp.bright * hp.dim * seen * (0.28 + 0.72 * grow ** 0.8)
        canvas = Image.new("RGB", (self.w * ss, self.h * ss))
        for i in np.argsort(zr):
            if seen[i] < 0.02:
                continue
            px = BASE_PX * hp.size[i] * zoom[i] * f
            img, base, true_px = self.sprites.get(int(hp.phrase[i]), px)
            x0 = int(round(sx[i] - img.width / 2))
            y0 = int(round(sy[i] + 0.32 * px - base))
            if x0 > canvas.width or y0 > canvas.height or x0 + img.width < 0 or y0 + img.height < 0:
                continue
            v = float(lum[i])
            col = (int(min(255, BRIGHT[0] * v)), int(min(255, BRIGHT[1] * v ** 1.18)),
                   int(min(255, BRIGHT[2] * v ** 1.05)))
            canvas.paste(col, (x0, y0), img)
        arr = np.asarray(canvas)
        if ss > 1:
            arr = cv2.resize(arr, (self.w, self.h), interpolation=cv2.INTER_AREA)
        return arr

    def render(self, t: float) -> np.ndarray:
        yaw = yaw_at(t)
        img = self.draw_words(t, yaw).astype(np.float32) / 255.0
        k = self.k
        halo1 = cv2.GaussianBlur(img, (0, 0), 1.7 * k)
        small = cv2.resize(img, (self.w // 3, self.h // 3), interpolation=cv2.INTER_AREA)
        halo2 = cv2.resize(cv2.GaussianBlur(small, (0, 0), 4.2 * k), (self.w, self.h),
                           interpolation=cv2.INTER_LINEAR)
        img = img + GLOW_1 * halo1 * GLOW_TINT_1 + GLOW_2 * halo2 * GLOW_TINT_2
        for sx, sy, rad, amt, tint in self.sparkles.items(t, yaw):
            self.star.add(img, sx * k, sy * k, rad * k, amt, np.array(tint, np.float32))
        return (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


# --------------------------------------------------------------------------- #
#  code panel (types its own source code)                                      #
# --------------------------------------------------------------------------- #
CODE_COLORS = {
    "kw": (255, 123, 114), "fn": (121, 175, 232), "ty": (78, 201, 176), "num": (229, 181, 103),
    "str": (158, 206, 140), "com": (110, 118, 129), "def": (220, 222, 226), "ln": (118, 122, 130),
}


def token_color(tok):
    if tok in Token.Keyword or tok in Token.Operator.Word:
        return CODE_COLORS["kw"]
    if tok in Token.Name.Function:
        return CODE_COLORS["fn"]
    if tok in Token.Name.Builtin or tok in Token.Name.Class or tok in Token.Name.Decorator:
        return CODE_COLORS["ty"]
    if tok in Token.Number:
        return CODE_COLORS["num"]
    if tok in Token.String:
        return CODE_COLORS["str"]
    if tok in Token.Comment:
        return CODE_COLORS["com"]
    return CODE_COLORS["def"]


def wrap_row(text, colors, cols=CODE_COLS):
    indent = len(text) - len(text.lstrip(" "))
    rows = []
    while len(text) > cols:
        cut = text.rfind(" ", indent + 1, cols + 1)
        if cut <= 0:
            cut = cols
        rows.append((text[:cut], colors[:cut]))
        rest = text[cut:].lstrip(" ")
        cut2 = len(text) - len(rest)
        text = " " * (indent + 4) + rest
        colors = [None] * (indent + 4) + colors[cut2:]
    rows.append((text, colors))
    return rows


def build_code_rows(objs):
    """[(line number | None, [(text, colour), ...])] for the chosen functions of this very file."""
    rows = []
    for obj in objs:
        lines, first = inspect.getsourcelines(obj)
        text = "".join(lines).expandtabs(4)
        colors = [[] for _ in text.split("\n")]
        li = 0
        for tok, val in lex(text, PythonLexer()):
            col = token_color(tok)
            for ch in val:
                if ch == "\n":
                    li += 1
                else:
                    colors[li].append(col)
        for i, ln in enumerate(text.rstrip("\n").split("\n")):
            for j, (t, cc) in enumerate(wrap_row(ln, colors[i])):
                runs, cur = [], None
                for ch, col in zip(t, cc):
                    col = col or CODE_COLORS["def"]
                    if cur and cur[1] == col:
                        cur[0] += ch
                    else:
                        cur = [ch, col]
                        runs.append(cur)
                rows.append((first + i if j == 0 else None, runs))
        rows.append((None, []))                       # gap between chunks
    return rows[:-1]


class CodePanel:
    ROW_H, ROW0, TITLE_Y, LAST_ROW = 19.5, 98.0, 28.0, 18

    def __init__(self, k, title, objs, fonts: Fonts):
        self.k, self.title = k, title
        self.mono = ImageFont.truetype(str(fonts.path("mono")), 14.1 * k)
        self.head = fonts.get("latin", "", 20.5 * k)
        self.cw = self.mono.getlength("M")
        self.rows = build_code_rows(objs)
        self.start = np.cumsum([0] + [sum(len(t) for t, _ in r[1]) + 1 for r in self.rows])
        self.total = int(self.start[-1])
        self.h = int(round((H - STAGE_H) * k))
        self.w = int(round(W * k))

    def typed(self, t):
        first = 0.30 * self.total                      # the panel starts half-filled, like the clip
        return min(self.total, first + (self.total - first) * t / (SECONDS - 0.5))

    def render(self, t: float) -> np.ndarray:
        k = self.k
        n = self.typed(t)
        cur = int(np.searchsorted(self.start, n, side="right") - 1)
        cur = min(cur, len(self.rows) - 1)
        frac = (n - self.start[cur]) / max(1, self.start[cur + 1] - self.start[cur])
        scroll = max(0.0, cur + min(1.0, frac) - self.LAST_ROW)
        img = Image.new("RGB", (self.w, self.h))
        d = ImageDraw.Draw(img)
        d.text((38 * k, self.TITLE_Y * k), self.title, font=self.head, fill=(255, 255, 255), anchor="lm")
        cursor = None
        for j in range(max(0, int(scroll) - 1), min(len(self.rows), int(scroll) + self.LAST_ROW + 3)):
            y = (self.ROW0 + (j - scroll) * self.ROW_H) * k
            if y < 40 * k or y > (self.h - 8 * k):
                continue
            fade = float(smoothstep(58 * k, 98 * k, y))
            lineno, runs = self.rows[j]
            left = max(0, int(n - self.start[j])) if j == cur else (10 ** 9 if j < cur else 0)
            if lineno is not None and j <= cur:
                d.text((71 * k, y), str(lineno), font=self.mono, anchor="rm",
                       fill=tuple(int(c * fade) for c in CODE_COLORS["ln"]))
            x = 85 * k
            for text, col in runs:
                if left <= 0:
                    break
                text = text[:left]
                left -= len(text)
                d.text((x, y), text, font=self.mono, anchor="lm", fill=tuple(int(c * fade) for c in col))
                x += len(text) * self.cw
            if j == cur:
                cursor = (x, y)
        if cursor and (n < self.total or int(t * 2) % 2 == 0):
            x, y = cursor
            d.rectangle([x + 1, y - 9 * k, x + 1 + 3.6 * k, y + 8 * k], fill=(235, 235, 235))
        return np.asarray(img)


# --------------------------------------------------------------------------- #
#  video                                                                       #
# --------------------------------------------------------------------------- #
def open_ffmpeg(path, w, h, fps, audio, seconds):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
    if audio:
        cmd += ["-i", str(audio), "-map", "0:v", "-map", "1:a?", "-c:a", "aac", "-b:a", "128k"]
    cmd += ["-t", f"{seconds}", "-c:v", "libx264", "-preset", "slow", "-crf", "12",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="love_heart.mp4")
    ap.add_argument("--seconds", type=float, default=SECONDS)
    ap.add_argument("--fps", type=int, default=FPS)
    ap.add_argument("--scale", type=float, default=1.0, help="1.0 = 720x1280, 1.5 = 1080x1920")
    ap.add_argument("--ss", type=int, default=2, help="text supersampling (2 = smooth)")
    ap.add_argument("--no-code", action="store_true", help="heart only, no code panel")
    ap.add_argument("--title", default=PANEL_TITLE, help="text above the code")
    ap.add_argument("--audio", default=None, help="mux the audio track of this file")
    ap.add_argument("--preview", type=float, nargs="+", help="write PNG frames at these seconds")
    a = ap.parse_args()

    stage = Stage(a.scale, a.ss)
    panel = None if a.no_code else CodePanel(
        a.scale, a.title, [heart_outline, heart_depth, WordHeart.positions,
                           WordHeart.shade, Stage.draw_words], stage.fonts)

    def frame(t):
        top = stage.render(t)
        return top if panel is None else np.vstack([top, panel.render(t)])

    if a.preview:
        for t in a.preview:
            Image.fromarray(frame(t)).save(f"preview_{t:05.2f}.png")
            print("wrote", f"preview_{t:05.2f}.png")
        return

    n = int(round(a.seconds * a.fps))
    f0 = frame(0.0)
    ff = open_ffmpeg(a.out, f0.shape[1], f0.shape[0], a.fps, a.audio, a.seconds)
    for i in range(n):
        ff.stdin.write(frame(i / a.fps).tobytes())
        if i % 30 == 0:
            print(f"\r  frame {i}/{n}", end="", flush=True)
    ff.stdin.close()
    ff.wait()
    print(f"\r  done -> {a.out}            ")


if __name__ == "__main__":
    main()
