#!/usr/bin/env python3
"""
ASCII EYE - Cinematic Truecolor ASCII Eye Animation
====================================================
Created by niss (coded.by.niss)
License: MIT

Turns a close-up eye photograph into a cinema-grade, living truecolor ASCII
animation with:
  - Directional edge strokes for razor-sharp eyebrows and eyelashes
  - Warm brown iris restoration (removes harsh cool camera flash glare)
  - Stroke-by-stroke artist draw-in reveal (brow -> lashes -> iris -> shading)
  - Realistic dynamic eyelid blinking with sweeping upper lashes
  - Living ASCII shimmer, iris fiber breathing, specular catchlight glints
  - Optional eyebrow glossy sheen sweep & gentle breathing micro-zoom
  - H.264 MP4 export, animated preview GIF, PNG stills, and ANSI terminal mode

Privacy:
  Your photo and optional local `eye_config.json` stay strictly on your machine
  and are git-ignored by default so personal photos are never committed.

Usage:
  python eye_ascii.py --image your_eye.jpg
  python eye_ascii.py --image your_eye.jpg --stills 1.2 2.8 4.8 5.56 7.4
  python eye_ascii.py --image your_eye.jpg --out eye_ascii.mp4 --gif preview.gif
  python eye_ascii.py --image your_eye.jpg --cols 240 --fps 30 --duration 15
  python eye_ascii.py --image your_eye.jpg --live
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

# =============================================================================
#  DEFAULTS & BRANDING
# =============================================================================
BRAND_HANDLE = "coded.by.niss"
APP_TITLE = "ASCII EYE"

TONE_RAMP = " .',:;-~=+*xX#%@"
EDGE_CHARS = ("|", "/", "-", "\\")  # orientation buckets around 0, 45, 90, 135 deg
BG_RGB = np.array([5.0, 4.0, 7.0], dtype=np.float32)

FONT_CANDIDATES = (
    "C:/Windows/Fonts/consolab.ttf",
    "C:/Windows/Fonts/CascadiaMono.ttf",
    "C:/Windows/Fonts/consola.ttf",
    "C:/Windows/Fonts/lucon.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/Library/Fonts/Menlo.ttc",
)

UI_FONT_CANDIDATES = (
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/consolab.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/System/Library/Fonts/SFNSMono.ttf",
    "/System/Library/Fonts/Menlo.ttc",
)


# =============================================================================
#  SMALL MATH HELPERS
# =============================================================================
def smoothstep(edge0: float, edge1: float, x):
    t = np.clip((x - edge0) / np.maximum(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def ease_in_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def load_font(candidates, size: int) -> ImageFont.FreeTypeFont:
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


def build_glyph_atlas(chars: str, cw: int, ch: int, font_size: int) -> np.ndarray:
    """Pre-render anti-aliased grayscale glyph bitmaps of shape (N, ch, cw)."""
    font = load_font(FONT_CANDIDATES, font_size)
    atlas = np.zeros((len(chars), ch, cw), dtype=np.float32)
    for idx, c in enumerate(chars):
        img = Image.new("L", (cw * 2, ch * 2), 0)
        d = ImageDraw.Draw(img)
        d.text((cw, ch), c, font=font, fill=255, anchor="mm")
        img = img.resize((cw, ch), Image.Resampling.LANCZOS)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        # Slight crisp boost so thin hair strokes remain sharp at small cell sizes
        if c.strip():
            m = arr.max()
            if m > 0.05:
                arr = np.clip((arr / m) ** 0.85, 0.0, 1.0)
        atlas[idx] = arr
    return atlas


def spline_curve(points, num_x: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    order = np.argsort(pts[:, 0])
    pts = pts[order]
    xs, ys = pts[:, 0], pts[:, 1]
    # Monotone-friendly smooth interpolation via PCHIP if available, else cubic/linear
    try:
        from scipy.interpolate import PchipInterpolator
        fn = PchipInterpolator(xs, ys, extrapolate=False)
        return fn(num_x)
    except Exception:
        return np.interp(num_x, xs, ys, left=np.nan, right=np.nan)


def default_config(img_w: int, img_h: int) -> dict:
    """Fallback geometry for arbitrary eye photos when no eye_config.json exists."""
    crop = [0, 0, img_w, img_h]
    cx, cy = img_w * 0.5, img_h * 0.58
    rx, ry = img_w * 0.13, img_h * 0.10
    ul = [
        [cx - rx * 2.1, cy + ry * 0.15],
        [cx - rx * 1.2, cy - ry * 0.65],
        [cx, cy - ry * 0.90],
        [cx + rx * 1.2, cy - ry * 0.65],
        [cx + rx * 2.0, cy + ry * 0.10],
    ]
    ll = [
        [cx - rx * 2.1, cy + ry * 0.15],
        [cx - rx * 1.0, cy + ry * 0.85],
        [cx, cy + ry * 0.95],
        [cx + rx * 1.1, cy + ry * 0.78],
        [cx + rx * 2.0, cy + ry * 0.10],
    ]
    return {
        "crop": crop,
        "iris": [cx, cy, rx, ry],
        "pupil": [cx, cy - ry * 0.05, rx * 0.31, ry * 0.34],
        "catchlight": [cx + rx * 0.42, cy - ry * 0.08, max(6.0, rx * 0.11)],
        "catchlight2": [cx - rx * 0.18, cy - ry * 0.36, max(3.0, rx * 0.04)],
        "upper_lid": ul,
        "lower_lid": ll,
        "brow_box": [0, int(img_h * 0.06), img_w, int(img_h * 0.44)],
        "lid_skin_sample": [int(cx - rx), int(cy - ry * 1.65), int(cx + rx), int(cy - ry * 1.15)],
    }


def load_config(image_arg: Optional[str], config_arg: Optional[str], script_dir: Path):
    cfg = None
    cfg_path = Path(config_arg) if config_arg else (script_dir / "eye_config.json")
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

    if image_arg:
        img_path = Path(image_arg)
    elif cfg and cfg.get("image") and (script_dir / cfg["image"]).exists():
        img_path = script_dir / cfg["image"]
    else:
        # Auto-pick the largest jpg/jpeg/png inside the script directory
        imgs = sorted(
            [p for p in script_dir.iterdir()
             if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
             and "preview" not in p.stem.lower() and "still" not in p.stem.lower()],
            key=lambda p: p.stat().st_size,
            reverse=True,
        )
        if not imgs:
            raise SystemExit(
                "No eye image found. Pass --image path/to/eye.jpg "
                "or place a close-up eye photo next to eye_ascii.py."
            )
        img_path = imgs[0]

    im = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
    if cfg is None:
        cfg = default_config(*im.size)
    return im, cfg, img_path


# =============================================================================
#  IMAGE GRADING & FEATURE MASKS (OPEN EYE + CLOSED EYELID)
# =============================================================================
def build_real_closed_frame(
    open_rgb: np.ndarray,
    closed_img_path: Path,
    cfg: dict,
) -> Optional[np.ndarray]:
    """Warp & LAB color-match a real closed-eye reference photo onto the open eye using OpenCV."""
    if not closed_img_path.exists():
        return None
    closed_pil = ImageOps.exif_transpose(Image.open(closed_img_path)).convert("RGB")
    if cfg.get("closed_mirror", False):
        closed_pil = ImageOps.mirror(closed_pil)
    closed_src = np.asarray(closed_pil, dtype=np.uint8)
    open_u8 = np.clip(open_rgb, 0, 255).astype(np.uint8)
    H_o, W_o = open_u8.shape[:2]

    src_pts = np.float32(cfg.get("closed_src_pts", [[0, 0], [closed_src.shape[1], 0],
                                                    [closed_src.shape[1], closed_src.shape[0]], [0, closed_src.shape[0]]]))
    dst_pts = np.float32(cfg.get("closed_dst_pts", [[0, 0], [W_o, 0], [W_o, H_o], [0, H_o]]))
    H_mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(closed_src, H_mat, (W_o, H_o), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    cx, cy, rx, ry, ang = cfg.get("closed_ellipse", [W_o * 0.5, H_o * 0.57, W_o * 0.28, H_o * 0.13, 0.0])
    yy, xx = np.mgrid[0:H_o, 0:W_o].astype(np.float32)
    dx = (xx - cx) * math.cos(ang) - (yy - cy) * math.sin(ang)
    dy = (xx - cx) * math.sin(ang) + (yy - cy) * math.cos(ang)
    d = np.sqrt((dx / max(rx, 1.0)) ** 2 + (dy / max(ry, 1.0)) ** 2)
    mask_f = np.clip((1.06 - d) / 0.26, 0.0, 1.0)
    # Strictly protect the open eyebrow above the socket!
    brow_bottom = float(cfg["brow_box"][3])
    mask_f *= np.clip((yy - (brow_bottom + 15.0)) / 55.0, 0.0, 1.0)

    # OpenCV LAB skin mean/std color transfer so the closed eyelid matches open lighting seamlessly
    skin_ring = (d > 0.72) & (d < 1.18) & (yy > brow_bottom + 25.0)
    s_lab = cv2.cvtColor(warped, cv2.COLOR_RGB2LAB).astype(np.float32)
    d_lab = cv2.cvtColor(open_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    out_lab = s_lab.copy()
    s_skin = skin_ring & (s_lab[..., 0] > 105)
    d_skin = skin_ring & (d_lab[..., 0] > 105)
    if np.count_nonzero(s_skin) > 200 and np.count_nonzero(d_skin) > 200:
        for ch_i in range(3):
            sm, ss = s_lab[..., ch_i][s_skin].mean(), max(s_lab[..., ch_i][s_skin].std(), 1.0)
            dm, ds = d_lab[..., ch_i][d_skin].mean(), max(d_lab[..., ch_i][d_skin].std(), 1.0)
            gain = np.clip(ds / ss, 0.76, 1.16) if ch_i > 0 else np.clip(ds / ss, 0.82, 1.12)
            out_lab[..., ch_i] = np.clip((s_lab[..., ch_i] - sm) * gain + dm, 0, 255)
    matched = cv2.cvtColor(out_lab.astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)

    m_blur = cv2.GaussianBlur(mask_f, (0, 0), 18.0)[..., None]
    return np.clip(open_rgb * (1.0 - m_blur) + matched * m_blur, 0.0, 255.0).astype(np.float32)


class EyeAssets:
    def __init__(self, im: Image.Image, cfg: dict, cols: int, cw: int, ch: int,
                 style: str = "photoreal", closed_path: Optional[Path] = None,
                 brown_strength: Optional[float] = None):
        self.style = style
        self.brown_strength = float(brown_strength if brown_strength is not None else cfg.get("brown_strength", 0.30))
        full_rgb = np.asarray(im, dtype=np.float32)
        H0, W0 = full_rgb.shape[:2]

        # Build OpenCV-aligned REAL closed eyelid composite if closed reference photo is provided
        self.has_real_closed = False
        closed_full_rgb = None
        if closed_path is not None:
            closed_full_rgb = build_real_closed_frame(full_rgb, closed_path, cfg)
            self.has_real_closed = closed_full_rgb is not None

        x0, y0, x1, y1 = [int(v) for v in cfg["crop"]]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(W0, x1), min(H0, y1)
        crop = full_rgb[y0:y1, x0:x1].copy()
        closed_crop = closed_full_rgb[y0:y1, x0:x1].copy() if closed_full_rgb is not None else None
        Hc, Wc = crop.shape[:2]

        self.cols = cols
        self.cw, self.ch = cw, ch
        self.rows = max(40, int(round(cols * (Hc / Wc) * (cw / ch))))
        self.grid_w = self.cols * cw
        self.grid_h = self.rows * ch

        # Shift all config coordinates into crop space
        def sh(pt):
            return (pt[0] - x0, pt[1] - y0)

        ix, iy, irx, iry = cfg["iris"]
        self.iris_c = (ix - x0, iy - y0)
        self.iris_r = (float(irx), float(iry))
        px, py, prx, pry = cfg["pupil"]
        self.pupil_c = (px - x0, py - y0)
        self.pupil_r = (float(prx), float(pry))
        clx, cly, clr = cfg["catchlight"]
        self.catch1 = (clx - x0, cly - y0, float(clr))
        cl2x, cl2y, cl2r = cfg.get("catchlight2", [px, py, 0.0])
        self.catch2 = (cl2x - x0, cl2y - y0, float(cl2r))

        self.upper_pts = [sh(p) for p in cfg["upper_lid"]]
        self.lower_pts = [sh(p) for p in cfg["lower_lid"]]
        bx0, by0, bx1, by1 = cfg["brow_box"]
        self.brow_box = (max(0, bx0 - x0), max(0, by0 - y0), min(Wc, bx1 - x0), min(Hc, by1 - y0))
        sx0, sy0, sx1, sy1 = cfg["lid_skin_sample"]
        self.lid_sample = (max(0, sx0 - x0), max(0, sy0 - y0), min(Wc, sx1 - x0), min(Hc, sy1 - y0))

        # High-res coordinate mesh
        yy, xx = np.mgrid[0:Hc, 0:Wc].astype(np.float32)

        # Eyelid aperture curves at every pixel x
        xs_all = np.arange(Wc, dtype=np.float64)
        u_curve = spline_curve(self.upper_pts, xs_all)
        l_curve = spline_curve(self.lower_pts, xs_all)
        valid_x = np.isfinite(u_curve) & np.isfinite(l_curve) & (l_curve > u_curve)
        self.eye_x_min = int(np.argmax(valid_x))
        self.eye_x_max = int(Wc - 1 - np.argmax(valid_x[::-1]))
        self.u_curve_hr = u_curve
        self.l_curve_hr = l_curve

        # Soft aperture mask (inside open eye)
        eye_mask = np.zeros((Hc, Wc), dtype=np.float32)
        u_row = np.nan_to_num(u_curve, nan=1e6)[None, :]
        l_row = np.nan_to_num(l_curve, nan=-1e6)[None, :]
        in_x = valid_x[None, :]
        inside = in_x & (yy >= u_row) & (yy <= l_row)
        eye_mask[inside] = 1.0
        eye_mask_soft = cv2.GaussianBlur(eye_mask, (0, 0), 3.0)

        # Iris, pupil, sclera, catchlight masks
        d_iris = np.sqrt(((xx - self.iris_c[0]) / self.iris_r[0]) ** 2 +
                         ((yy - self.iris_c[1]) / self.iris_r[1]) ** 2)
        iris_mask = np.clip((1.03 - d_iris) / 0.10, 0.0, 1.0) * eye_mask_soft

        d_pupil = np.sqrt(((xx - self.pupil_c[0]) / self.pupil_r[0]) ** 2 +
                          ((yy - self.pupil_c[1]) / self.pupil_r[1]) ** 2)
        pupil_mask = np.clip((1.08 - d_pupil) / 0.22, 0.0, 1.0) * iris_mask

        d_c1 = np.sqrt((xx - self.catch1[0]) ** 2 + (yy - self.catch1[1]) ** 2)
        catch_mask = np.clip((self.catch1[2] * 1.15 - d_c1) / max(self.catch1[2] * 0.55, 1.0), 0.0, 1.0)
        if self.catch2[2] > 0.5:
            d_c2 = np.sqrt((xx - self.catch2[0]) ** 2 + (yy - self.catch2[1]) ** 2)
            catch_mask = np.maximum(
                catch_mask,
                np.clip((self.catch2[2] * 1.3 - d_c2) / max(self.catch2[2] * 0.7, 1.0), 0.0, 1.0) * 0.9,
            )

        sclera_mask = np.clip(eye_mask_soft - iris_mask * 1.1, 0.0, 1.0)

        # Eyebrow ROI + hair detection mask (preserves EVERY brow hair cleanly!)
        bx0, by0, bx1, by1 = [int(v) for v in self.brow_box]
        brow_roi = np.zeros((Hc, Wc), dtype=np.float32)
        brow_roi[by0:by1, bx0:bx1] = 1.0
        brow_roi = cv2.GaussianBlur(brow_roi, (0, 0), 18.0)

        lum_raw = (0.299 * crop[..., 0] + 0.587 * crop[..., 1] + 0.114 * crop[..., 2])
        # Local background brightness to isolate individual brow hairs against skin
        local_bg = cv2.GaussianBlur(lum_raw, (0, 0), 26.0)
        hair_contrast = np.clip((local_bg - lum_raw) / 55.0, 0.0, 1.0)
        dark_hair = np.clip((115.0 - lum_raw) / 70.0, 0.0, 1.0)
        brow_hair_mask = np.clip(np.maximum(hair_contrast * 1.25, dark_hair * 0.9), 0.0, 1.0) * brow_roi

        # Upper + lower eyelash band mask (sharp dark hairs near lid curves)
        dist_ul = np.abs(yy - u_row)
        dist_ll = np.abs(yy - l_row)
        lash_band = ((dist_ul < 72) | (dist_ll < 95)) & in_x
        lash_band_f = cv2.GaussianBlur(lash_band.astype(np.float32), (0, 0), 10.0)
        lash_mask = np.clip((local_bg - lum_raw) / 50.0, 0.0, 1.0) * lash_band_f

        # -----------------------------------------------------------------
        #  COLOR GRADING: Rich warm brown iris + crisp eyebrows + clean skin
        # -----------------------------------------------------------------
        graded = crop.copy()

        # 1. Gentle skin denoise (bilateral) ONLY on smooth skin — NOT on hairs/iris/lashes!
        detail_protect = np.clip(brow_hair_mask * 1.6 + lash_mask * 1.6 + eye_mask_soft, 0.0, 1.0)
        smooth_skin = cv2.bilateralFilter(crop.astype(np.uint8), d=7, sigmaColor=24, sigmaSpace=24).astype(np.float32)
        # Blend skin smoothing cleanly
        skin_w = (1.0 - detail_protect)[..., None] * 0.72
        graded = graded * (1.0 - skin_w) + smooth_skin * skin_w

        # 2. Tame harsh flash glare on skin (slight warm tonal curve)
        skin_lum = 0.299 * graded[..., 0] + 0.587 * graded[..., 1] + 0.114 * graded[..., 2]
        glare = np.clip((skin_lum - 195.0) / 60.0, 0.0, 1.0) * (1.0 - eye_mask_soft) * (1.0 - brow_hair_mask)
        graded *= (1.0 - 0.17 * glare)[..., None]

        # 3. Clean warm sclera (keep natural subtle tear-duct pinkness on far left)
        s_mask = (sclera_mask * (1.0 - catch_mask))[..., None]
        sc_clean = graded.copy()
        sc_gray = (0.3 * sc_clean[..., 0] + 0.5 * sc_clean[..., 1] + 0.2 * sc_clean[..., 2])[..., None]
        # Reduce cool bluish tint on outer right sclera, keep soft warm ivory
        sc_warm = sc_clean * 0.45 + np.concatenate(
            [sc_gray * 1.03, sc_gray * 0.99, sc_gray * 0.96], axis=-1
        ) * 0.55
        # Gently lift sclera so deep brown iris pops cleanly
        sc_warm = np.clip(sc_warm * 1.08, 0.0, 238.0)
        graded = graded * (1.0 - s_mask) + sc_warm * s_mask

        # 4. AUTHENTIC RICH BROWN IRIS (keeps real photographic eye texture & depth!)
        iris_only = np.clip(iris_mask * (1.0 - pupil_mask) * (1.0 - catch_mask), 0.0, 1.0)
        ir_gray = (0.38 * crop[..., 0] + 0.44 * crop[..., 1] + 0.18 * crop[..., 2])
        ir_blur_fine = cv2.GaussianBlur(ir_gray, (0, 0), 3.0)
        fiber_detail = np.clip((ir_gray - ir_blur_fine) / 26.0, -0.45, 0.65)

        if self.style == "photoreal":
            # Subtle, faithful natural brown eye grading!
            # Only softly removes cool blue phone-flash glare & adds a gentle touch of brown warmth
            # (controlled by `brown_strength`, default 0.30 — NEVER over-orange or fake!).
            bs = float(np.clip(self.brown_strength, 0.0, 1.0))
            cool_glare = np.clip((crop[..., 2] - crop[..., 0]) / 22.0, 0.0, 1.0)
            glare_side = smoothstep(self.iris_c[0] + self.iris_r[0] * 0.08,
                                    self.iris_c[0] + self.iris_r[0] * 0.94, xx)
            # Gently neutralize bluish flash reflection inside the dark eye
            de_blue_b = crop[..., 2] * (1.0 - 0.28 * cool_glare * glare_side) + crop[..., 0] * (0.28 * cool_glare * glare_side)
            natural_clean = np.stack([crop[..., 0], crop[..., 1], de_blue_b], axis=-1)
            # Slight warm dark-brown lift scaled gently by bs (bs=0.30 -> very subtle natural brown!)
            subtle_brown = np.stack([
                np.clip(natural_clean[..., 0] * (1.0 + 0.26 * bs) + 12.0 * bs * fiber_detail, 0, 255),
                np.clip(natural_clean[..., 1] * (1.0 + 0.04 * bs) + 7.0 * bs * fiber_detail, 0, 255),
                np.clip(natural_clean[..., 2] * (1.0 - 0.20 * bs) + 3.0 * bs * fiber_detail, 0, 255),
            ], axis=-1)
            blended_iris = np.clip(natural_clean * (1.0 - bs * 0.85) + subtle_brown * (bs * 0.85), 0.0, 255.0)
            # Keep real dark upper eyelashes 100% crisp over the top iris
            iris_lash_keep = np.clip(lash_mask * 1.40, 0.0, 0.94) * smoothstep(u_row + 95.0, u_row + 10.0, yy)
            iris_apply = (iris_only * (1.0 - iris_lash_keep))[..., None]
            graded = graded * (1.0 - iris_apply) + blended_iris * iris_apply
        else:
            ang = np.arctan2(yy - self.iris_c[1], xx - self.iris_c[0])
            radial_wave = (
                0.48 * np.sin(ang * 29.0 + 0.4) +
                0.32 * np.sin(ang * 53.0 - 1.2) +
                0.20 * np.cos(ang * 87.0 + 2.1)
            )
            limbal = smoothstep(0.75, 1.00, d_iris)
            inner_halo = np.exp(-((d_iris - 0.46) / 0.24) ** 2)
            real_mod = np.clip((ir_gray - 24.0) / 86.0, 0.28, 1.12)
            glare_side = smoothstep(self.iris_c[0] + self.iris_r[0] * 0.12,
                                    self.iris_c[0] + self.iris_r[0] * 0.90, xx)
            glare_cool = np.clip((crop[..., 2] - crop[..., 0]) / 22.0, 0.0, 1.0)
            real_mod = real_mod * (1.0 - 0.42 * glare_side * glare_cool) + 0.56 * (0.42 * glare_side * glare_cool)

            base_r = (116.0 + 42.0 * inner_halo + 24.0 * fiber_detail + 12.0 * radial_wave * (1.0 - limbal)) * (0.64 + 0.52 * real_mod)
            base_g = (78.0 + 30.0 * inner_halo + 17.0 * fiber_detail + 8.0 * radial_wave * (1.0 - limbal)) * (0.64 + 0.50 * real_mod)
            base_b = (52.0 + 18.0 * inner_halo + 11.0 * fiber_detail + 5.0 * radial_wave * (1.0 - limbal)) * (0.62 + 0.46 * real_mod)

            ring_darken = (1.0 - 0.72 * limbal)
            brown_iris = np.stack([base_r * ring_darken, base_g * ring_darken, base_b * ring_darken], axis=-1)
            blended_iris = np.clip(brown_iris * 0.78 + crop * np.array([1.15, 0.96, 0.78]) * 0.22, 0.0, 255.0)
            top_lid_shadow = smoothstep(u_row, u_row + 30.0, yy)
            blended_iris *= (0.44 + 0.56 * top_lid_shadow)[..., None]

            iris_lash_keep = np.clip(lash_mask * 1.15, 0.0, 0.85) * smoothstep(u_row + 58.0, u_row + 8.0, yy)
            iris_apply = (iris_only * (1.0 - iris_lash_keep))[..., None]
            graded = graded * (1.0 - iris_apply) + blended_iris * iris_apply

        # 5. Deep velvety obsidian pupil (removes blue flash tint)
        pup_only = np.clip(pupil_mask * (1.0 - catch_mask), 0.0, 1.0)[..., None]
        graded = graded * (1.0 - pup_only) + np.array([10.0, 7.0, 10.0])[None, None, :] * pup_only

        # 6. Luminous ivory catchlight
        cm = catch_mask[..., None]
        graded = graded * (1.0 - cm) + np.array([255.0, 252.0, 246.0])[None, None, :] * cm

        # 7. Crisp Eyebrow & Lash sharpening using OpenCV CLAHE (inspired by 1.jpg's glossy arched brow!)
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        g_lab = cv2.cvtColor(np.clip(graded, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
        g_lab[..., 0] = clahe.apply(g_lab[..., 0])
        clahe_rgb = cv2.cvtColor(g_lab, cv2.COLOR_LAB2RGB).astype(np.float32)
        brow_clahe_w = (brow_roi * 0.42)[..., None]
        graded = graded * (1.0 - brow_clahe_w) + clahe_rgb * brow_clahe_w

        blur_u = cv2.GaussianBlur(graded, (0, 0), 2.0)
        sharp = np.clip(graded + (graded - blur_u) * 1.25, 0.0, 255.0)
        sharp_w = np.clip(brow_roi * 0.95 + lash_band_f * 0.92, 0.0, 1.0)[..., None]
        graded = graded * (1.0 - sharp_w) + sharp * sharp_w

        # Subtle warm editorial harmony on surrounding skin (removes cool cast on forehead/brow)
        skin_tone_mask = np.clip((1.0 - eye_mask_soft) * (1.0 - brow_hair_mask * 0.85), 0.0, 1.0)[..., None]
        graded = np.clip(
            graded * (1.0 - skin_tone_mask * 0.22) + (graded * np.array([1.05, 0.97, 0.87])[None, None, :]) * (skin_tone_mask * 0.22),
            0.0, 255.0,
        )

        # Gentle warm cinematic vignette (photoreal keeps more of the real macro frame!)
        vx = (xx - Wc * (0.45 if self.style == "photoreal" else 0.53)) / (Wc * (0.72 if self.style == "photoreal" else 0.58))
        vy = (yy - Hc * 0.50) / (Hc * (0.74 if self.style == "photoreal" else 0.58))
        vr = np.sqrt(vx * vx + vy * vy)
        if self.style == "photoreal":
            vig_strength = smoothstep(0.76, 1.45, vr) * (1.0 - brow_roi * 0.75) * (1.0 - eye_mask_soft)
            above_brow = np.zeros_like(vig_strength)
            vig = np.clip(1.0 - 0.52 * vig_strength, 0.22, 1.0)
        else:
            vig_strength = smoothstep(0.58, 1.28, vr) * (1.0 - brow_roi * 0.55) * (1.0 - eye_mask_soft)
            above_brow = np.clip((by0 + 20.0 - yy) / 60.0, 0.0, 1.0) * 0.72
            vig = np.clip(1.0 - 0.84 * vig_strength - above_brow, 0.06, 1.0)
        graded = graded * vig[..., None] + BG_RGB[None, None, :] * (1.0 - vig[..., None])

        # Compute high-res edge orientation & magnitude for directional ASCII strokes!
        graded = graded.astype(np.float32)
        gray_g = (0.299 * graded[..., 0] + 0.587 * graded[..., 1] + 0.114 * graded[..., 2]).astype(np.float32)
        gx = cv2.Sobel(gray_g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_g, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.sqrt(gx * gx + gy * gy)
        # Edge tangent direction (rotate gradient by 90 deg to align with hair strand!)
        tang_ang = np.mod(np.degrees(np.arctan2(gy, gx)) + 90.0, 180.0)

        # Skin lid color profile for realistic blinking (sampled right above the eye)
        sx0, sy0, sx1, sy1 = [int(v) for v in self.lid_sample]
        lid_patch = graded[sy0:sy1, sx0:sx1]
        self.lid_color = lid_patch.mean(axis=(0, 1)).astype(np.float32)

        # -----------------------------------------------------------------
        #  DOWNSAMPLE TO ASCII GRID (rows x cols)
        # -----------------------------------------------------------------
        def ds(arr, interp=cv2.INTER_AREA):
            return cv2.resize(np.asarray(arr, dtype=np.float32), (self.cols, self.rows), interpolation=interp)

        self.rgb_grid = np.clip(ds(graded), 0.0, 255.0).astype(np.float32)
        self.lum_grid = np.clip(ds(gray_g) / 255.0, 0.0, 1.0).astype(np.float32)
        self.iris_g = np.clip(ds(iris_only), 0.0, 1.0).astype(np.float32)
        self.iris_full_g = np.clip(ds(iris_mask), 0.0, 1.0).astype(np.float32)
        self.pupil_g = np.clip(ds(pupil_mask), 0.0, 1.0).astype(np.float32)
        self.catch_g = np.clip(ds(catch_mask), 0.0, 1.0).astype(np.float32)
        self.eye_g = np.clip(ds(eye_mask_soft), 0.0, 1.0).astype(np.float32)
        self.brow_g = np.clip(ds(brow_hair_mask), 0.0, 1.0).astype(np.float32)
        self.brow_roi_g = np.clip(ds(brow_roi), 0.0, 1.0).astype(np.float32)
        self.lash_g = np.clip(ds(lash_mask), 0.0, 1.0).astype(np.float32)
        self.sclera_g = np.clip(ds(sclera_mask), 0.0, 1.0).astype(np.float32)
        self.gmag_g = ds(gmag)
        self.d_iris_g = ds(d_iris, cv2.INTER_LINEAR)

        # Quantize tangent orientation via structure tensor on grid-resolution grayscale
        gx_g = ds(gx)
        gy_g = ds(gy)
        tang_g = np.mod(np.degrees(np.arctan2(gy_g, gx_g)) + 90.0, 180.0)
        # 4 bins: 0='|' (near 90°), 1='/' (near 135° in screen y-down!), 2='-' (near 0/180°), 3='\' (near 45°)
        # Verify screen y-down coords:
        #   hair rising left->right has dx > 0, dy < 0 -> angle ~ -45° -> +180 = 135° -> '/'
        #   hair falling left->right has dx > 0, dy > 0 -> angle ~ +45° -> '\'
        self.dir_bin = np.zeros((self.rows, self.cols), dtype=np.int32)
        self.dir_bin[(tang_g >= 22.5) & (tang_g < 67.5)] = 3    # '\'
        self.dir_bin[(tang_g >= 67.5) & (tang_g < 112.5)] = 0   # '|'
        self.dir_bin[(tang_g >= 112.5) & (tang_g < 157.5)] = 1  # '/'
        self.dir_bin[(tang_g >= 157.5) | (tang_g < 22.5)] = 2   # '-'

        # Grid-space geometry for dynamic blink & animations
        sx_scale = self.cols / float(Wc)
        sy_scale = self.rows / float(Hc)
        xs_grid = (np.arange(self.cols) + 0.5) / sx_scale
        self.u_row_g = spline_curve(self.upper_pts, xs_grid) * sy_scale
        self.l_row_g = spline_curve(self.lower_pts, xs_grid) * sy_scale
        self.iris_cg = (self.iris_c[0] * sx_scale, self.iris_c[1] * sy_scale)
        self.iris_rg = (self.iris_r[0] * sx_scale, self.iris_r[1] * sy_scale)
        self.catch1_g = (self.catch1[0] * sx_scale, self.catch1[1] * sy_scale)
        self.brow_yg = (self.brow_box[1] * sy_scale, self.brow_box[3] * sy_scale)
        self.ang_g = np.arctan2(
            (np.arange(self.rows)[:, None] - self.iris_cg[1]) / max(self.iris_rg[1], 1e-6),
            (np.arange(self.cols)[None, :] - self.iris_cg[0]) / max(self.iris_rg[0], 1e-6),
        )
        self.rx_g = np.arange(self.cols)[None, :].astype(np.float32)
        self.ry_g = np.arange(self.rows)[:, None].astype(np.float32)

        # Precompute crisp eyebrow color lift (rich charcoal-silver gloss on individual hair strands!)
        self.brow_tint = np.array([170.0, 156.0, 148.0], dtype=np.float32)

        # Build real OpenCV-warped closed-eye ASCII layer (if closed photo `1.jpg` was provided!)
        self.closed_rgb_g = None
        self.closed_lum_g = None
        self.closed_char_g = None
        if closed_crop is not None:
            # Apply the exact same brow CLAHE/sharpening & vignette so open/closed match seamlessly!
            cc_graded = closed_crop.copy()
            c_smooth = cv2.bilateralFilter(closed_crop.astype(np.uint8), d=7, sigmaColor=22, sigmaSpace=22).astype(np.float32)
            # Protect eyelashes on closed lid from smoothing!
            cc_lum_raw = 0.299 * closed_crop[..., 0] + 0.587 * closed_crop[..., 1] + 0.114 * closed_crop[..., 2]
            cc_bg = cv2.GaussianBlur(cc_lum_raw, (0, 0), 24.0)
            cc_lash = np.clip((cc_bg - cc_lum_raw) / 48.0, 0.0, 1.0)
            c_sw = (1.0 - np.clip(brow_hair_mask * 1.6 + cc_lash * 1.8, 0.0, 1.0))[..., None] * 0.65
            cc_graded = cc_graded * (1.0 - c_sw) + c_smooth * c_sw
            # Match skin warmth & vignette identically to `graded`
            cc_graded = np.clip(
                cc_graded * (1.0 - skin_tone_mask * 0.22)
                + (cc_graded * np.array([1.05, 0.97, 0.87])[None, None, :]) * (skin_tone_mask * 0.22),
                0.0, 255.0,
            )
            cc_graded = cc_graded * vig[..., None] + BG_RGB[None, None, :] * (1.0 - vig[..., None])
            # Sharpen real closed downward-fanning lashes!
            cc_blur = cv2.GaussianBlur(cc_graded, (0, 0), 1.8)
            cc_sharp = np.clip(cc_graded + (cc_graded - cc_blur) * 1.35, 0.0, 255.0)
            cc_lmask = np.clip(brow_roi * 0.85 + cc_lash * 1.3, 0.0, 1.0)[..., None]
            cc_graded = (cc_graded * (1.0 - cc_lmask) + cc_sharp * cc_lmask).astype(np.float32)

            cc_gray = (0.299 * cc_graded[..., 0] + 0.587 * cc_graded[..., 1] + 0.114 * cc_graded[..., 2]).astype(np.float32)
            cc_gx = cv2.Sobel(cc_gray, cv2.CV_32F, 1, 0, ksize=3)
            cc_gy = cv2.Sobel(cc_gray, cv2.CV_32F, 0, 1, ksize=3)
            cc_gmag = ds(np.sqrt(cc_gx * cc_gx + cc_gy * cc_gy))
            cc_tang = np.mod(np.degrees(np.arctan2(ds(cc_gy), ds(cc_gx))) + 90.0, 180.0)
            cc_dir = np.zeros((self.rows, self.cols), dtype=np.int32)
            cc_dir[(cc_tang >= 22.5) & (cc_tang < 67.5)] = 3
            cc_dir[(cc_tang >= 67.5) & (cc_tang < 112.5)] = 0
            cc_dir[(cc_tang >= 112.5) & (cc_tang < 157.5)] = 1
            cc_dir[(cc_tang >= 157.5) | (cc_tang < 22.5)] = 2

            self.closed_rgb_g = np.clip(ds(cc_graded), 0.0, 255.0).astype(np.float32)
            self.closed_lum_g = np.clip(ds(cc_gray) / 255.0, 0.0, 1.0).astype(np.float32)
            self.closed_lash_g = np.clip(ds(cc_lash), 0.0, 1.0).astype(np.float32)
            self.closed_gmag_g = cc_gmag
            self.closed_dir_g = cc_dir

        # Build the closed-eyelid RGB & char-strength layer (fallback when no closed photo given)
        self._build_closed_lid_layer()

        # Precompute stroke-by-stroke reveal arrival times for every cell (0.0 .. 4.0s)
        self._build_reveal_schedule()

    def _build_closed_lid_layer(self):
        """Natural warm closed-eyelid appearance aligned to the exact eye aperture."""
        rr, cc = self.ry_g, self.rx_g
        u = np.nan_to_num(self.u_row_g, nan=1e6)[None, :]
        l = np.nan_to_num(self.l_row_g, nan=-1e6)[None, :]
        span = np.maximum(l - u, 1.0)
        frac = np.clip((rr - u) / span, 0.0, 1.0)

        # Smooth natural curved eyelid shading (seamless with brow-bone skin)
        lid_shade = 0.89 + 0.14 * np.sin(frac * np.pi) - 0.10 * (frac ** 2.4)
        dome_x = np.exp(-((cc - self.iris_cg[0] * 1.01) / (self.iris_rg[0] * 1.75)) ** 2)
        dome_y = np.exp(-((frac - 0.44) / 0.34) ** 2)
        lid_shade += 0.06 * dome_x * dome_y

        base = self.lid_color[None, None, :] * lid_shade[..., None]
        # Very soft warm taupe crease right near lower lash contact
        crease_tint = np.array([0.85, 0.72, 0.66], dtype=np.float32)[None, None, :]
        w_lash = np.clip((frac - 0.82) / 0.18, 0.0, 1.0)[..., None] * 0.32
        base = base * (1.0 - w_lash) + (self.lid_color[None, None, :] * crease_tint) * w_lash
        self.lid_rgb_g = np.clip(base, 0.0, 255.0).astype(np.float32)

    def _build_reveal_schedule(self):
        """Artist draw-in timing: photoreal uses ASCII-eyes scatter reveal; cinematic draws brow->iris->skin."""
        rng = np.random.default_rng(7)
        if self.style == "photoreal":
            # Inspired directly by `ASCII eyes/ascii_eyes.py` random draw-in reveal,
            # weighted gently so the eyebrow & eye iris appear first like magic!
            rand_base = rng.random((self.rows, self.cols)).astype(np.float32)
            bias = np.where(self.brow_g > 0.25, -0.55,
                   np.where(self.iris_full_g > 0.25, -0.42,
                   np.where(self.lash_g > 0.25, -0.48, 0.15))).astype(np.float32)
            t = 0.20 + np.clip(rand_base * 2.85 + bias + 0.55, 0.0, 3.65)
            t = np.where(self.catch_g > 0.45, 1.55 + rand_base * 0.25, t)
            self.reveal_t = np.clip(t, 0.08, 3.95).astype(np.float32)
            return

        jitter = rng.uniform(-0.12, 0.18, (self.rows, self.cols)).astype(np.float32)
        xn = self.rx_g / max(self.cols - 1, 1)

        t_brow = 0.18 + 1.45 * xn + jitter * 0.55
        t_eye_edge = 1.05 + 1.30 * xn + jitter * 0.45
        t_iris = 1.65 + 1.35 * np.clip(self.d_iris_g, 0.0, 1.05) + 0.18 * np.abs(np.sin(self.ang_g * 2.0)) + jitter * 0.35
        t_skin = 2.05 + 1.45 * (np.abs(xn - 0.52) * 1.4 + np.abs(self.ry_g / self.rows - 0.50) * 0.9) + jitter * 0.5

        t = t_skin.copy()
        # Brow hairs appear FIRST sweeping gracefully left to right (tight mask avoids cheek bleed!)
        is_brow = (self.brow_g > 0.34) & (self.ry_g < self.brow_yg[1] - 2.0)
        t = np.where(is_brow, np.minimum(t, t_brow), t)
        # Eyelashes & eye rim come second
        is_lash = self.lash_g > 0.28
        t = np.where(is_lash, np.minimum(t, t_eye_edge), t)
        # Iris radiates from pupil outward
        is_iris = self.iris_full_g > 0.25
        t = np.where(is_iris, np.minimum(t, t_iris), t)
        # Sclera gently follows iris
        is_sclera = self.sclera_g > 0.30
        t = np.where(is_sclera, np.minimum(t, 2.25 + 0.85 * xn + jitter * 0.35), t)
        # Catchlight sparks brightly right as the iris finishes
        t = np.where(self.catch_g > 0.4, 2.15 + jitter * 0.12, t)

        self.reveal_t = np.clip(t, 0.05, 3.85).astype(np.float32)

    def build_char_and_color_maps(self):
        """Convert graded grid to glyph indices & crisp RGB."""
        if self.style == "photoreal":
            # Direct fusion of Colour -eye/ascii_eye.py (` .:-=+*cs#%@` + HSV pop)
            # and crisp directional strokes for the user's real eyebrows & eyelashes!
            photo_ramp = " .:-=+*cs#%@"
            all_chars = photo_ramp + "".join(EDGE_CHARS)
            n_tone = len(photo_ramp)
            edge_base = n_tone

            # Use real luminance directly so every single contour matches the photograph 1:1
            lum = np.clip(self.lum_grid, 0.0, 1.0)
            tone_idx = np.clip((lum * n_tone).astype(np.int32), 0, n_tone - 1)

            # HSV saturation & brightness pop (gentle & natural, faithful to real photo!)
            bgr_u8 = np.clip(self.rgb_grid[..., ::-1], 0, 255).astype(np.uint8)
            hsv = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2HSV).astype(np.float32)
            bs = float(np.clip(self.brown_strength, 0.0, 1.0))
            hsv[..., 1] = np.clip(hsv[..., 1] * (1.08 + 0.16 * bs) + (6.0 + 10.0 * bs) * self.iris_g, 0, 255)
            hsv[..., 2] = np.clip(hsv[..., 2] * (1.10 + (0.10 + 0.10 * bs) * self.iris_g) + 12.0, 0, 255)
            rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)[..., ::-1].astype(np.float32)

            # Directional hair strokes keep real eyebrows & eyelashes razor sharp
            g_thr = max(22.0, float(np.percentile(self.gmag_g, 72)))
            use_brow_stroke = (self.brow_g > 0.25) & (self.gmag_g > g_thr * 0.65)
            use_lash_stroke = (self.lash_g > 0.28) & (self.gmag_g > g_thr * 0.55)
            edge_glyphs = edge_base + self.dir_bin
            char_idx = np.where(use_brow_stroke | use_lash_stroke, edge_glyphs, tone_idx)
            self.stroke_mask = (use_brow_stroke | use_lash_stroke).astype(np.float32)

            # Gentle real highlight on eyebrow hair strokes (preserves dark ebony depth!)
            brow_lift = np.clip(rgb * 0.72 + self.brow_tint[None, None, :] * 0.28, 18.0, 188.0)
            rgb = np.where(use_brow_stroke[..., None], brow_lift, rgb)

            # Precompute matching closed-eye ASCII chars & RGB if real closed photo was provided!
            if self.closed_rgb_g is not None:
                c_tone = np.clip((self.closed_lum_g * n_tone).astype(np.int32), 0, n_tone - 1)
                cbgr_u8 = np.clip(self.closed_rgb_g[..., ::-1], 0, 255).astype(np.uint8)
                chsv = cv2.cvtColor(cbgr_u8, cv2.COLOR_BGR2HSV).astype(np.float32)
                chsv[..., 1] = np.clip(chsv[..., 1] * (1.08 + 0.16 * bs), 0, 255)
                chsv[..., 2] = np.clip(chsv[..., 2] * 1.10 + 12.0, 0, 255)
                crgb = cv2.cvtColor(chsv.astype(np.uint8), cv2.COLOR_HSV2BGR)[..., ::-1].astype(np.float32)
                c_use_lash = (self.closed_lash_g > 0.25) & (self.closed_gmag_g > g_thr * 0.50)
                self.closed_char_g = np.where(use_brow_stroke, edge_glyphs,
                                              np.where(c_use_lash, edge_base + self.closed_dir_g, c_tone))
                crgb = np.where(use_brow_stroke[..., None], brow_lift, crgb)
                self.closed_rgb_graded_g = np.clip(crgb, 0.0, 255.0).astype(np.float32)

            # Keep pupil velvet obsidian & catchlight pure crisp white
            pup_dark = (self.pupil_g > 0.60) & (self.catch_g < 0.25)
            rgb = np.where(pup_dark[..., None], np.array([18.0, 14.0, 16.0])[None, None, :], rgb)
            char_idx = np.where(self.catch_g > 0.45, n_tone - 1, char_idx)
            rgb = np.where(self.catch_g[..., None] > 0.45, np.array([255.0, 253.0, 248.0])[None, None, :], rgb)
            self.active_ramp = photo_ramp
            return all_chars, char_idx, rgb.astype(np.float32)

        all_chars = TONE_RAMP + "".join(EDGE_CHARS)
        n_tone = len(TONE_RAMP)
        edge_base = n_tone
        self.active_ramp = TONE_RAMP

        # Base tone index
        lum = np.clip(self.lum_grid ** 0.92, 0.0, 1.0)
        tone_idx = np.clip((lum * (n_tone - 1)).round().astype(np.int32), 0, n_tone - 1)

        # Keep very dark background cells completely empty for ultra-clean silhouette
        tone_idx = np.where(lum < 0.06, 0, tone_idx)

        # Colors boosted slightly in saturation for luminous truecolor ASCII
        rgb = self.rgb_grid.copy()
        gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])[..., None]
        sat_boost = 1.18 + 0.38 * self.iris_g[..., None]
        rgb = np.clip(gray + (rgb - gray) * sat_boost, 0.0, 255.0)

        # Directional stroke characters for EYEBROW HAIRS, EYELASHES & strong edges!
        g_thr = np.percentile(self.gmag_g[self.brow_roi_g > 0.3], 58) if np.any(self.brow_roi_g > 0.3) else 45.0
        g_thr = max(24.0, float(g_thr))

        use_brow_stroke = (self.brow_g > 0.22) & (self.gmag_g > g_thr * 0.58)
        use_lash_stroke = (self.lash_g > 0.26) & (self.gmag_g > g_thr * 0.50)
        # Subtle directional rim around iris / eyelid crease
        use_iris_edge = (self.iris_full_g > 0.15) & (self.d_iris_g > 0.80) & (self.gmag_g > g_thr * 0.72)

        char_idx = tone_idx.copy()
        edge_glyphs = edge_base + self.dir_bin

        # Apply directional strokes!
        char_idx = np.where(use_brow_stroke | use_lash_stroke | use_iris_edge, edge_glyphs, char_idx)
        self.stroke_mask = (use_brow_stroke | use_lash_stroke).astype(np.float32)

        # CRITICAL: Make dark glossy eyebrow hair strands unmistakable and lush!
        bw = self.brow_g[..., None]
        is_brow_core = (self.brow_g > 0.30)[..., None]
        brow_highlight_rgb = np.clip(
            rgb * 0.38 + self.brow_tint[None, None, :] * (0.40 + 0.50 * np.clip(self.gmag_g / 135.0, 0.0, 1.0)[..., None]),
            44.0, 188.0
        )
        rgb = np.where(use_brow_stroke[..., None], brow_highlight_rgb,
                       np.where(is_brow_core, np.maximum(rgb, 36.0 * bw), rgb))

        # Slight warm-charcoal rim sheen on eyelashes so individual lashes read sharply (even over iris!)
        lash_rgb = np.clip(rgb * 0.42 + np.array([115.0, 98.0, 90.0])[None, None, :] * 0.42, 24.0, 142.0)
        rgb = np.where(use_lash_stroke[..., None], lash_rgb, rgb)

        # Extra pop on catchlight character
        char_idx = np.where(self.catch_g > 0.45, len(TONE_RAMP) - 1, char_idx)
        rgb = np.where(self.catch_g[..., None] > 0.45, np.array([255.0, 252.0, 246.0])[None, None, :], rgb)

        # Make iris radial depth crisp with rich espresso/walnut/cocoa-brown characters!
        # Keep real upper eyelashes crisp on top of the iris!
        in_brown = (self.iris_g > 0.35) & (self.catch_g < 0.30) & (~use_lash_stroke)
        iris_tone = np.clip(self.lum_grid * 1.40 + 0.24, 0.26, 0.88)
        iris_char = np.clip((iris_tone * (n_tone - 1)).round().astype(np.int32), 5, n_tone - 2)
        char_idx = np.where(in_brown & (~use_iris_edge), iris_char, char_idx)
        # Warm natural chocolate-brown brightness lift (balanced R/G/B, never orange!)
        iris_boost = 1.32 + 0.16 * np.exp(-((self.d_iris_g - 0.46) / 0.26) ** 2)
        rgb = np.where(in_brown[..., None], np.clip(rgb * iris_boost[..., None], 0.0, 255.0), rgb)

        # Deepen pupil cleanly so it reads like velvety glass
        pup_dark = (self.pupil_g > 0.55) & (self.catch_g < 0.25)
        char_idx = np.where(pup_dark, 1, char_idx)  # quiet '.' dot inside dark obsidian pupil
        rgb = np.where(pup_dark[..., None], np.array([22.0, 16.0, 19.0])[None, None, :], rgb)

        return all_chars, char_idx, rgb.astype(np.float32)


# =============================================================================
#  BLINK TIMELINE (Natural Human Fast-Close / Gentle-Open Curve)
# =============================================================================
def blink_amount(t: float, blinks) -> float:
    """Returns 0.0 (open) .. 1.0 (closed) at timestamp t."""
    val = 0.0
    for t0, close_d, hold_d, open_d in blinks:
        dt = t - t0
        if dt < 0.0:
            continue
        if dt < close_d:
            val = max(val, ease_in_out(dt / close_d))
        elif dt < close_d + hold_d:
            val = max(val, 1.0)
        elif dt < close_d + hold_d + open_d:
            u = (dt - close_d - hold_d) / open_d
            val = max(val, 1.0 - ease_out_cubic(u))
    return val


def phase_label(t: float, dur: float, bp: float) -> tuple[str, tuple[int, int, int]]:
    if bp > 0.35:
        return "BLINK", (226, 152, 86)
    if t < 1.8:
        return "STROKE // BROW", (190, 185, 195)
    if t < 3.1:
        return "STROKE // IRIS", (222, 138, 72)
    if t < 4.1:
        return "SHADING", (208, 156, 114)
    if 6.4 <= t <= 8.4:
        return "IRIS BLOOM", (236, 158, 82)
    if 10.5 <= t <= 12.2:
        return "BROW SHEEN", (210, 202, 196)
    if t >= dur - 1.1:
        return "FADE", (130, 120, 130)
    return "LIVING GAZE", (224, 146, 86)


# =============================================================================
#  RENDERER
# =============================================================================
class AsciiEyeRenderer:
    def __init__(self, assets: EyeAssets, duration: float = 15.0):
        self.A = assets
        self.duration = duration
        self.chars, self.base_idx, self.base_rgb = assets.build_char_and_color_maps()
        self.n_tone = len(assets.active_ramp)
        self.atlas = build_glyph_atlas(self.chars, assets.cw, assets.ch, font_size=max(9, int(round(assets.ch * (1.10 if assets.style == "photoreal" else 1.16)))))

        # Canvas adds a sleek obsidian margin and minimal editorial footer
        self.margin_x = 36
        self.margin_top = 28
        self.footer_h = 56
        self.canvas_w = assets.grid_w + self.margin_x * 2
        self.canvas_h = assets.grid_h + self.margin_top + self.footer_h
        # Ensure even dimensions for H.264 yuv420p compatibility
        if self.canvas_w % 2:
            self.canvas_w += 1
        if self.canvas_h % 2:
            self.canvas_h += 1

        self.ui_font = load_font(UI_FONT_CANDIDATES, 18)
        self.ui_mono = load_font(FONT_CANDIDATES, 15)

        # Blink schedule: single, natural double-blink, calm closing blink
        self.blinks = [
            (5.45, 0.11, 0.05, 0.19),
            (9.05, 0.10, 0.04, 0.16),
            (9.58, 0.10, 0.04, 0.19),
            (12.65, 0.13, 0.07, 0.24),
        ]

        # Ambient floating dust motes in deep margin space (deterministic seed)
        rng = np.random.default_rng(7)
        self.dust_n = 36
        self.dust_x = rng.uniform(0.02, 0.98, self.dust_n) * self.canvas_w
        self.dust_y0 = rng.uniform(0.05, 0.92, self.dust_n) * (self.canvas_h - self.footer_h)
        self.dust_vy = rng.uniform(-18.0, -7.0, self.dust_n)
        self.dust_ph = rng.uniform(0.0, 2.0 * math.pi, self.dust_n)
        self.dust_r = rng.uniform(1.0, 2.4, self.dust_n)

        # Per-cell living shimmer seed
        self.shimmer_ph = rng.uniform(0.0, 2.0 * math.pi, (assets.rows, assets.cols)).astype(np.float32)
        self.shimmer_spd = rng.uniform(1.2, 3.8, (assets.rows, assets.cols)).astype(np.float32)
        self.lash_char_idx = TONE_RAMP.index("=") if "=" in TONE_RAMP else 6

        # Pre-render static footer backdrop accents
        self.u_row_valid = np.isfinite(assets.u_row_g) & np.isfinite(assets.l_row_g) & (assets.l_row_g > assets.u_row_g)
        self.u_fill = np.nan_to_num(assets.u_row_g, nan=1e6)[None, :]
        self.l_fill = np.nan_to_num(assets.l_row_g, nan=-1e6)[None, :]

    def render_frame(self, t: float) -> np.ndarray:
        A = self.A
        R, C = A.rows, A.cols
        cw, ch = A.cw, A.ch

        # Start from precomputed char indices & truecolor RGB
        cidx = self.base_idx.copy()
        rgb = self.base_rgb.copy()

        # Subtle living ASCII shimmer (tiny organic whisper in tone characters)
        shimmer_val = np.sin(t * self.shimmer_spd + self.shimmer_ph)
        can_shim = (cidx >= 2) & (cidx < self.n_tone - 1) & (A.catch_g < 0.3) & (A.pupil_g < 0.4)
        shift = np.where(can_shim & (shimmer_val > 0.96), 1,
                         np.where(can_shim & (shimmer_val < -0.96), -1, 0))
        cidx = np.clip(cidx + shift, 0, len(self.chars) - 1)

        # Very subtle, natural light breathing inside the dark brown iris (NO fake orange/gold glow!)
        if A.style == "photoreal":
            iris_breath = 0.04 * math.sin(t * 2.1)
            bloom_env = math.exp(-((t - 7.35) / 0.85) ** 2)
            if bloom_env > 0.01:
                wave_r = ((t - 6.35) / 1.9) * 1.15
                ring = np.exp(-((A.d_iris_g - wave_r) / 0.17) ** 2) * A.iris_g * bloom_env
                rgb[..., 0] += ring * 30.0
                rgb[..., 1] += ring * 22.0
                rgb[..., 2] += ring * 14.0
            iris_glow = 1.0 + iris_breath + 0.08 * bloom_env
            rgb = np.where(A.iris_g[..., None] > 0.25, rgb * iris_glow, rgb)
        else:
            iris_breath = 0.05 * math.sin(t * 2.1)
            bloom_env = math.exp(-((t - 7.35) / 0.85) ** 2)
            if bloom_env > 0.01:
                wave_r = ((t - 6.35) / 1.9) * 1.15
                ring = np.exp(-((A.d_iris_g - wave_r) / 0.17) ** 2) * A.iris_g * bloom_env
                rgb[..., 0] += ring * 74.0
                rgb[..., 1] += ring * 48.0
                rgb[..., 2] += ring * 28.0
            iris_glow = 1.0 + iris_breath + 0.18 * bloom_env
            rgb = np.where(A.iris_g[..., None] > 0.25, rgb * iris_glow, rgb)

        # Specular catchlight twinkle
        twinkle = 1.0 + 0.18 * (0.5 + 0.5 * math.sin(t * 4.2))
        rgb = np.where(A.catch_g[..., None] > 0.35, rgb * twinkle, rgb)

        # Subtle glossy sheen sweeping across the thick eyebrow arch (~10.5s .. 12.2s)
        if 10.4 <= t <= 12.3:
            sx = (t - 10.4) / 1.9
            brow_sweep = np.exp(-(((A.rx_g / max(C - 1, 1)) - sx) / 0.11) ** 2) * (A.brow_g > 0.22)
            rgb[..., 0] += brow_sweep * 68.0
            rgb[..., 1] += brow_sweep * 62.0
            rgb[..., 2] += brow_sweep * 58.0

        # -----------------------------------------------------------------
        #  REALISTIC DYNAMIC BLINK
        #  If a real closed-eye photo (`1.jpg`) was aligned via OpenCV,
        #  morph smoothly into the REAL closed eyelid & downward lashes!
        # -----------------------------------------------------------------
        bp = blink_amount(t, self.blinks)
        if bp > 0.005 and getattr(A, "closed_char_g", None) is not None:
            # Progressive downward sweep across the eye socket driven by blink progress bp
            u_top = self.u_fill - 4.5
            l_bot = self.l_fill + 11.5  # includes real downward-fanning lashes from 1.jpg!
            lid_edge = u_top + (l_bot - u_top) * bp
            valid = self.u_row_valid[None, :]
            # Soft vertical transition front (smooth realistic motion blur)
            wipe = np.clip((lid_edge - A.ry_g) / 3.8, 0.0, 1.0)
            in_socket = valid & (A.ry_g >= u_top - 2.0) & (A.ry_g <= l_bot + 4.0)
            blend = np.where(in_socket, wipe * min(1.0, bp * 1.35), 0.0)
            # At full blink (bp > 0.85), blend full socket including lower lashes smoothly
            if bp > 0.82:
                full_w = smoothstep(0.82, 0.98, bp)
                sock_soft = np.clip((1.0 - np.abs(A.ry_g - (u_top + l_bot) * 0.5) / ((l_bot - u_top) * 0.62)), 0.0, 1.0)
                blend = np.maximum(blend, np.where(in_socket, full_w * sock_soft, 0.0))

            rgb = rgb * (1.0 - blend[..., None]) + A.closed_rgb_graded_g * blend[..., None]
            cidx = np.where(blend > 0.48, A.closed_char_g, cidx)

            # Subtle real human eyebrow micro-drop (~0.5 cell) during the peak of the blink
            if bp > 0.2:
                brow_drop = int(round(bp * 0.8))
                if brow_drop > 0:
                    b0 = max(0, int(A.brow_yg[0]))
                    b1 = min(R - brow_drop - 1, int(A.brow_yg[1]))
                    rgb[b0 + brow_drop:b1 + brow_drop] = rgb[b0:b1]
                    cidx[b0 + brow_drop:b1 + brow_drop] = cidx[b0:b1]
        elif bp > 0.005:
            # Slight extra top padding so ZERO white sclera ever peeks above closed lid
            u_pad = self.u_fill - 3.6
            l_pad = self.l_fill + 0.8
            lid_edge = self.u_fill + (l_pad - self.u_fill) * bp
            valid = self.u_row_valid[None, :]
            # Soft feather margin so eyelid blends smoothly into surrounding skin
            covered = valid & (A.ry_g >= u_pad) & (A.ry_g <= lid_edge + 0.3)
            cov_f = np.clip((lid_edge + 0.5 - A.ry_g) / 1.4, 0.0, 1.0) * valid * np.clip((A.ry_g - u_pad) / 1.8, 0.0, 1.0)
            lid_lum = np.clip((0.299 * A.lid_rgb_g[..., 0] + 0.587 * A.lid_rgb_g[..., 1] + 0.114 * A.lid_rgb_g[..., 2]) / 255.0, 0.0, 1.0)
            lid_cidx = np.clip((lid_lum * (self.n_tone - 1)).round().astype(np.int32), 2, self.n_tone - 3)

            rgb = rgb * (1.0 - cov_f[..., None]) + A.lid_rgb_g * cov_f[..., None]
            cidx = np.where(covered & (cov_f > 0.45), lid_cidx, cidx)

            # Feathery curved upper lash sweep along lid_edge (tapered at inner/outer corners)
            dist_edge = A.ry_g - lid_edge
            ex0, ex1 = np.argmax(self.u_row_valid), C - 1 - np.argmax(self.u_row_valid[::-1])
            eu = np.clip((A.rx_g - ex0) / max(ex1 - ex0, 1), 0.0, 1.0)
            lash_weight = np.clip(np.sin(eu * math.pi) ** 0.65, 0.0, 1.0)
            lash_core = valid & (dist_edge >= -0.8) & (dist_edge <= 0.7) & (lash_weight > 0.15)
            lash_tick_pat = (np.sin(A.rx_g * 2.1 + eu * 5.0) > 0.15)
            lash_wisp = valid & (dist_edge > 0.7) & (dist_edge <= 2.3 * lash_weight) & lash_tick_pat
            wisp_dir = np.where(eu < 0.42, self.n_tone + 1, np.where(eu > 0.62, self.n_tone + 3, self.n_tone + 0))
            core_char = np.where(eu < 0.35, self.n_tone + 1, np.where(eu > 0.72, self.n_tone + 3, self.n_tone + 2))

            lash_col = np.array([58.0, 44.0, 40.0], dtype=np.float32)[None, None, :]
            wisp_col = np.array([82.0, 64.0, 58.0], dtype=np.float32)[None, None, :]
            cidx = np.where(lash_core, core_char, cidx)
            rgb = np.where(lash_core[..., None], lash_col * (0.65 + 0.35 * lash_weight[..., None]), rgb)
            cidx = np.where(lash_wisp, wisp_dir, cidx)
            rgb = np.where(lash_wisp[..., None], rgb * 0.45 + wisp_col * 0.55, rgb)

        # -----------------------------------------------------------------
        #  ACT 1: STROKE-BY-STROKE ARTIST DRAW-IN REVEAL
        # -----------------------------------------------------------------
        dt_rev = t - A.reveal_t
        alpha = np.clip(dt_rev / 0.42, 0.0, 1.0)
        # Sparkling amber-ivory cursor glint right on the drawing edge
        spark = np.exp(-((dt_rev - 0.06) / 0.14) ** 2) * (dt_rev >= -0.04) * (alpha < 0.99)
        if np.any(spark > 0.02):
            spark_col = np.array([255.0, 210.0, 155.0])[None, None, :]
            rgb = rgb * (1.0 - spark[..., None] * 0.65) + spark_col * (spark[..., None] * 0.65)
            # Slightly reveal glint even on dark hairs so the stroke sweeps visibly!
            alpha = np.clip(alpha + spark * 0.55, 0.0, 1.0)

        # Smooth fade out at end for graceful looping
        end_fade = 1.0 - smoothstep(self.duration - 1.15, self.duration - 0.05, t)
        alpha = alpha * float(end_fade)

        # Keep RGB bounded
        rgb = np.clip(rgb, 0.0, 255.0)

        # -----------------------------------------------------------------
        #  VECTORIZED HIGH-SPEED TRUECOLOR ASCII RASTERIZATION
        # -----------------------------------------------------------------
        # Colour -eye/ascii_eye.py secret sauce: `0.30` faint real color backing behind each char
        # makes photoreal mode look unmistakably like the user's REAL eye!
        if A.style == "photoreal":
            tint_w = (0.32 * (1.0 - A.stroke_mask * 0.35)) * alpha
        else:
            tint_w = (0.11 * (1.0 - A.stroke_mask * 0.78) + 0.08 * A.iris_g) * alpha
        bg_tint = BG_RGB[None, None, :] * (1.0 - tint_w[..., None]) + rgb * tint_w[..., None]
        # Glyph alpha bitmap per cell -> (R, C, ch, cw)
        g_map = self.atlas[cidx]  # float32 (R, C, ch, cw)
        a5 = alpha[:, :, None, None, None].astype(np.float32)
        fg = rgb[:, :, None, None, :].astype(np.float32) * a5 + BG_RGB[None, None, None, None, :] * (1.0 - a5)
        bg_cell = bg_tint[:, :, None, None, :].astype(np.float32)
        cell_px = fg * g_map[..., None] + bg_cell * (1.0 - g_map[..., None])
        eye_img = cell_px.transpose(0, 2, 1, 3, 4).reshape(A.grid_h, A.grid_w, 3)

        # Subtle luminous bloom on the catchlight + iris bloom + reveal spark!
        lum_px = 0.299 * eye_img[..., 0] + 0.587 * eye_img[..., 1] + 0.114 * eye_img[..., 2]
        bright = np.clip((lum_px - 172.0) / 83.0, 0.0, 1.0)[..., None] * eye_img
        glow_s = cv2.GaussianBlur(bright, (0, 0), 3.0)
        glow_w = cv2.GaussianBlur(bright, (0, 0), 11.0)
        eye_img = np.clip(eye_img + 0.30 * glow_s + 0.22 * glow_w, 0.0, 255.0)

        # Subtle cinematic breathing micro-zoom during living phase
        zoom = 1.0
        if t > 3.8:
            zoom = 1.0 + 0.022 * (0.5 - 0.5 * math.cos(min(max((t - 3.8) / 10.2, 0.0), 1.0) * 2.0 * math.pi))
        if zoom > 1.001:
            zh, zw = int(round(A.grid_h / zoom)), int(round(A.grid_w / zoom))
            # Zoom centered cleanly between eyebrow and brown iris!
            zx0 = int(round((A.grid_w - zw) * 0.52))
            zy0 = int(round((A.grid_h - zh) * 0.48))
            patch = eye_img[zy0:zy0 + zh, zx0:zx0 + zw]
            eye_img = cv2.resize(patch, (A.grid_w, A.grid_h), interpolation=cv2.INTER_LINEAR)

        # Compose onto obsidian canvas
        canvas = np.empty((self.canvas_h, self.canvas_w, 3), dtype=np.float32)
        canvas[...] = BG_RGB
        y_off = self.margin_top
        x_off = self.margin_x
        canvas[y_off:y_off + A.grid_h, x_off:x_off + A.grid_w] = eye_img

        # Ambient warm-amber dust motes drifting softly around edges
        pil_img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(pil_img, "RGBA")

        for i in range(self.dust_n):
            dy = (self.dust_y0[i] + self.dust_vy[i] * t) % (self.canvas_h - self.footer_h)
            dx = self.dust_x[i] + math.sin(t * 0.7 + self.dust_ph[i]) * 8.0
            # Keep dust outside the iris center so it stays classy
            if (x_off + 0.14 * A.grid_w < dx < x_off + 0.86 * A.grid_w) and (y_off + 0.15 * A.grid_h < dy < y_off + 0.85 * A.grid_h):
                continue
            a_d = int(max(0.0, min(1.0, (0.35 + 0.65 * math.sin(t * 1.8 + self.dust_ph[i])) * float(end_fade))) * 115)
            r_d = self.dust_r[i]
            draw.ellipse([dx - r_d, dy - r_d, dx + r_d, dy + r_d], fill=(238, 178, 118, a_d))

        # Sleek minimal hairline corners around ASCII portrait frame
        fx0, fy0 = x_off - 8, y_off - 8
        fx1, fy1 = x_off + A.grid_w + 8, y_off + A.grid_h + 8
        c_len = 22
        corner_a = int(105 * float(end_fade))
        cc = (198, 134, 82, corner_a)
        for (px, py, sx, sy) in ((fx0, fy0, 1, 1), (fx1, fy0, -1, 1), (fx0, fy1, 1, -1), (fx1, fy1, -1, -1)):
            draw.line([(px, py), (px + sx * c_len, py)], fill=cc, width=2)
            draw.line([(px, py), (px, py + sy * c_len)], fill=cc, width=2)

        # Minimal Editorial Footer (clean, unobstructed, proper niss branding!)
        fy = self.canvas_h - self.footer_h // 2
        draw.line([(x_off, self.canvas_h - self.footer_h + 4),
                   (x_off + A.grid_w, self.canvas_h - self.footer_h + 4)],
                  fill=(80, 58, 44, int(110 * float(end_fade))), width=1)

        label, dot_col = phase_label(t, self.duration, bp)
        pulse = 0.72 + 0.28 * math.sin(t * 4.5)
        fa = float(end_fade)
        draw.ellipse([x_off + 2, fy - 4, x_off + 10, fy + 4],
                     fill=(int(dot_col[0] * pulse), int(dot_col[1] * pulse), int(dot_col[2] * pulse), int(255 * fa)))
        draw.text((x_off + 20, fy), f"{APP_TITLE}", font=self.ui_font,
                  fill=(235, 224, 214, int(235 * fa)), anchor="lm")
        draw.text((x_off + 132, fy + 1), f"//  {label}", font=self.ui_mono,
                  fill=(165, 138, 118, int(210 * fa)), anchor="lm")

        # Quiet hairline progress bar in footer center
        bar_w = 240
        bar_x = self.canvas_w // 2 - bar_w // 2
        prog = max(0.0, min(1.0, t / self.duration))
        draw.rectangle([bar_x, fy - 1, bar_x + bar_w, fy + 1], fill=(55, 42, 36, int(180 * fa)))
        draw.rectangle([bar_x, fy - 1, bar_x + int(bar_w * prog), fy + 1], fill=(224, 146, 86, int(230 * fa)))

        # Right side branding
        draw.text((x_off + A.grid_w, fy), f"{C}×{R}  ·  {BRAND_HANDLE}",
                  font=self.ui_mono, fill=(196, 166, 138, int(225 * fa)), anchor="rm")

        return np.asarray(pil_img, dtype=np.uint8)

    def print_ansi_frame(self, t: float):
        """Render a compact 24-bit ANSI frame live in terminal."""
        A = self.A
        term_cols, term_lines = shutil.get_terminal_size((100, 32))
        step_x = max(1, math.ceil(A.cols / max(term_cols - 2, 20)))
        step_y = max(1, math.ceil(A.rows / max(term_lines - 3, 12)))
        cidx = self.base_idx[::step_y, ::step_x]
        rgb = self.base_rgb[::step_y, ::step_x]
        bp = blink_amount(t, self.blinks)
        u = self.u_fill[:, ::step_x]
        l = self.l_fill[:, ::step_x]
        ry = A.ry_g[::step_y, :]
        valid = self.u_row_valid[None, ::step_x]
        alpha = np.clip((t - A.reveal_t[::step_y, ::step_x]) / 0.4, 0.0, 1.0)
        lines = ["\x1b[H"]
        lid_edge = u + (l - u) * bp
        for r in range(cidx.shape[0]):
            parts = []
            for c in range(cidx.shape[1]):
                a = float(alpha[r, c])
                if a < 0.08:
                    parts.append(" ")
                    continue
                if bp > 0.01 and valid[0, c] and u[0, c] <= ry[r, 0] <= lid_edge[0, c]:
                    ch = "-" if abs(ry[r, 0] - lid_edge[0, c]) < step_y * 1.1 else ":"
                    cr, cg, cb = [int(v * a) for v in A.lid_color]
                else:
                    ch = self.chars[int(cidx[r, c])]
                    cr, cg, cb = [int(v * a) for v in rgb[r, c]]
                parts.append(f"\x1b[38;2;{cr};{cg};{cb}m{ch}")
            lines.append("".join(parts) + "\x1b[0m")
        lbl, _ = phase_label(t, self.duration, bp)
        lines.append(f"\x1b[38;2;224;146;86m  {APP_TITLE} // {lbl}   |   {BRAND_HANDLE}\x1b[0m")
        sys.stdout.write("\n".join(lines))
        sys.stdout.flush()


# =============================================================================
#  EXPORT (MP4, GIF, STILLS) & CLI
# =============================================================================
def export_mp4(renderer: AsciiEyeRenderer, out_path: Path, fps: int):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg not found on PATH. Install ffmpeg to export MP4.")
    n_frames = int(round(renderer.duration * fps))
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{renderer.canvas_w}x{renderer.canvas_h}",
        "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_path),
    ]
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for i in range(n_frames):
            t = i / fps
            frame = renderer.render_frame(t)
            proc.stdin.write(frame.tobytes())
            if i % 15 == 0 or i == n_frames - 1:
                pct = (i + 1) / n_frames * 100.0
                print(f"\r  rendering MP4: {pct:5.1f}%  ({i + 1}/{n_frames} frames)", end="", flush=True)
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with status {ret}")
    except Exception:
        proc.kill()
        raise
    print(f"\r  done -> {out_path}  ({renderer.canvas_w}x{renderer.canvas_h}, {n_frames} frames, {time.time() - t0:.1f}s)")


def export_gif_from_mp4(mp4_path: Path, gif_path: Path, width: int = 720, fps: int = 12):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return
    palette = gif_path.with_suffix(".palette.png")
    vf = f"fps={fps},scale={width}:-1:flags=lanczos"
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(mp4_path),
                    "-vf", f"{vf},palettegen=max_colors=128:stats_mode=diff", str(palette)], check=True)
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(mp4_path), "-i", str(palette),
                    "-lavfi", f"{vf} [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=3",
                    str(gif_path)], check=True)
    if palette.exists():
        palette.unlink()
    print(f"  gif  -> {gif_path}  ({gif_path.stat().st_size / 1024:.0f} KB)")


def main():
    ap = argparse.ArgumentParser(description="Cinematic Truecolor ASCII Eye Animation by niss")
    ap.add_argument("--image", default=None, help="Path to close-up eye photograph")
    ap.add_argument("--config", default=None, help="Path to eye_config.json (optional)")
    ap.add_argument("--out", default="eye_ascii.mp4", help="Output MP4 filename")
    ap.add_argument("--gif", default=None, help="Optional preview GIF filename")
    ap.add_argument("--cols", type=int, default=220, help="ASCII characters per row")
    ap.add_argument("--cw", type=int, default=6, help="Glyph cell width in px")
    ap.add_argument("--ch", type=int, default=10, help="Glyph cell height in px")
    ap.add_argument("--fps", type=int, default=30, help="Frames per second")
    ap.add_argument("--duration", type=float, default=15.0, help="Video duration in seconds")
    ap.add_argument("--stills", nargs="*", type=float, default=None, help="Save PNG previews at timestamps and exit")
    ap.add_argument("--stills-dir", default=".", help="Directory to write preview PNGs")
    ap.add_argument("--style", choices=("photoreal", "cinematic"), default="photoreal",
                    help="photoreal (ASCII eyes + Colour-eye fusion) or cinematic (dark editorial)")
    ap.add_argument("--closed", default=None, help="Optional real closed-eye reference photo (OpenCV-aligned blink)")
    ap.add_argument("--brown", type=float, default=None, help="Subtle brown eye warmth 0.0..1.0 (default from config or 0.30)")
    ap.add_argument("--live", action="store_true", help="Play live 24-bit ANSI animation in terminal")
    args = ap.parse_args()

    script_dir = Path(__file__).resolve().parent
    im, cfg, img_path = load_config(args.image, args.config, script_dir)
    closed_path = Path(args.closed) if args.closed else (
        (script_dir / cfg["closed_image"]) if cfg.get("closed_image") and (script_dir / cfg["closed_image"]).exists() else None
    )
    print(f"Loaded eye image: {img_path.name} ({im.size[0]}x{im.size[1]})"
          + (f"  |  closed ref: {closed_path.name}" if closed_path else ""))

    assets = EyeAssets(im, cfg, cols=args.cols, cw=args.cw, ch=args.ch,
                       style=args.style, closed_path=closed_path, brown_strength=args.brown)
    renderer = AsciiEyeRenderer(assets, duration=args.duration)
    print(f"ASCII grid: {assets.cols}x{assets.rows} chars -> canvas {renderer.canvas_w}x{renderer.canvas_h} px")

    if args.stills is not None:
        sdir = Path(args.stills_dir)
        sdir.mkdir(parents=True, exist_ok=True)
        for ts in args.stills:
            frame = renderer.render_frame(ts)
            p = sdir / f"still_{ts:05.2f}s.png"
            Image.fromarray(frame).save(p)
            print(f"  saved {p}")
        return

    if args.live:
        sys.stdout.write("\x1b[2J\x1b[?25l")
        sys.stdout.flush()
        t0 = time.time()
        try:
            while True:
                t = (time.time() - t0) % args.duration
                renderer.print_ansi_frame(t)
                time.sleep(0.05)
        except KeyboardInterrupt:
            pass
        finally:
            sys.stdout.write("\x1b[?25h\x1b[0m\n")
            sys.stdout.flush()
        return

    out_path = Path(args.out)
    export_mp4(renderer, out_path, fps=args.fps)
    if args.gif:
        export_gif_from_mp4(out_path, Path(args.gif))


if __name__ == "__main__":
    main()
