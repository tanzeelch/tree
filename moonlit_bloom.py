"""
moonlit_bloom.py
----------------
Self-contained procedural ASCII/glyph generative art animation with a
synchronized dark-mode Python IDE split-screen, exported as a 20-second
vertical 9:16 MP4 (1080x1920).

Dependencies: numpy, Pillow (PIL), opencv-python (cv2).
No external image assets are used; all geometry, glyphs, craters, ripples,
bloom, and IDE UI are generated procedurally.
"""

from __future__ import annotations

import math
import os
import re
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# =============================================================================
# CONFIGURATION
# =============================================================================
WIDTH = 1080
HEIGHT = 1920
FPS = 30
DURATION = 20.0
TOTAL_FRAMES = int(FPS * DURATION)

END_TEXT_TOP = "LOVE"       # Rendered as: L [Moon as O] V E
END_TEXT_BOTTOM = "ME"      # Rendered as: M E

PREVIEW_MODE = False        # Set True to show live preview window while exporting
OUTPUT_PATH = "moonlit_bloom.mp4"
SEED = 42

# Split-screen layout
ART_SPLIT_H = int(HEIGHT * 0.65)        # 1248 px (top ~65%)
IDE_H = HEIGHT - ART_SPLIT_H            # 672 px  (bottom ~35%)

# World coordinate geometry
WATERLINE_Y = 918.0
MOON_INIT_X = 278.0
MOON_INIT_Y = 278.0
MOON_INIT_R = 114.0

# Glyph ramp (sparse -> dense)
GLYPH_CHARS = list(".:;-=+*#%@/\\")
GLYPH_COUNT = len(GLYPH_CHARS)

# Grid cell size for dense stippled layers (ultra-fast vectorized blitting)
CELL_W = 8
CELL_H = 10
GRID_COLS = WIDTH // CELL_W             # 135
GRID_ROWS = HEIGHT // CELL_H            # 192

# =============================================================================
# COLOR PALETTE (RGB tuples)
# =============================================================================
def hex_to_rgb(h: str) -> Tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))

def hex_to_bgr_f(h: str) -> np.ndarray:
    r, g, b = hex_to_rgb(h)
    return np.array([b, g, r], dtype=np.float32) / 255.0

COL_DEEP_TEAL    = hex_to_bgr_f("#0d4a46")
COL_EMERALD      = hex_to_bgr_f("#189a8e")
COL_CYAN_MINT    = hex_to_bgr_f("#56f0d8")
COL_HILL_TEAL    = hex_to_bgr_f("#072624")
COL_HILL_EDGE    = hex_to_bgr_f("#0f4f4a")

COL_CRIMSON      = hex_to_bgr_f("#881337")
COL_HOT_PINK     = hex_to_bgr_f("#e11d48")
COL_SAKURA_ROSE  = hex_to_bgr_f("#fb7185")
COL_PALE_PINK    = hex_to_bgr_f("#fbcfe8")

COL_ICE_BLUE     = hex_to_bgr_f("#94a3b8")
COL_SILVER       = hex_to_bgr_f("#cbd5e1")
COL_WHITE        = hex_to_bgr_f("#f8fafc")

COL_WATER_DARK   = hex_to_bgr_f("#061e1d")
COL_WATER_MID    = hex_to_bgr_f("#0d3c39")
COL_WATER_LIGHT  = hex_to_bgr_f("#247a74")
COL_RIPPLE_CYAN  = hex_to_bgr_f("#a5f3fc")

# IDE UI colors (RGB for Pillow)
IDE_BG           = hex_to_rgb("#0f111a")
IDE_TOP_BG       = hex_to_rgb("#141724")
IDE_TAB_ACTIVE   = hex_to_rgb("#0f111a")
IDE_BORDER       = hex_to_rgb("#1f2538")
IDE_LINE_HL      = hex_to_rgb("#1e293b")
IDE_GUTTER       = hex_to_rgb("#475569")
IDE_GHOST        = hex_to_rgb("#64748b")
IDE_TEXT         = hex_to_rgb("#cbd5e1")
IDE_KW           = hex_to_rgb("#c792ea")  # purple keywords
IDE_FUNC         = hex_to_rgb("#82aaff")  # blue functions
IDE_FUNC_DEF     = hex_to_rgb("#ffcb6b")  # yellow defs
IDE_NUM          = hex_to_rgb("#f78c6c")  # orange numbers
IDE_SELF         = hex_to_rgb("#f07178")  # coral self
IDE_OP           = hex_to_rgb("#89ddff")  # cyan operators
IDE_COMMENT      = hex_to_rgb("#546e7a")
IDE_ACCENT       = hex_to_rgb("#3b82f6")
IDE_STATUS_BG    = hex_to_rgb("#0b0d14")

# =============================================================================
# EASING & MATH UTILITIES
# =============================================================================
def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if v < lo else (hi if v > hi else v)

def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = clamp((x - edge0) / max(edge1 - edge0, 1e-6))
    return t * t * (3.0 - 2.0 * t)

def ease_in_out_cubic(t: float) -> float:
    t = clamp(t)
    if t < 0.5:
        return 4.0 * t * t * t
    return 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0

def ease_out_cubic(t: float) -> float:
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3

def ease_in_cubic(t: float) -> float:
    t = clamp(t)
    return t * t * t

def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t

def lerp_arr(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    return a + (b - a) * t

def cubic_bezier(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    t: float,
) -> Tuple[float, float]:
    u = 1.0 - t
    x = u**3 * p0[0] + 3 * u**2 * t * p1[0] + 3 * u * t**2 * p2[0] + t**3 * p3[0]
    y = u**3 * p0[1] + 3 * u**2 * t * p1[1] + 3 * u * t**2 * p2[1] + t**3 * p3[1]
    return x, y

def cubic_bezier_deriv(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    t: float,
) -> Tuple[float, float]:
    u = 1.0 - t
    dx = (
        3 * u**2 * (p1[0] - p0[0])
        + 6 * u * t * (p2[0] - p1[0])
        + 3 * t**2 * (p3[0] - p2[0])
    )
    dy = (
        3 * u**2 * (p1[1] - p0[1])
        + 6 * u * t * (p2[1] - p1[1])
        + 3 * t**2 * (p3[1] - p2[1])
    )
    return dx, dy

# =============================================================================
# FONT LOADING
# =============================================================================
def _load_font(candidates: List[str], size: int) -> ImageFont.FreeTypeFont:
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()

def load_fonts():
    mono_paths = [
        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\lucon.ttf",
        r"C:\Windows\Fonts\cour.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/System/Library/Fonts/Menlo.ttc",
    ]
    mono_bold_paths = [
        r"C:\Windows\Fonts\consolab.ttf",
        r"C:\Windows\Fonts\courbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    ]
    ui_paths = [
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    ui_bold_paths = [
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\calibrib.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    serif_paths = [
        r"C:\Windows\Fonts\georgia.ttf",
        r"C:\Windows\Fonts\times.ttf",
        r"C:\Windows\Fonts\cambria.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    ]
    return {
        "glyph": _load_font(mono_bold_paths + mono_paths, 12),
        "glyph_sm": _load_font(mono_bold_paths + mono_paths, 10),
        "glyph_lg": _load_font(mono_bold_paths + mono_paths, 16),
        "ide_code": _load_font(mono_paths, 21),
        "ide_code_sm": _load_font(mono_paths, 17),
        "ide_ui": _load_font(ui_paths, 18),
        "ide_ui_bold": _load_font(ui_bold_paths, 18),
        "ide_status": _load_font(mono_paths, 15),
        "serif": _load_font(serif_paths, 210),
    }

# =============================================================================
# GLYPH ATLAS & FAST BLITTING
# =============================================================================
class GlyphAtlas:
    """Pre-rasterizes ASCII characters into float32 alpha masks for fast rendering."""

    def __init__(self, font: ImageFont.FreeTypeFont, w: int, h: int, chars: List[str]):
        self.w = w
        self.h = h
        self.chars = chars
        self.masks = np.zeros((len(chars), h, w), dtype=np.float32)
        for i, ch in enumerate(chars):
            img = Image.new("L", (w, h), 0)
            draw = ImageDraw.Draw(img)
            bbox = draw.textbbox((0, 0), ch, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            ox = (w - tw) / 2.0 - bbox[0]
            oy = (h - th) / 2.0 - bbox[1]
            draw.text((ox, oy), ch, fill=255, font=font)
            arr = np.asarray(img, dtype=np.float32) / 255.0
            # Slightly boost thin strokes so tiny glyphs stay crisp
            self.masks[i] = np.clip(arr * 1.18, 0.0, 1.0)

    def blit_points(
        self,
        canvas: np.ndarray,
        xs: np.ndarray,
        ys: np.ndarray,
        colors: np.ndarray,
        glyph_ids: np.ndarray,
        alphas: np.ndarray,
        mode: str = "add",
    ) -> int:
        """
        Blit a batch of glyph sprites centered at (xs, ys) onto canvas (H, W, 3).
        Returns number of visible glyphs drawn.
        """
        if len(xs) == 0:
            return 0
        H, W, _ = canvas.shape
        hw = self.w // 2
        hh = self.h // 2

        ix = np.rint(xs).astype(np.int32) - hw
        iy = np.rint(ys).astype(np.int32) - hh

        # Filter strictly inside bounds for fast path
        valid = (
            (ix >= 0)
            & (iy >= 0)
            & (ix + self.w <= W)
            & (iy + self.h <= H)
            & (alphas > 0.02)
        )
        if not np.any(valid):
            return 0

        ix = ix[valid]
        iy = iy[valid]
        cols = colors[valid]
        gids = glyph_ids[valid]
        als = alphas[valid]
        masks = self.masks
        gw, gh = self.w, self.h

        if mode == "over":
            for i in range(len(ix)):
                x0, y0 = ix[i], iy[i]
                m = masks[gids[i]] * als[i]
                patch = canvas[y0 : y0 + gh, x0 : x0 + gw]
                m3 = m[:, :, None]
                patch[:] = patch * (1.0 - m3) + cols[i] * m3
        else:
            for i in range(len(ix)):
                x0, y0 = ix[i], iy[i]
                m = masks[gids[i]] * als[i]
                canvas[y0 : y0 + gh, x0 : x0 + gw] += m[:, :, None] * cols[i]
        return int(len(ix))


# =============================================================================
# PROCEDURAL SCENE DATA STRUCTURES
# =============================================================================
@dataclass
class BranchSeg:
    p0: Tuple[float, float]
    p1: Tuple[float, float]
    r0: float
    r1: float
    depth: int
    t_start: float
    t_end: float

@dataclass
class BlossomCluster:
    cx: float
    cy: float
    rx: float
    ry: float
    t_start: float
    t_end: float
    density: int
    seed: int

# =============================================================================
# SCENE BUILDER (Deterministic)
# =============================================================================
class SceneData:
    def __init__(self, seed: int = SEED):
        self.rng = np.random.default_rng(seed)
        self.branches: List[BranchSeg] = []
        self.clusters: List[BlossomCluster] = []
        self._build_tree()
        self._build_bark_points()
        self._build_blossom_points()
        self._build_moon_points()
        self._build_hills_points()
        self._build_ambient_petals()
        self._build_birds()
        self._build_end_text_points()

    def _add_branch(
        self,
        p0: Tuple[float, float],
        angle: float,
        length: float,
        radius: float,
        depth: int,
        t_start: float,
        curvature: float,
        max_depth: int = 5,
    ):
        steps = max(3, int(length / 26))
        cur = p0
        cur_angle = angle
        cur_r = radius
        t_cur = t_start
        dt_total = 0.55 if depth == 0 else max(0.18, 0.42 * (0.78 ** depth))
        dt = dt_total / steps

        for s in range(steps):
            frac = (s + 1) / steps
            seg_len = length / steps
            nxt_angle = cur_angle + curvature * (0.55 + 0.45 * math.sin(s * 1.4 + depth))
            nxt = (
                cur[0] + math.cos(nxt_angle) * seg_len,
                cur[1] + math.sin(nxt_angle) * seg_len,
            )
            nxt_r = cur_r * (0.90 if depth == 0 else 0.84)
            t_nxt = t_cur + dt
            self.branches.append(
                BranchSeg(cur, nxt, cur_r, nxt_r, depth, t_cur, t_nxt)
            )

            # Spawn side branches organically along the trunk
            if depth == 0 and s in (3, 5, 7, 9):
                side = -1 if s in (3, 7) else 1
                sub_angle = nxt_angle + side * self.rng.uniform(0.55, 0.95)
                sub_len = self.rng.uniform(115, 195) * (1.0 - 0.10 * (s / steps))
                self._add_branch(
                    nxt, sub_angle, sub_len, nxt_r * 0.78, depth + 1,
                    t_nxt - 0.05, -side * self.rng.uniform(0.08, 0.18), max_depth
                )

            cur = nxt
            cur_angle = nxt_angle
            cur_r = nxt_r
            t_cur = t_nxt

        # Fork at tip
        if depth < max_depth and cur_r > 2.2:
            if depth == 0:
                forks = [(-0.78, 0.84), (-0.18, 0.80), (0.52, 0.74)]
            elif depth == 1:
                forks = [(-0.58, 0.76), (0.48, 0.72)]
            else:
                n_f = 2 if depth <= 3 else (2 if self.rng.random() < 0.55 else 1)
                if n_f == 2:
                    forks = [
                        (-self.rng.uniform(0.32, 0.68), self.rng.uniform(0.68, 0.82)),
                        (self.rng.uniform(0.28, 0.66), self.rng.uniform(0.66, 0.82)),
                    ]
                else:
                    forks = [(self.rng.uniform(-0.35, 0.35), self.rng.uniform(0.68, 0.82))]

            for da, lscale in forks:
                self._add_branch(
                    cur,
                    cur_angle + da + self.rng.uniform(-0.08, 0.08),
                    length * lscale * self.rng.uniform(0.86, 1.12),
                    max(1.8, cur_r * 0.76),
                    depth + 1,
                    t_cur - 0.04,
                    self.rng.uniform(-0.18, 0.18),
                    max_depth,
                )
        else:
            # Terminal twigs get rich sakura blossom clusters
            self.clusters.append(
                BlossomCluster(
                    cx=cur[0],
                    cy=cur[1],
                    rx=self.rng.uniform(44, 78),
                    ry=self.rng.uniform(28, 52),
                    t_start=2.55 + clamp((920.0 - cur[1]) / 780.0) * 1.45 + self.rng.uniform(0.0, 0.55),
                    t_end=0.0,  # filled below
                    density=int(self.rng.integers(68, 128)),
                    seed=int(self.rng.integers(0, 1_000_000)),
                )
            )
            self.clusters[-1].t_end = self.clusters[-1].t_start + self.rng.uniform(1.0, 1.8)

    def _build_tree(self):
        # Gnarled roots fanning onto waterline
        root_base = (632.0, WATERLINE_Y + 6.0)
        for dx, angle, ln, rad in [
            (-58, 2.75, 86, 14),
            (-26, 2.52, 62, 16),
            (22, 0.58, 72, 14),
            (54, 0.34, 92, 12),
        ]:
            self.branches.append(
                BranchSeg(
                    (root_base[0] + dx * 0.25, root_base[1] - 12),
                    (root_base[0] + dx + math.cos(angle) * ln * 0.55, WATERLINE_Y + 12),
                    rad, 3.0, 0, 0.0, 0.45
                )
            )

        # Sweeping bonsai trunk rising up and slightly left, then arching gracefully
        self._add_branch(
            p0=(635.0, WATERLINE_Y + 2.0),
            angle=-1.92,
            length=340.0,
            radius=33.0,
            depth=0,
            t_start=0.05,
            curvature=0.11,
            max_depth=4,
        )
        # Secondary low dramatic limb reaching left toward the moon
        self._add_branch(
            p0=(598.0, 742.0),
            angle=-2.62,
            length=190.0,
            radius=15.0,
            depth=1,
            t_start=0.72,
            curvature=0.07,
            max_depth=4,
        )
        # Secondary sweeping limb reaching right
        self._add_branch(
            p0=(622.0, 665.0),
            angle=-0.62,
            length=185.0,
            radius=13.5,
            depth=1,
            t_start=0.92,
            curvature=0.09,
            max_depth=4,
        )

        # Extra curated canopy clusters so the crown silhouette is lush & balanced
        hero_clusters = [
            (370, 505, 86, 46, 2.75, 190),
            (465, 420, 96, 52, 2.95, 220),
            (555, 345, 108, 56, 3.15, 240),
            (660, 295, 112, 58, 3.30, 245),
            (785, 370, 104, 54, 3.45, 225),
            (865, 470, 90, 48, 3.60, 195),
            (515, 515, 88, 44, 3.20, 185),
            (725, 485, 88, 45, 3.40, 185),
            (305, 595, 68, 38, 3.55, 145),
            (605, 215, 84, 44, 3.50, 175),
        ]
        for cx, cy, rx, ry, ts, dens in hero_clusters:
            self.clusters.append(
                BlossomCluster(
                    cx=float(cx), cy=float(cy), rx=float(rx), ry=float(ry),
                    t_start=ts, t_end=ts + 1.55, density=dens,
                    seed=int(self.rng.integers(0, 1_000_000)),
                )
            )

    def _build_bark_points(self):
        xs, ys, cols, gids, t_arr, shade_arr = [], [], [], [], [], []
        # Map bark characters favoring directional/organic strokes
        bark_glyph_ids = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11], dtype=np.int32)

        for b in self.branches:
            dx = b.p1[0] - b.p0[0]
            dy = b.p1[1] - b.p0[1]
            seg_len = math.hypot(dx, dy)
            if seg_len < 1e-3:
                continue
            # Normal pointing left-up (toward moon light!)
            nx, ny = -dy / seg_len, dx / seg_len
            if nx > 0.35:
                nx, ny = -nx, -ny
            n_along = max(4, int(seg_len / 5.5))
            for i in range(n_along):
                u = i / max(1, n_along - 1)
                cx = lerp(b.p0[0], b.p1[0], u)
                cy = lerp(b.p0[1], b.p1[1], u)
                rad = lerp(b.r0, b.r1, u)
                n_across = max(2, int(rad * 0.78))
                t_pt = lerp(b.t_start, b.t_end, u)

                for _ in range(n_across):
                    off = self.rng.uniform(-1.0, 1.0)
                    jitter_l = self.rng.uniform(-2.2, 2.2)
                    px = cx + nx * (off * rad) + (dx / seg_len) * jitter_l
                    py = cy + ny * (off * rad) + (dy / seg_len) * jitter_l
                    if py > WATERLINE_Y + 18:
                        continue

                    # Directional shading: moon sits top-left, so off > 0 catches cyan rim
                    light = clamp(0.45 + 0.55 * off + self.rng.uniform(-0.18, 0.18))
                    # Slight edge glow
                    edge = abs(off)
                    if light > 0.72:
                        col = lerp_arr(COL_EMERALD, COL_CYAN_MINT, (light - 0.72) / 0.28)
                    elif light > 0.32:
                        col = lerp_arr(COL_DEEP_TEAL, COL_EMERALD, (light - 0.32) / 0.40)
                    else:
                        col = COL_DEEP_TEAL * (0.65 + 0.35 * edge)

                    xs.append(px)
                    ys.append(py)
                    cols.append(col)
                    gid_choice = bark_glyph_ids[min(len(bark_glyph_ids) - 1, int(light * len(bark_glyph_ids)))]
                    if self.rng.random() < 0.25:
                        gid_choice = int(self.rng.choice([10, 11, 2, 1]))
                    gids.append(gid_choice)
                    t_arr.append(t_pt)
                    shade_arr.append(0.55 + 0.45 * light)

        self.bark_x = np.array(xs, dtype=np.float32)
        self.bark_y = np.array(ys, dtype=np.float32)
        self.bark_col = np.array(cols, dtype=np.float32)
        self.bark_gid = np.array(gids, dtype=np.int32)
        self.bark_t = np.array(t_arr, dtype=np.float32)
        self.bark_a = np.array(shade_arr, dtype=np.float32)

    def _build_blossom_points(self):
        xs, ys, cols, gids, t_arr, a_arr, phase_arr = [], [], [], [], [], [], []
        for cl in self.clusters:
            lrng = np.random.default_rng(cl.seed)
            for _ in range(cl.density):
                ang = lrng.uniform(0.0, 2.0 * math.pi)
                r = math.sqrt(lrng.uniform(0.0, 1.0)) ** 0.85
                px = cl.cx + math.cos(ang) * cl.rx * r + lrng.normal(0.0, 3.0)
                py = cl.cy + math.sin(ang) * cl.ry * r + lrng.normal(0.0, 2.5)
                if py < 65 or py > WATERLINE_Y - 12 or px < 35 or px > WIDTH - 35:
                    continue

                # Inner core is deep crimson/hot pink; outer top-left catches sakura/pale pink
                core = 1.0 - r
                moon_bias = clamp((0.55 - (px - MOON_INIT_X) / 900.0) + (0.35 - (py - MOON_INIT_Y) / 700.0))
                val = clamp(0.18 + 0.65 * r + 0.32 * moon_bias + lrng.uniform(-0.18, 0.22))
                if val < 0.30:
                    col = lerp_arr(COL_CRIMSON, COL_HOT_PINK, val / 0.30)
                elif val < 0.62:
                    col = lerp_arr(COL_HOT_PINK, COL_SAKURA_ROSE, (val - 0.30) / 0.32)
                else:
                    col = lerp_arr(COL_SAKURA_ROSE, COL_PALE_PINK, (val - 0.62) / 0.38)

                ts = cl.t_start + r * (cl.t_end - cl.t_start) * 0.72 + lrng.uniform(0.0, 0.32)
                gid = int(lrng.choice([0, 1, 2, 4, 5, 6, 7, 8]))
                if val > 0.78:
                    gid = int(lrng.choice([6, 7, 8, 9]))

                xs.append(px)
                ys.append(py)
                cols.append(col)
                gids.append(gid)
                t_arr.append(ts)
                a_arr.append(0.58 + 0.42 * (1.0 - 0.35 * core))
                phase_arr.append(lrng.uniform(0.0, 2.0 * math.pi))

        self.blos_x = np.array(xs, dtype=np.float32)
        self.blos_y = np.array(ys, dtype=np.float32)
        self.blos_col = np.array(cols, dtype=np.float32)
        self.blos_gid = np.array(gids, dtype=np.int32)
        self.blos_t = np.array(t_arr, dtype=np.float32)
        self.blos_a = np.array(a_arr, dtype=np.float32)
        self.blos_phase = np.array(phase_arr, dtype=np.float32)

    def _build_moon_points(self):
        """Unit-circle normalized cratered moon points so we can morph it cleanly into 'O'."""
        craters = [
            (-0.30, -0.18, 0.28, 0.26),
            (0.26, -0.32, 0.22, 0.20),
            (0.18, 0.20, 0.34, 0.24),
            (-0.18, 0.40, 0.18, 0.18),
            (-0.48, 0.16, 0.16, 0.16),
            (0.46, -0.04, 0.16, 0.16),
            (-0.04, -0.06, 0.13, 0.13),
        ]
        ux, uy, cols, gids, als = [], [], [], [], []
        # Fine grid inside unit circle for authentic stippled moon texture
        step = 0.068
        ys = np.arange(-1.0, 1.0 + step, step)
        xs = np.arange(-1.0, 1.0 + step, step)
        for gy in ys:
            for gx in xs:
                jx = gx + self.rng.uniform(-0.018, 0.018)
                jy = gy + self.rng.uniform(-0.018, 0.018)
                d = math.hypot(jx, jy)
                if d > 1.0:
                    continue
                # Limb darkening + crater attenuation
                limb = math.sqrt(max(0.0, 1.0 - d * d))
                bright = 0.58 + 0.46 * limb
                for cx, cy, cr, depth in craters:
                    cd = math.hypot(jx - cx, jy - cy)
                    if cd < cr:
                        rim = smoothstep(cr * 0.72, cr, cd)
                        bright -= depth * (1.0 - rim * 0.85)
                bright = clamp(bright + self.rng.uniform(-0.08, 0.08), 0.14, 1.0)
                if bright < 0.42:
                    col = lerp_arr(COL_ICE_BLUE, COL_SILVER, bright / 0.42)
                else:
                    col = lerp_arr(COL_SILVER, COL_WHITE, (bright - 0.42) / 0.58)

                gid = min(GLYPH_COUNT - 3, max(0, int(bright * 9.5)))
                ux.append(jx)
                uy.append(jy)
                cols.append(col)
                gids.append(gid)
                als.append(0.38 + 0.62 * bright)

        self.moon_ux = np.array(ux, dtype=np.float32)
        self.moon_uy = np.array(uy, dtype=np.float32)
        self.moon_col = np.array(cols, dtype=np.float32)
        self.moon_gid = np.array(gids, dtype=np.int32)
        self.moon_a = np.array(als, dtype=np.float32)

    def _build_hills_points(self):
        xs, ys, cols, gids, als = [], [], [], [], []
        for gx in range(0, WIDTH, 11):
            # Faint distant rolling hills on left and right edges
            left_h = 128.0 * math.exp(-((gx - 90.0) / 215.0) ** 2) + 52.0 * math.exp(-((gx - 260.0) / 160.0) ** 2)
            right_h = 148.0 * math.exp(-((gx - (WIDTH - 75.0)) / 225.0) ** 2) + 60.0 * math.exp(-((gx - (WIDTH - 280.0)) / 150.0) ** 2)
            ridge = max(left_h, right_h)
            if ridge < 14.0:
                continue
            top_y = WATERLINE_Y - ridge
            for gy in range(int(top_y), int(WATERLINE_Y), 12):
                frac = (gy - top_y) / max(ridge, 1.0)
                if self.rng.random() > (0.72 - 0.35 * frac):
                    continue
                col = lerp_arr(COL_HILL_EDGE, COL_HILL_TEAL, frac)
                xs.append(gx + self.rng.uniform(-3, 3))
                ys.append(gy + self.rng.uniform(-3, 3))
                cols.append(col)
                gids.append(int(self.rng.choice([0, 1, 2, 3])))
                als.append(0.58 * (1.0 - 0.35 * frac))

        self.hill_x = np.array(xs, dtype=np.float32)
        self.hill_y = np.array(ys, dtype=np.float32)
        self.hill_col = np.array(cols, dtype=np.float32)
        self.hill_gid = np.array(gids, dtype=np.int32)
        self.hill_a = np.array(als, dtype=np.float32)

    def _build_ambient_petals(self):
        n = 115
        self.petal_x0 = self.rng.uniform(120.0, WIDTH - 80.0, size=n).astype(np.float32)
        self.petal_y0 = self.rng.uniform(190.0, 620.0, size=n).astype(np.float32)
        self.petal_vx = self.rng.uniform(-42.0, -8.0, size=n).astype(np.float32)
        self.petal_vy = self.rng.uniform(34.0, 82.0, size=n).astype(np.float32)
        self.petal_t0 = self.rng.uniform(3.2, 13.5, size=n).astype(np.float32)
        self.petal_sway = self.rng.uniform(18.0, 48.0, size=n).astype(np.float32)
        self.petal_freq = self.rng.uniform(1.1, 2.4, size=n).astype(np.float32)
        self.petal_phase = self.rng.uniform(0.0, 2.0 * math.pi, size=n).astype(np.float32)
        self.petal_gid = self.rng.choice([0, 1, 4, 5, 6], size=n).astype(np.int32)
        cols = []
        for _ in range(n):
            u = float(self.rng.random())
            if u < 0.35:
                cols.append(lerp_arr(COL_HOT_PINK, COL_SAKURA_ROSE, u / 0.35))
            else:
                cols.append(lerp_arr(COL_SAKURA_ROSE, COL_PALE_PINK, (u - 0.35) / 0.65))
        self.petal_col = np.array(cols, dtype=np.float32)

    def _build_birds(self):
        # 7 stylized birds flying diagonally right -> left across canopy and moon
        self.birds = []
        offsets = [
            (0.00, 0.0, 1.08),
            (0.24, -36.0, 0.96),
            (0.38, 28.0, 1.00),
            (0.62, -14.0, 0.90),
            (0.84, 46.0, 0.92),
            (1.06, -42.0, 0.85),
            (1.28, 18.0, 0.88),
        ]
        for idx, (delay, dy, scale) in enumerate(offsets):
            self.birds.append({
                "idx": idx,
                "t_enter": 6.05 + delay * 1.15,
                "duration": 4.4 + self.rng.uniform(-0.25, 0.35),
                "y_off": dy,
                "scale": scale,
                "flap_freq": self.rng.uniform(5.6, 7.2),
                "flap_phase": self.rng.uniform(0.0, 2.0 * math.pi),
            })

    def _build_end_text_points(self):
        """
        Compute the target moon-as-'O' geometry and sample stippled ASCII
        glyph particles for the serif reveal:
          Line 1: L [Moon] V E
          Line 2: M E
        """
        font = load_fonts()["serif"]
        # Measure letters to space line 1 cleanly around the circular moon
        tmp = Image.new("L", (WIDTH, 400), 0)
        d = ImageDraw.Draw(tmp)

        line1_y = 770.0
        line2_y = 1040.0

        # Moon acts as O
        self.end_moon_x = 420.0
        self.end_moon_y = line1_y + 98.0
        self.end_moon_r = 76.0

        def rasterize_char(ch: str, cx: float, top_y: float, is_pink: bool):
            img = Image.new("L", (WIDTH, HEIGHT), 0)
            draw = ImageDraw.Draw(img)
            bbox = draw.textbbox((0, 0), ch, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            ox = cx - tw / 2.0 - bbox[0]
            oy = top_y - bbox[1]
            draw.text((ox, oy), ch, fill=255, font=font)
            arr = np.asarray(img, dtype=np.float32) / 255.0

            px, py, pc, pg, pa = [], [], [], [], []
            step = 7
            for gy in range(0, HEIGHT, step):
                row = arr[gy]
                if not np.any(row > 0.18):
                    continue
                for gx in range(0, WIDTH, step):
                    val = float(row[gx])
                    if val < 0.22:
                        continue
                    # Subtle organic jitter
                    jx = gx + self.rng.uniform(-1.6, 1.6)
                    jy = gy + self.rng.uniform(-1.6, 1.6)
                    t_c = clamp(val * 0.75 + self.rng.uniform(0.0, 0.35))
                    if is_pink:
                        col = lerp_arr(COL_SAKURA_ROSE, COL_PALE_PINK, t_c)
                    else:
                        col = lerp_arr(COL_SILVER, COL_WHITE, t_c)
                    gid = int(self.rng.choice([0, 1, 2, 5, 6, 7, 8]))
                    px.append(jx)
                    py.append(jy)
                    pc.append(col)
                    pg.append(gid)
                    pa.append(0.55 + 0.45 * val)
            return px, py, pc, pg, pa

        # Extract L, V, E positions around the moon 'O'
        top_str = END_TEXT_TOP.upper()
        bot_str = END_TEXT_BOTTOM.upper()
        if top_str == "LOVE":
            chars_top = [("L", 288.0), ("V", 630.0), ("E", 792.0)]
            self.end_moon_x = 456.0
        else:
            # Generic fallback spacing for custom END_TEXT_TOP
            chars_top = []
            start_x = WIDTH / 2.0 - (len(top_str) - 1) * 85.0
            for idx, ch in enumerate(top_str):
                cx = start_x + idx * 170.0
                if ch == "O":
                    self.end_moon_x = cx
                else:
                    chars_top.append((ch, cx))

        if bot_str == "ME":
            chars_bot = [("M", 442.0), ("E", 648.0)]
        else:
            chars_bot = []
            start_x = WIDTH / 2.0 - (len(bot_str) - 1) * 95.0
            for idx, ch in enumerate(bot_str):
                chars_bot.append((ch, start_x + idx * 190.0))

        tx, ty, tc, tg, ta, tt = [], [], [], [], [], []
        for idx, (ch, cx) in enumerate(chars_top):
            px, py, pc, pg, pa = rasterize_char(ch, cx, line1_y + 18.0, is_pink=False)
            tx.extend(px); ty.extend(py); tc.extend(pc); tg.extend(pg); ta.extend(pa)
            tt.extend([17.05 + idx * 0.16] * len(px))

        for idx, (ch, cx) in enumerate(chars_bot):
            px, py, pc, pg, pa = rasterize_char(ch, cx, line2_y + 18.0, is_pink=True)
            tx.extend(px); ty.extend(py); tc.extend(pc); tg.extend(pg); ta.extend(pa)
            tt.extend([17.55 + idx * 0.18] * len(px))

        self.txt_x = np.array(tx, dtype=np.float32)
        self.txt_y = np.array(ty, dtype=np.float32)
        self.txt_col = np.array(tc, dtype=np.float32)
        self.txt_gid = np.array(tg, dtype=np.int32)
        self.txt_a = np.array(ta, dtype=np.float32)
        self.txt_t = np.array(tt, dtype=np.float32)
        self.txt_phase = self.rng.uniform(0.0, 2.0 * math.pi, size=len(tx)).astype(np.float32)


# =============================================================================
# SYNCHRONIZED DARK-MODE PYTHON IDE RENDERER
# =============================================================================
IDE_LINES: List[str] = [
    "class MoonlitBloom:",
    "    def __init__(self):",
    "        self.petal_layer = False",
    "        self.flowers = []",
    "        self.branches = []",
    "",
    "    def grow_trunk(self):",
    "        clear_canvas()",
    "        for b in self.branches:",
    "            self.bark(b)",
    "        self.reveal_trunk()",
    "",
    "    def bloom(self):",
    "        self.petal_layer = True",
    "        for i, flower in enumerate(self.flowers):",
    "            self.open_bud(flower, i + 1)",
    "",
    "    def birds(self):",
    "        if t < 6 or t > 15:",
    "            return",
    "        for i in range(6, -1, -1):",
    "            self.fly_across_moon(i)",
    "        self.draw_flock()",
    "",
    "    def falling_leaf(self):",
    "        if t < 11.85:",
    "            return",
    "        x, y = curve(1), curve(2)",
    "        angle = curve(3)",
    "        self.drift_to_water(x, y, angle)",
]

TOKEN_RE = re.compile(
    r"(#.*$)"
    r"|(\b(?:class|def|for|in|if|return|True|False|or|and|not)\b)"
    r"|(\bself\b)"
    r"|(\b\d+(?:\.\d+)?\b)"
    r"|(\b[a-zA-Z_][a-zA-Z0-9_]*(?=\s*\())"
    r"|([()\[\]{}:,=+\-*/<>])"
)

def _tokenize_python(line: str) -> List[Tuple[str, Tuple[int, int, int]]]:
    tokens: List[Tuple[str, Tuple[int, int, int]]] = []
    pos = 0
    is_def_line = line.lstrip().startswith(("def ", "class "))
    for m in TOKEN_RE.finditer(line):
        if m.start() > pos:
            tokens.append((line[pos : m.start()], IDE_TEXT))
        txt = m.group(0)
        if m.group(1):
            col = IDE_COMMENT
        elif m.group(2):
            col = IDE_KW
        elif m.group(3):
            col = IDE_SELF
        elif m.group(4):
            col = IDE_NUM
        elif m.group(5):
            col = IDE_FUNC_DEF if is_def_line else IDE_FUNC
        else:
            col = IDE_OP
        tokens.append((txt, col))
        pos = m.end()
    if pos < len(line):
        tokens.append((line[pos:], IDE_TEXT))
    return tokens


class IDERenderer:
    def __init__(self, fonts: dict, width: int = WIDTH, height: int = IDE_H):
        self.w = width
        self.h = height
        self.fonts = fonts
        self.top_h = 56
        self.status_h = 52
        self.code_h = height - self.top_h - self.status_h
        self.line_h = 34
        self.scroll_y = 0.0
        self.tokenized = [_tokenize_python(ln) for ln in IDE_LINES]

    def _active_state(self, t: float, bark_n: int, blos_n: int, bird_n: int):
        if t < 3.0:
            line = 9 if (t % 0.9) < 0.65 else 10
            method = "grow_trunk()"
            ghost = f"Count: {bark_n:,}"
        elif t < 6.0:
            line = 15 if (t % 1.0) < 0.78 else 14
            method = "bloom()"
            ghost = f"Count: {bark_n + blos_n:,}"
        elif t < 11.8:
            line = 21 if (t % 1.2) < 0.75 else 22
            method = "birds()"
            ghost = f"t: {t:.2f}  ·  7 iterations"
        else:
            line = 29
            method = "falling_leaf()"
            ghost = f"t: {t:.2f}  ·  bezier S-curve"
        max_scroll = max(0.0, len(IDE_LINES) * self.line_h - self.code_h + 48.0)
        target_scroll = clamp(line * self.line_h - self.code_h * 0.48, 0.0, max_scroll)
        return line, method, ghost, target_scroll

    def render(self, t: float, frame_idx: int, bark_n: int, blos_n: int, total_glyphs: int) -> np.ndarray:
        img = Image.new("RGB", (self.w, self.h), IDE_BG)
        draw = ImageDraw.Draw(img)

        active_line, method, ghost, target_scroll = self._active_state(t, bark_n, blos_n, 7)
        # Smooth scroll easing (fast enough to always keep active line framed)
        self.scroll_y += (target_scroll - self.scroll_y) * 0.25

        # Subtle top divider border
        draw.rectangle([0, 0, self.w, self.top_h], fill=IDE_TOP_BG)
        draw.line([(0, 0), (self.w, 0)], fill=(42, 54, 78), width=2)
        draw.line([(0, self.top_h), (self.w, self.top_h)], fill=IDE_BORDER, width=2)

        # Active tab: Python icon + moonlit_bloom.py
        tab_w = 278
        draw.rectangle([0, 0, tab_w, self.top_h], fill=IDE_TAB_ACTIVE)
        draw.rectangle([0, self.top_h - 3, tab_w, self.top_h], fill=IDE_ACCENT)
        # Minimal procedural Python logo (interlocking blue & yellow pills)
        px, py = 26, 17
        draw.rounded_rectangle([px, py, px + 14, py + 12], radius=4, fill=(55, 118, 171))
        draw.rounded_rectangle([px + 7, py + 9, px + 21, py + 21], radius=4, fill=(255, 212, 59))
        draw.ellipse([px + 3, py + 3, px + 6, py + 6], fill=(240, 244, 248))
        draw.ellipse([px + 15, py + 15, px + 18, py + 18], fill=(20, 23, 36))
        draw.text((60, 16), "moonlit_bloom.py", fill=(226, 232, 240), font=self.fonts["ide_ui_bold"])

        # Toolbar icons on right: MoonlitBloom + Play/Stop
        draw.text((self.w - 252, 16), "MoonlitBloom", fill=(148, 163, 184), font=self.fonts["ide_ui"])
        # Play triangle (green)
        draw.polygon([(self.w - 94, 18), (self.w - 94, 38), (self.w - 76, 28)], fill=(52, 211, 153))
        # Stop square (muted crimson)
        draw.rectangle([self.w - 52, 19, self.w - 34, 37], fill=(148, 60, 74))

        # Code area (clipped visually by drawing inside y = top_h..top_h+code_h)
        code_top = self.top_h
        code_bottom = self.top_h + self.code_h
        cursor_on = (int(t * 2.5) % 2) == 0

        code_img = Image.new("RGB", (self.w, self.code_h), IDE_BG)
        cd = ImageDraw.Draw(code_img)
        gutter_x = 68

        # Subtle gutter divider
        cd.line([(gutter_x - 10, 0), (gutter_x - 10, self.code_h)], fill=(25, 30, 46), width=1)

        for i, tokens in enumerate(self.tokenized):
            ly = int(18 + i * self.line_h - self.scroll_y)
            if ly < -self.line_h or ly > self.code_h:
                continue

            is_active = (i == active_line)
            if is_active:
                cd.rectangle([0, ly - 3, self.w, ly + self.line_h - 5], fill=IDE_LINE_HL)
                cd.rectangle([0, ly - 3, 4, ly + self.line_h - 5], fill=IDE_ACCENT)

            # Line number
            lnum = f"{i + 1:2d}"
            lcol = (203, 213, 225) if is_active else IDE_GUTTER
            cd.text((18, ly + 2), lnum, fill=lcol, font=self.fonts["ide_code_sm"])

            # Syntax-highlighted code
            cx = gutter_x + 12
            for txt, col in tokens:
                cd.text((cx, ly), txt, fill=col, font=self.fonts["ide_code"])
                bbox = cd.textbbox((cx, ly), txt, font=self.fonts["ide_code"])
                cx = bbox[2]

            # Blinking cursor + inline ghost telemetry on active line
            if is_active:
                if cursor_on:
                    cd.rectangle([cx + 4, ly + 2, cx + 7, ly + 24], fill=(248, 250, 252))
                gx = cx + 28
                cd.text((gx, ly + 2), f"// {ghost}", fill=IDE_GHOST, font=self.fonts["ide_code_sm"])

        img.paste(code_img, (0, code_top))

        # Status bar
        sb_y = code_bottom
        draw.rectangle([0, sb_y, self.w, self.h], fill=IDE_STATUS_BG)
        draw.line([(0, sb_y), (self.w, sb_y)], fill=IDE_BORDER, width=1)

        # Breadcrumbs
        crumbs = f"moonlit_bloom.py  >  MoonlitBloom  >  {method}"
        draw.text((22, sb_y + 15), crumbs, fill=(148, 163, 184), font=self.fonts["ide_status"])

        # Center progress bar + frame count
        bar_x = 576
        bar_y = sb_y + 22
        bar_w = 186
        bar_h = 8
        draw.rounded_rectangle([bar_x, bar_y, bar_x + bar_w, bar_y + bar_h], radius=4, fill=(30, 41, 59))
        prog = clamp(frame_idx / max(1, TOTAL_FRAMES - 1))
        fill_w = max(6, int(bar_w * prog))
        draw.rounded_rectangle([bar_x, bar_y, bar_x + fill_w, bar_y + bar_h], radius=4, fill=IDE_ACCENT)
        draw.text((bar_x + bar_w + 14, sb_y + 15), f"frame {frame_idx}/{TOTAL_FRAMES}", fill=(148, 163, 184), font=self.fonts["ide_status"])

        # Right live glyph counter
        g_txt = f"{total_glyphs:,} glyphs"
        bbox = draw.textbbox((0, 0), g_txt, font=self.fonts["ide_status"])
        gw = bbox[2] - bbox[0]
        draw.text((self.w - gw - 24, sb_y + 15), g_txt, fill=(86, 240, 216), font=self.fonts["ide_status"])

        # Convert RGB -> BGR float32
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return arr[:, :, ::-1]


# =============================================================================
# BLOOM & POST-PROCESSING
# =============================================================================
def apply_bloom(canvas: np.ndarray) -> np.ndarray:
    """Multi-pass additive Gaussian bloom optimized with downsampling."""
    # Tight crisp halo
    g1 = cv2.GaussianBlur(canvas, (0, 0), sigmaX=2.2, sigmaY=2.2)
    # Mid glow (half res)
    small = cv2.resize(canvas, (WIDTH // 2, HEIGHT // 2), interpolation=cv2.INTER_LINEAR)
    g2_s = cv2.GaussianBlur(small, (0, 0), sigmaX=5.5, sigmaY=5.5)
    g2 = cv2.resize(g2_s, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    # Soft wide atmospheric aura (quarter res)
    tiny = cv2.resize(canvas, (WIDTH // 4, HEIGHT // 4), interpolation=cv2.INTER_LINEAR)
    g3_t = cv2.GaussianBlur(tiny, (0, 0), sigmaX=11.0, sigmaY=11.0)
    g3 = cv2.resize(g3_t, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)

    out = canvas * 1.08 + g1 * 0.58 + g2 * 0.44 + g3 * 0.34
    # Gentle filmic highlight rolloff
    out = out / (1.0 + out * 0.16)
    return np.clip(out, 0.0, 1.0)


# =============================================================================
# FRAME RENDERING
# =============================================================================
class MoonlitBloomRenderer:
    def __init__(self):
        self.fonts = load_fonts()
        self.atlas = GlyphAtlas(self.fonts["glyph"], 12, 14, GLYPH_CHARS)
        self.atlas_sm = GlyphAtlas(self.fonts["glyph_sm"], 10, 12, GLYPH_CHARS)
        self.atlas_lg = GlyphAtlas(self.fonts["glyph_lg"], 16, 18, GLYPH_CHARS)
        self.scene = SceneData(SEED)
        self.ide = IDERenderer(self.fonts, WIDTH, IDE_H)

        # Precompute falling hero leaf Bezier path
        self.leaf_p0 = (548.0, 495.0)
        self.leaf_p1 = (785.0, 740.0)
        self.leaf_p2 = (145.0, 1135.0)
        self.leaf_p3 = (375.0, 1445.0)  # lands gently on water near moon reflection

        # Precompute water mesh coordinates
        wx = np.arange(12, WIDTH - 8, 18, dtype=np.float32)
        wy = np.arange(WATERLINE_Y + 8, HEIGHT + 320, 16, dtype=np.float32)
        mgx, mgy = np.meshgrid(wx, wy)
        self.water_bx = mgx.ravel()
        self.water_by = mgy.ravel()
        self.water_rand = np.random.default_rng(SEED + 99).uniform(0, 1, size=len(self.water_bx)).astype(np.float32)

    def _compute_camera_and_ide(self, t: float) -> Tuple[float, float, float]:
        """Returns (camera_y_offset, ide_alpha, ide_slide_px)."""
        if t < 11.8:
            return 0.0, 1.0, 0.0
        # IDE fades & slides down cleanly between 11.8s and 12.6s
        u_ide = ease_in_out_cubic((t - 11.8) / 0.85)
        ide_alpha = 1.0 - u_ide
        ide_slide = u_ide * (IDE_H + 30.0)

        # Camera pans down smoothly to follow the falling leaf over the water
        u_pan = ease_in_out_cubic((t - 11.95) / 3.05)
        cam_y = u_pan * 290.0
        return cam_y, ide_alpha, ide_slide

    def _draw_moon(
        self,
        canvas: np.ndarray,
        t: float,
        cam_y: float,
    ) -> Tuple[int, float, float, float, float]:
        # Fade in during Phase 2 (2.4s -> 4.2s)
        fade_in = ease_in_out_cubic((t - 2.4) / 1.8)
        if fade_in <= 0.01:
            return 0, MOON_INIT_X, MOON_INIT_Y, MOON_INIT_R, 0.0

        # Smooth transition from sky moon -> 'O' in Phase 5 (16.5s -> 17.6s)
        morph = ease_in_out_cubic((t - 16.5) / 1.15)
        mx = lerp(MOON_INIT_X, self.scene.end_moon_x, morph)
        my = lerp(MOON_INIT_Y - cam_y, self.scene.end_moon_y, morph)
        mr = lerp(MOON_INIT_R, self.scene.end_moon_r, morph)

        xs = mx + self.scene.moon_ux * mr
        ys = my + self.scene.moon_uy * mr
        twinkle = 0.94 + 0.06 * np.sin(t * 2.1 + self.scene.moon_ux * 5.0 + self.scene.moon_uy * 4.0)
        als = self.scene.moon_a * fade_in * twinkle

        # Extra crisp soft halo during typography reveal
        n = self.atlas_sm.blit_points(
            canvas, xs, ys, self.scene.moon_col, self.scene.moon_gid, als, mode="add"
        )
        return n, mx, my, mr, fade_in

    def _draw_birds(
        self,
        canvas: np.ndarray,
        t: float,
        cam_y: float,
        moon_x: float,
        moon_y: float,
        moon_r: float,
        fade_env: float,
    ) -> int:
        if t < 6.0 or t > 14.8 or fade_env <= 0.01:
            return 0

        xs, ys, cols, gids, als = [], [], [], [], []
        for b in self.scene.birds:
            u = (t - b["t_enter"]) / b["duration"]
            if u < 0.0 or u > 1.0:
                continue
            # Diagonal path right -> left across canopy & moon face
            bx = lerp(WIDTH + 90.0, -90.0, u)
            by = lerp(355.0, 195.0, u) + b["y_off"] + math.sin(u * math.pi * 2.0 + b["idx"]) * 12.0 - cam_y
            sc = b["scale"]
            flap = math.sin(t * b["flap_freq"] + b["flap_phase"])
            wing_y = flap * 16.0 * sc

            # Check if over the bright moon disk -> create crisp silhouette contrast!
            over_moon = math.hypot(bx - moon_x, by - moon_y) < (moon_r * 1.04)

            # Build stylized bird wings using crisp ASCII glyphs
            for wing_dir in (-1.0, 1.0):
                for s in range(6):
                    frac = s / 5.0
                    px = bx + wing_dir * (frac * 26.0 * sc)
                    # Curved gull wing arc
                    arch = -math.sin(frac * math.pi * 0.92) * (10.0 * sc) + wing_y * (frac ** 1.15)
                    py = by + arch
                    xs.append(px)
                    ys.append(py)
                    if over_moon:
                        cols.append(np.array([0.04, 0.04, 0.05], dtype=np.float32))
                        als.append(0.95 * fade_env)
                    else:
                        cols.append(lerp_arr(COL_SILVER, COL_WHITE, 1.0 - frac * 0.35))
                        als.append((0.78 + 0.22 * (1.0 - frac)) * fade_env)
                    gid = 10 if wing_dir > 0 else 11
                    if s < 2:
                        gid = 8 if not over_moon else 9
                    gids.append(gid)
            # Tiny body core
            xs.append(bx)
            ys.append(by + 2.0 * sc)
            cols.append(np.array([0.04, 0.04, 0.05], dtype=np.float32) if over_moon else COL_WHITE)
            gids.append(6)
            als.append(0.96 * fade_env)

        if not xs:
            return 0
        # Draw silhouette birds over moon with alpha-over, bright birds with add
        xs_a = np.array(xs, dtype=np.float32)
        ys_a = np.array(ys, dtype=np.float32)
        co_a = np.array(cols, dtype=np.float32)
        gi_a = np.array(gids, dtype=np.int32)
        al_a = np.array(als, dtype=np.float32)
        dark_mask = co_a[:, 0] < 0.1
        n = 0
        if np.any(dark_mask):
            n += self.atlas.blit_points(canvas, xs_a[dark_mask], ys_a[dark_mask], co_a[dark_mask], gi_a[dark_mask], al_a[dark_mask], mode="over")
        bright_mask = ~dark_mask
        if np.any(bright_mask):
            n += self.atlas.blit_points(canvas, xs_a[bright_mask], ys_a[bright_mask], co_a[bright_mask], gi_a[bright_mask], al_a[bright_mask], mode="add")
        return n

    def _draw_water_and_reflections(
        self,
        canvas: np.ndarray,
        t: float,
        cam_y: float,
        fade_env: float,
        moon_fade: float,
        bark_vis_mask: np.ndarray,
        blos_vis_mask: np.ndarray,
        sway_x: float,
    ) -> int:
        if fade_env <= 0.01:
            return 0
        total = 0
        wl = WATERLINE_Y - cam_y

        # 1. Horizon line shimmer glyphs
        if 0 <= wl < HEIGHT:
            hx = np.arange(16, WIDTH - 16, 16, dtype=np.float32)
            hy = np.full_like(hx, wl)
            hw = 0.5 + 0.5 * np.sin(hx * 0.04 + t * 2.2)
            hc = np.outer(hw, COL_CYAN_MINT * 0.35) + np.outer(1.0 - hw, COL_WATER_LIGHT * 0.45)
            hg = np.where(hw > 0.55, 3, 2).astype(np.int32)
            ha = (0.28 + 0.25 * hw) * fade_env
            total += self.atlas_sm.blit_points(canvas, hx, hy, hc, hg, ha, mode="add")

        # 2. Rippled dark teal mesh water surface
        by_screen = self.water_by - cam_y
        vis = (by_screen > wl + 4.0) & (by_screen < HEIGHT - 6.0)
        if np.any(vis):
            wx = self.water_bx[vis]
            wy = by_screen[vis]
            wr = self.water_rand[vis]
            depth = clamp_arr = np.clip((wy - wl) / 680.0, 0.0, 1.0)
            wave = np.sin(wy * 0.14 - t * 3.1 + wx * 0.022) * 0.5 + 0.5
            wave2 = np.cos(wy * 0.08 + t * 2.0 - wx * 0.018) * 0.5 + 0.5
            energy = wave * 0.65 + wave2 * 0.35
            wx_d = wx + np.sin(wy * 0.11 + t * 2.4) * (4.0 + depth * 9.0)

            # Moon reflection column on the left side of the water!
            moon_dist = np.abs(wx_d - MOON_INIT_X)
            moon_width = 86.0 + depth * 125.0
            m_refl = np.exp(-(moon_dist / moon_width) ** 2) * moon_fade * (0.42 + 0.58 * wave) * (1.0 - depth * 0.28)
            wx_d = wx_d + (wr - 0.5) * 14.0

            # Base water mesh color + moon shimmer
            c_base = COL_WATER_MID[None, :] * (0.75 + 0.55 * energy[:, None]) + COL_WATER_LIGHT[None, :] * (0.35 * (wave[:, None] ** 2))
            c_col = c_base + m_refl[:, None] * (COL_SILVER[None, :] * 0.75 + COL_WHITE[None, :] * 0.25)
            a_arr = (0.34 + 0.34 * energy * (1.0 - 0.28 * depth) + 0.72 * m_refl) * fade_env
            g_arr = np.where(m_refl > 0.32, 4, np.where(energy > 0.58, 3, np.where(wr > 0.45, 2, 0))).astype(np.int32)
            total += self.atlas_sm.blit_points(canvas, wx_d, wy, c_col, g_arr, a_arr, mode="add")

        # 3. Shimmering reflected tree trunk (sampled subset for crisp wave feel)
        if np.any(bark_vis_mask):
            idx = np.flatnonzero(bark_vis_mask)[::2]
            rx = self.scene.bark_x[idx]
            ry_world = self.scene.bark_y[idx]
            ry = WATERLINE_Y + (WATERLINE_Y - ry_world) * 0.72 - cam_y
            vis_r = (ry > wl + 6.0) & (ry < HEIGHT - 8.0)
            if np.any(vis_r):
                rx = rx[vis_r]
                ry = ry[vis_r]
                dist_f = np.clip((ry - wl) / 480.0, 0.0, 1.0)
                rx = rx + np.sin(ry * 0.16 + t * 3.4) * (5.0 + dist_f * 16.0)
                rc = self.scene.bark_col[idx[vis_r]] * 0.68
                ra = self.scene.bark_a[idx[vis_r]] * (0.58 * (1.0 - dist_f * 0.58)) * fade_env
                rg = np.full(len(rx), 3, dtype=np.int32)
                total += self.atlas_sm.blit_points(canvas, rx, ry, rc, rg, ra, mode="add")

        # 4. Shimmering reflected blossoms
        if np.any(blos_vis_mask):
            idx = np.flatnonzero(blos_vis_mask)[::3]
            rx = self.scene.blos_x[idx] + sway_x
            ry_world = self.scene.blos_y[idx]
            ry = WATERLINE_Y + (WATERLINE_Y - ry_world) * 0.68 - cam_y
            vis_r = (ry > wl + 6.0) & (ry < HEIGHT - 8.0)
            if np.any(vis_r):
                rx = rx[vis_r]
                ry = ry[vis_r]
                dist_f = np.clip((ry - wl) / 500.0, 0.0, 1.0)
                rx = rx + np.sin(ry * 0.15 - t * 2.9 + rx * 0.02) * (6.0 + dist_f * 18.0)
                rc = self.scene.blos_col[idx[vis_r]] * 0.72
                ra = self.scene.blos_a[idx[vis_r]] * (0.52 * (1.0 - dist_f * 0.58)) * fade_env
                rg = np.full(len(rx), 2, dtype=np.int32)
                total += self.atlas_sm.blit_points(canvas, rx, ry, rc, rg, ra, mode="add")

        return total

    def _draw_ambient_petals(self, canvas: np.ndarray, t: float, cam_y: float, fade_env: float) -> int:
        if t < 3.2 or fade_env <= 0.01:
            return 0
        dt = t - self.scene.petal_t0
        vis = (dt > 0.0) & (dt < 12.5)
        if not np.any(vis):
            return 0
        d = dt[vis]
        px = self.scene.petal_x0[vis] + self.scene.petal_vx[vis] * d + np.sin(t * self.scene.petal_freq[vis] + self.scene.petal_phase[vis]) * self.scene.petal_sway[vis]
        py = self.scene.petal_y0[vis] + self.scene.petal_vy[vis] * d - cam_y
        inb = (py > 10.0) & (py < HEIGHT - 10.0) & (px > 10.0) & (px < WIDTH - 10.0)
        if not np.any(inb):
            return 0
        px, py = px[inb], py[inb]
        pc = self.scene.petal_col[vis][inb]
        pg = self.scene.petal_gid[vis][inb]
        pa = np.clip(np.minimum(d[inb] / 0.5, (12.5 - d[inb]) / 1.5), 0.0, 1.0) * 0.82 * fade_env
        return self.atlas_sm.blit_points(canvas, px, py, pc, pg, pa, mode="add")

    def _draw_hero_leaf_and_ripples(self, canvas: np.ndarray, t: float, cam_y: float, fade_env: float) -> int:
        if t < 11.85 or fade_env <= 0.01:
            return 0
        total = 0
        land_t = 15.0

        # Falling hero leaf glides along smooth cubic Bezier S-curve (11.85s -> 15.0s)
        u = clamp((t - 11.85) / (land_t - 11.85))
        u_eased = ease_in_out_cubic(u)
        lx, ly_w = cubic_bezier(self.leaf_p0, self.leaf_p1, self.leaf_p2, self.leaf_p3, u_eased)
        dx, dy = cubic_bezier_deriv(self.leaf_p0, self.leaf_p1, self.leaf_p2, self.leaf_p3, u_eased)
        ly = ly_w - cam_y

        # Smooth pitching & gentle flutter rotation
        if t < land_t:
            angle = math.atan2(dy, dx) * 0.35 + math.sin(t * 3.8) * 0.52
            scale = lerp(1.0, 1.25, math.sin(u * math.pi * 0.8))
        else:
            angle = 0.08 + math.sin(t * 1.6) * 0.05
            ly += math.sin(t * 2.2) * 2.2
            scale = 1.15

        # Draw luminous leaf using layered pink/white ASCII glyphs
        ca, sa = math.cos(angle), math.sin(angle)
        lxs, lys, lcs, lgs, las = [], [], [], [], []
        for s in range(-4, 5):
            along = s * 7.5 * scale
            width_env = math.cos((s / 4.8) * math.pi * 0.5)
            max_w = max(0, int(round(width_env * 2.2)))
            for w in range(-max_w, max_w + 1):
                across = w * 6.2 * scale
                px = lx + along * ca - across * sa
                py = ly + along * sa + across * ca
                dist_core = abs(w) / max(1.0, max_w + 0.5)
                col = lerp_arr(COL_WHITE, COL_SAKURA_ROSE, clamp(dist_core * 0.72 + abs(s) / 6.0 * 0.28))
                if dist_core > 0.65:
                    col = lerp_arr(col, COL_HOT_PINK, 0.35)
                lxs.append(px)
                lys.append(py)
                lcs.append(col)
                lgs.append(6 if dist_core < 0.45 else 5)
                las.append((0.72 + 0.28 * (1.0 - dist_core)) * fade_env)
        total += self.atlas_lg.blit_points(
            canvas,
            np.array(lxs, dtype=np.float32),
            np.array(lys, dtype=np.float32),
            np.array(lcs, dtype=np.float32),
            np.array(lgs, dtype=np.int32),
            np.array(las, dtype=np.float32),
            mode="add",
        )

        # Crisp concentric glowing cyan-white ripple rings after landing (~15.0s)
        if t >= land_t:
            cx = self.leaf_p3[0]
            cy = self.leaf_p3[1] - cam_y
            rxs, rys, rcs, rgs, ras = [], [], [], [], []
            for ring_i in range(4):
                rt = (t - land_t) - ring_i * 0.28
                if rt <= 0.0 or rt > 2.2:
                    continue
                ru = ease_out_cubic(rt / 2.2)
                rx_rad = 18.0 + ru * 340.0
                ry_rad = 7.0 + ru * 110.0  # perspective ellipse on water
                alpha = (1.0 - ru) * 1.05 * fade_env
                n_pts = int(58 + ru * 110)
                col = lerp_arr(COL_RIPPLE_CYAN, COL_WHITE, 0.52 * (1.0 - ru))
                for k in range(n_pts):
                    ang = (k / n_pts) * 2.0 * math.pi
                    rxs.append(cx + math.cos(ang) * rx_rad)
                    rys.append(cy + math.sin(ang) * ry_rad)
                    rcs.append(col)
                    rgs.append(0 if (k % 3 == 0) else (2 if (k % 2 == 0) else 1))
                    ras.append(alpha * (0.75 + 0.25 * math.sin(ang * 4.0 + t * 5.0)))
            if rxs:
                total += self.atlas_sm.blit_points(
                    canvas,
                    np.array(rxs, dtype=np.float32),
                    np.array(rys, dtype=np.float32),
                    np.array(rcs, dtype=np.float32),
                    np.array(rgs, dtype=np.int32),
                    np.array(ras, dtype=np.float32),
                    mode="add",
                )
        return total

    def _draw_end_typography(self, canvas: np.ndarray, t: float) -> int:
        if t < 16.95:
            return 0
        prog = np.clip((t - self.scene.txt_t) / 0.72, 0.0, 1.0)
        vis = prog > 0.01
        if not np.any(vis):
            return 0
        p = prog[vis]
        # Ambient shimmering sparkle after materialization
        shimmer = 0.86 + 0.14 * np.sin(t * 3.8 + self.scene.txt_phase[vis])
        al = self.scene.txt_a[vis] * (p * p * (3.0 - 2.0 * p)) * shimmer
        return self.atlas_sm.blit_points(
            canvas,
            self.scene.txt_x[vis],
            self.scene.txt_y[vis],
            self.scene.txt_col[vis],
            self.scene.txt_gid[vis],
            al,
            mode="add",
        )

    def render_frame(self, frame_idx: int) -> np.ndarray:
        t = frame_idx / FPS
        canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)

        cam_y, ide_alpha, ide_slide = self._compute_camera_and_ide(t)

        # Fade out landscape elements cleanly at start of Phase 5 (16.5s -> 17.5s)
        scene_fade = 1.0 - ease_in_out_cubic((t - 16.45) / 1.05)

        # Distant dark teal hills
        total_glyphs = 0
        if scene_fade > 0.01:
            hy = self.scene.hill_y - cam_y
            vis_h = (hy > 0) & (hy < HEIGHT)
            if np.any(vis_h):
                total_glyphs += self.atlas_sm.blit_points(
                    canvas, self.scene.hill_x[vis_h], hy[vis_h],
                    self.scene.hill_col[vis_h], self.scene.hill_gid[vis_h],
                    self.scene.hill_a[vis_h] * scene_fade, mode="add",
                )

        # Moon (smoothly morphs into 'O' in Phase 5)
        n_moon, mx, my, mr, moon_fade = self._draw_moon(canvas, t, cam_y)
        total_glyphs += n_moon

        # Tree bark (Phase 1: 0.0s -> 3.0s)
        bark_vis = self.scene.bark_t <= t
        bark_count = int(np.sum(bark_vis))
        if scene_fade > 0.01 and bark_count > 0:
            bt = np.clip((t - self.scene.bark_t[bark_vis]) / 0.28, 0.0, 1.0)
            by = self.scene.bark_y[bark_vis] - cam_y
            total_glyphs += self.atlas.blit_points(
                canvas, self.scene.bark_x[bark_vis], by,
                self.scene.bark_col[bark_vis], self.scene.bark_gid[bark_vis],
                self.scene.bark_a[bark_vis] * bt * scene_fade, mode="add",
            )

        # Cherry blossoms (Phase 2: 2.5s -> 6.5s, gentle breeze sway)
        sway_x = math.sin(t * 1.15) * 4.5 if t > 3.5 else 0.0
        blos_vis = self.scene.blos_t <= t
        blos_count = int(np.sum(blos_vis))
        if scene_fade > 0.01 and blos_count > 0:
            pt = np.clip((t - self.scene.blos_t[blos_vis]) / 0.45, 0.0, 1.0)
            bx = self.scene.blos_x[blos_vis] + sway_x + np.sin(t * 1.8 + self.scene.blos_phase[blos_vis]) * 1.6
            by = self.scene.blos_y[blos_vis] - cam_y
            total_glyphs += self.atlas_sm.blit_points(
                canvas, bx, by,
                self.scene.blos_col[blos_vis], self.scene.blos_gid[blos_vis],
                self.scene.blos_a[blos_vis] * pt * scene_fade, mode="add",
            )

        # Water surface, moon shimmer & tree/blossom reflections
        total_glyphs += self._draw_water_and_reflections(
            canvas, t, cam_y, scene_fade, moon_fade, bark_vis, blos_vis, sway_x
        )

        # Ambient falling sakura petals
        total_glyphs += self._draw_ambient_petals(canvas, t, cam_y, scene_fade)

        # Flock of 7 birds flying across canopy & moon face
        total_glyphs += self._draw_birds(canvas, t, cam_y, mx, my, mr, scene_fade)

        # Hero luminous falling leaf & concentric water ripples
        total_glyphs += self._draw_hero_leaf_and_ripples(canvas, t, cam_y, scene_fade)

        # Final typography reveal around the moon
        total_glyphs += self._draw_end_typography(canvas, t)

        # Apply multi-pass additive Gaussian bloom
        out = apply_bloom(canvas)

        # Overlay synchronized dark-mode Python IDE panel (fades/slides out at 11.8s)
        if ide_alpha > 0.01:
            ide_img = self.ide.render(t, frame_idx + 1, bark_count, blos_count, total_glyphs)
            y0 = int(ART_SPLIT_H + ide_slide)
            if y0 < HEIGHT:
                avail_h = min(IDE_H, HEIGHT - y0)
                if avail_h > 0:
                    region = out[y0 : y0 + avail_h]
                    panel = ide_img[:avail_h]
                    out[y0 : y0 + avail_h] = region * (1.0 - ide_alpha) + panel * ide_alpha

        return np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8)


# =============================================================================
# MAIN EXPORT PIPELINE
# =============================================================================
def main():
    t0 = time.perf_counter()
    print(f"Initializing MoonlitBloom ({WIDTH}x{HEIGHT} @ {FPS} FPS, {DURATION:.1f}s = {TOTAL_FRAMES} frames)...")
    renderer = MoonlitBloomRenderer()

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, float(FPS), (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {OUTPUT_PATH}")

    try:
        for idx in range(TOTAL_FRAMES):
            frame = renderer.render_frame(idx)
            writer.write(frame)

            if PREVIEW_MODE:
                preview = cv2.resize(frame, (WIDTH // 2, HEIGHT // 2))
                cv2.imshow("MoonlitBloom Preview", preview)
                if cv2.waitKey(1) & 0xFF == 27:
                    print("Preview cancelled by user.")
                    break

            if (idx + 1) % 30 == 0 or idx == 0 or idx == TOTAL_FRAMES - 1:
                elapsed = time.perf_counter() - t0
                fps_rate = (idx + 1) / max(elapsed, 1e-6)
                pct = 100.0 * (idx + 1) / TOTAL_FRAMES
                print(f"[{pct:5.1f}%] Frame {idx + 1:3d}/{TOTAL_FRAMES}  |  t={idx / FPS:5.2f}s  |  {fps_rate:4.1f} fps render")
    finally:
        writer.release()
        if PREVIEW_MODE:
            cv2.destroyAllWindows()

    size_mb = os.path.getsize(OUTPUT_PATH) / (1024 * 1024) if os.path.exists(OUTPUT_PATH) else 0.0
    print(f"Done! Exported {OUTPUT_PATH} ({size_mb:.2f} MB) in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
