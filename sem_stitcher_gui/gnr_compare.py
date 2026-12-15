#!/usr/bin/env python3
"""
Find NEW thin bright lines (graphene nanoribbons) by comparing a map taken AFTER growth with one taken BEFORE.

Both maps are stitched first with stitch_sem.py; this script reads their output folders
(map_info.json, tile_positions.csv, tile_gains.csv, contrast.txt).

1. Common frame   : both maps know where marker AA is -> predicted position of every before-picture inside every
                    after-picture (the two maps may have different pixel sizes and stage offsets).
2. Fine alignment : phase correlation of every overlapping (after, before) picture pair; a robust least-squares
                    solve of one correction per picture and map fills pairs without structure (empty substrate).
3. Detection      : per after-picture at full resolution. An oriented line filter (thin and elongated, 12
                    directions) on the after picture and on the aligned before content. NEW = after response minus
                    the (locally maximised) before response, in noise units, at bright *ridges* (step edges such
                    as flake borders are rejected). Elongated connected pieces -> candidates; two parallel
                    candidates close together -> "pair" (typical GNR look).
4. Output (--out) : candidates.csv, crops/NNNN.png (before | after | marked), before_aligned.tif (pixel-aligned
                    to the after mosaic.tif, for blinking in the GUI), alignment.csv, compare_info.json

Usage
  python gnr_compare.py --before RESULT_BEFORE --after RESULT_AFTER --out RESULT_COMPARE
  python gnr_compare.py ... --reuse-alignment            # only re-run detection / rendering
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stitch_sem as ss  # noqa: E402  (render / TIFF writing / labels are shared with the stitcher)

_T = [time.time()]


def tick(label):
    now = time.time()
    print(f"  [{label}: {now - _T[0]:.0f} s]", flush=True)
    _T[0] = now


# ------------------------------------------------------------------------------------------------ maps
class LRU(OrderedDict):
    """Small thread-safe least-recently-used cache (pictures are reused by neighbouring pictures)."""

    def __init__(self, n, fn):
        super().__init__()
        self.n, self.fn = n, fn
        import threading
        self.lock = threading.Lock()
        self.busy = {}          # key -> [event, value]: being computed by another thread

    def get_(self, k):
        import threading
        with self.lock:
            if k in self:
                self.move_to_end(k)
                return self[k]
            job = self.busy.get(k)
            mine = job is None
            if mine:
                job = self.busy[k] = [threading.Event(), None]
        if not mine:            # another thread computes it right now: wait for its result instead of computing it twice
            job[0].wait()
            if job[1] is not None:
                return job[1][0]
            return self.get_(k)     # that computation failed: try again here (raises the error here)
        try:
            v = self.fn(k)
            job[1] = (v,)
        finally:
            with self.lock:
                if job[1] is not None:
                    self[k] = v
                    while len(self) > self.n:
                        self.popitem(last=False)
                del self.busy[k]
            job[0].set()
        return v


class Map:
    """One stitched map: picture positions in chip coordinates (um, marker AA = 0, 0) and brightness model."""

    def __init__(self, out, name):
        self.out, self.name = Path(out), name
        f = self.out / "map_info.json"
        if not f.exists():
            sys.exit(f"{name}: {f} not found - stitch this map first (with the current stitch_sem.py).")
        info = json.loads(f.read_text())
        self.info = info
        if info.get("origin_um") is None:
            sys.exit(f"{name}: no markers were recognised in this map, so it cannot be put into chip coordinates.")
        self.pix, self.W, self.H = info["pixel_um"], info["width"], info["height"]
        self.affine = np.array(info["picture_affine"], np.float64) if info.get("picture_affine") else None
        self.rows, self.cols = info["rows"], info["cols"]
        self.paths = [Path(info["folder"]) / n for n in info["files"]]
        missing = [p for p in self.paths[:3] if not p.exists()]
        if missing:
            sys.exit(f"{name}: picture {missing[0]} not found (folder moved?)")
        rows = list(csv.DictReader(open(self.out / "tile_positions.csv")))
        self.P = np.array([[float(r["x_um"]), float(r["y_um"])] for r in rows]) / self.pix   # frame px
        self.O = np.array(info["origin_um"]) / self.pix
        self.N = len(self.P)
        self.gains = None
        g = self.out / "tile_gains.csv"
        if info.get("equalize", True) and g.exists():
            r = list(csv.DictReader(open(g)))
            if len(r) == self.N:
                self.gains = np.array([[float(x["gain"]), float(x["offset"]), float(x["grad_x"]), float(x["grad_y"])] for x in r],
                                      np.float32)
        self.contrast = (0.0, 1.0)
        c = self.out / "contrast.txt"
        if info.get("contrast", True) and c.exists():
            self.contrast = tuple(map(float, c.read_text().split()))
        self.flat = None
        if info.get("flatfield") and (self.out / "flatfield.npy").exists():
            self.flat = cv2.resize(np.load(self.out / "flatfield.npy"), (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        xs = ((np.arange(self.W) + 0.5) / self.W - 0.5).astype(np.float32)
        ys = ((np.arange(self.H) + 0.5) / self.H - 0.5).astype(np.float32)
        self._xs, self._ys = xs[None, :], ys[:, None]
        self.cache = LRU(2 * self.cols + 6, self._load)
        # hBN flake mask of every picture, computed on the native picture (its own edge shading stays outside)
        self.fcache = LRU(3 * self.cols + 8, lambda i: flake_mask(self.load(i), self.pix, texture=True))
        # edge maps (edge_map) of a picture, used by the before/after alignment of every after picture it overlaps
        self.ecache = LRU(24, lambda key: edge_map(self.load(key[0]), key[1]))

    def edges(self, i, s):
        return self.ecache.get_((i, s))

    def flakes(self, i):
        return self.fcache.get_(i)

    def tl_um(self, i):
        """Chip coordinates (um) of the upper-left corner of picture i."""
        return (self.P[i] - self.O) * self.pix

    def _load(self, i):
        img = ss.load_gray(self.paths[i])
        if self.flat is not None:
            img = img / self.flat
        if self.gains is not None:
            g = self.gains[i]
            img = img * g[0] + g[1] + g[2] * self._xs + g[3] * self._ys
        lo, hi = self.contrast
        img = ((img - lo) / (hi - lo)).astype(np.float32)   # display units: 0 = black, 1 = white
        # picture skew measured when the map was stitched (stitch_sem.estimate_picture_affine): the picture in the
        # map's frame, so that before and after pictures differ by a shift only
        return ss.correct_picture(img, self.affine) if self.affine is not None else img

    def load(self, i):
        return self.cache.get_(i)


# ------------------------------------------------------------------------------------------- geometry
def overlap_um(A, i, B, j, margin=0.0):
    a0, b0 = A.tl_um(i), B.tl_um(j)
    a1, b1 = a0 + (A.W * A.pix, A.H * A.pix), b0 + (B.W * B.pix, B.H * B.pix)
    w = min(a1[0], b1[0]) - max(a0[0], b0[0]) + 2 * margin
    h = min(a1[1], b1[1]) - max(a0[1], b0[1]) + 2 * margin
    return max(w, 0) * max(h, 0)


def overlapping_pairs(A, B, margin=0.0):
    """{after picture i: [before pictures j that overlap it (+margin um)]} - vectorised overlap_um(...) > 0."""
    ta = np.array([A.tl_um(i) for i in range(A.N)]); tb = np.array([B.tl_um(j) for j in range(B.N)])
    out = {}
    for i in range(A.N):
        w = np.minimum(ta[i, 0] + A.W * A.pix, tb[:, 0] + B.W * B.pix) - np.maximum(ta[i, 0], tb[:, 0]) + 2 * margin
        h = np.minimum(ta[i, 1] + A.H * A.pix, tb[:, 1] + B.H * B.pix) - np.maximum(ta[i, 1], tb[:, 1]) + 2 * margin
        out[i] = [int(j) for j in np.nonzero((w > 0) & (h > 0))[0]]
    return out


def placement(A, i, B, j, corr_px=(0.0, 0.0)):
    """Affine matrix that maps before-picture j into the pixel grid of after-picture i."""
    k = B.pix / A.pix
    t = (B.tl_um(j) - A.tl_um(i)) / A.pix + np.asarray(corr_px)
    return np.float32([[k, 0, t[0] + 0.5 * k - 0.5], [0, k, t[1] + 0.5 * k - 0.5]])


def warp(img, M, shape, k):
    if k < 0.85:   # before picture has finer pixels: smooth first (no aliasing)
        img = cv2.GaussianBlur(img, (0, 0), 0.5 * (1 / k - 1) + 0.3)
    return cv2.warpAffine(img, M, (shape[1], shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def valid_rect(M, srcW, srcH, shape, inset=3):
    """Pixel rectangle (x0, y0, x1, y1) of the after grid fully covered by the warped picture (no rotation)."""
    k, tx, ty = M[0, 0], M[0, 2], M[1, 2]
    x0, y0 = int(math.ceil(tx - 0.5 * k + 0.5)) + inset, int(math.ceil(ty - 0.5 * k + 0.5)) + inset
    x1, y1 = int(math.floor(tx + (srcW - 0.5) * k + 0.5)) - inset, int(math.floor(ty + (srcH - 0.5) * k + 0.5)) - inset
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, shape[1]), min(y1, shape[0])
    return (x0, y0, x1, y1) if x1 - x0 > 16 and y1 - y0 > 16 else None


def bandpass(x, s1, s2):
    return cv2.GaussianBlur(x, (0, 0), s1) - cv2.GaussianBlur(x, (0, 0), s2)


def phase(a, b, s1, s2):
    """Shift c with  a(x) ~ b(x - c)  (b must move by +c to match a), and the peak response."""
    win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (dx, dy), r = cv2.phaseCorrelate(np.ascontiguousarray(bandpass(b, s1, s2)), np.ascontiguousarray(bandpass(a, s1, s2)), win)
    return np.array([dx, dy]), r


def register_pair(A, i, B, j, a_img, args):
    """Correction (after px) of before-picture j inside after-picture i, response; or None."""
    M = placement(A, i, B, j)
    rect = valid_rect(M, B.W, B.H, a_img.shape)
    if rect is None:
        return None
    x0, y0, x1, y1 = rect
    if (x1 - x0) < 200 or (y1 - y0) < 200:
        return None
    bw = warp(B.load(j), M, a_img.shape, M[0, 0])
    a, b = a_img[y0:y1, x0:x1], bw[y0:y1, x0:x1]
    # coarse at half resolution (robust, catches large errors), then fine at full resolution
    a2 = cv2.resize(a, (a.shape[1] // 2, a.shape[0] // 2), interpolation=cv2.INTER_AREA)
    b2 = cv2.resize(b, (b.shape[1] // 2, b.shape[0] // 2), interpolation=cv2.INTER_AREA)
    c, r = phase(a2, b2, 1.0, 8.0)
    c = c * 2
    if r < args.min_resp or np.hypot(*c) > args.search_um / A.pix:
        return None
    M2 = placement(A, i, B, j, c)
    rect2 = valid_rect(M2, B.W, B.H, a_img.shape)
    if rect2 is None:
        return None
    x0, y0, x1, y1 = rect2
    if (x1 - x0) < 128 or (y1 - y0) < 128:
        return c, r
    bw = warp(B.load(j), M2, a_img.shape, M2[0, 0])
    c2, r2 = phase(a_img[y0:y1, x0:x1], bw[y0:y1, x0:x1], 1.0, 10.0)
    if np.hypot(*c2) < 4 and r2 >= 0.5 * r:
        c = c + c2
    return c, max(r, r2)


def solve_corrections(NA, NB, grid_a, grid_b, meas, iters=4):
    """Per-picture corrections eA, eB (um, per axis) with  eB[j] - eA[i] = measured[i, j];
    weak smoothness along the scan grid of both maps, tiny absolute prior (gauge)."""
    n = NA + NB
    out = []
    for ax in (0, 1):
        eqs = [(i, NA + j, d[ax], w) for i, j, d, w in meas]
        w0 = [e[3] for e in eqs]
        sol = np.zeros(n)
        for it in range(iters + 1):
            Q = np.zeros((n, n))
            q = np.zeros(n)
            for (a, b, d, _), w in zip(eqs, w0):
                if it:
                    rr = abs(sol[b] - sol[a] - d)
                    w = w * min(1.0, c / max(rr, 1e-9))
                # residual  x_b - x_a - d
                Q[a, a] += w * w; Q[b, b] += w * w; Q[a, b] -= w * w; Q[b, a] -= w * w
                q[a] -= w * w * d; q[b] += w * w * d
            for off, (rows, cols) in ((0, grid_a), (NA, grid_b)):
                for t in ss.smooth_rows((rows, cols)):
                    idx = [off + t[0], off + t[1], off + t[2]]
                    v = np.array([1.0, -2.0, 1.0]) * 0.05
                    Q[np.ix_(idx, idx)] += np.outer(v, v)
            Q[np.diag_indices(n)] += 1e-6
            sol = np.linalg.solve(Q, q)
            res = np.array([sol[b] - sol[a] - d for a, b, d, _ in eqs]) if eqs else np.zeros(1)
            c = max(0.3, 2.5 * 1.4826 * float(np.median(np.abs(res))))
        out.append(sol)
    e = np.stack(out, 1)
    return e[:NA], e[NA:], res


# ------------------------------------------------------------------------------------------ detection
class LineBank:
    """Oriented filters for thin bright lines: across the line a narrow Gaussian minus a 2.5x wider one (matches a
    line profile on a locally flat background, bright ridge -> positive), along it a long Gaussian (averages the
    noise along the line). Plus the 1st derivative across (a step edge such as a flake border has a large one)."""

    def __init__(self, sigma_w, sigma_l, n_angles=12):
        self.sigma_w, self.sigma_l = sigma_w, sigma_l
        self.angles = np.arange(n_angles) * np.pi / n_angles
        r = int(math.ceil(2.5 * max(sigma_l, 3 * sigma_w)))
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float64)
        self.ridge, self.edge = [], []
        for th in self.angles:
            u = xx * np.cos(th) + yy * np.sin(th)        # along the line
            v = -xx * np.sin(th) + yy * np.cos(th)       # across
            ga = np.exp(-u ** 2 / (2 * sigma_l ** 2))
            n1 = np.exp(-v ** 2 / (2 * sigma_w ** 2)) / sigma_w
            n2 = np.exp(-v ** 2 / (2 * (2.5 * sigma_w) ** 2)) / (2.5 * sigma_w)
            k = ga * (n1 - n2)
            k -= ga * (k.sum() / ga.sum())               # exactly zero mean
            self.ridge.append((k / np.linalg.norm(k)).astype(np.float32))
            e = ga * v * np.exp(-v ** 2 / (2 * (1.5 * sigma_w) ** 2))
            self.edge.append((e / np.linalg.norm(e)).astype(np.float32))

        self.r = r
        self._spec = {}
        import threading
        self._lock = threading.Lock()

    # Filtering in the Fourier domain: the picture is transformed once and reused for all 24 filters
    # (cv2.filter2D would transform it again for every filter).
    def _spectra(self, shape):
        with self._lock:
            if shape not in self._spec:
                H, W = shape
                r = self.r
                Hp, Wp = cv2.getOptimalDFTSize(H + 2 * r), cv2.getOptimalDFTSize(W + 2 * r)
                specs = []
                for k in self.ridge + self.edge:
                    K = np.zeros((Hp, Wp), np.float32)
                    K[:k.shape[0], :k.shape[1]] = k[::-1, ::-1]           # correlation, like filter2D
                    specs.append(cv2.dft(np.roll(K, (-r, -r), (0, 1))))
                self._spec[shape] = (Hp, Wp, specs)
            return self._spec[shape]

    def transform(self, img):
        """Fourier transform of a picture (reflect-padded) for ridge_resp / edge_resp."""
        Hp, Wp, _ = self._spectra(img.shape)
        r = self.r
        p = cv2.copyMakeBorder(img, r, r, r, r, cv2.BORDER_REFLECT)
        p = cv2.copyMakeBorder(p, 0, Hp - p.shape[0], 0, Wp - p.shape[1], cv2.BORDER_CONSTANT, value=0)
        return cv2.dft(p.astype(np.float32)), img.shape

    def transform_tiles(self, img, boxes, T):
        """Like transform, but only for the T x T tiles (y0, x0) in boxes: each tile is filtered together with the
        real neighbouring pixels (reflected only at the picture border, as in transform), so its responses are the
        same as those of the whole picture."""
        r = self.r
        Hp, Wp, _ = self._spectra((T, T))
        pad = cv2.copyMakeBorder(img.astype(np.float32), r, r, r, r, cv2.BORDER_REFLECT)
        out = []
        for y0, x0 in boxes:
            p = pad[y0:y0 + T + 2 * r, x0:x0 + T + 2 * r]
            p = cv2.copyMakeBorder(p, 0, Hp - p.shape[0], 0, Wp - p.shape[1], cv2.BORDER_CONSTANT, value=0)
            out.append(((y0, x0), (cv2.dft(p), (T, T))))
        return ("tiles", img.shape, T, out)

    def _resp_any(self, F, idx):
        if isinstance(F, tuple) and len(F) == 4 and F[0] == "tiles":
            _, shape, T, tiles = F
            full = np.zeros(shape, np.float32)
            for (y0, x0), Ft in tiles:
                full[y0:y0 + T, x0:x0 + T] = self._resp(Ft, idx)
            return full
        return self._resp(F, idx)

    def _resp(self, F, idx):
        spec, shape = F
        _, _, specs = self._spectra(shape)
        out = cv2.idft(cv2.mulSpectrums(spec, specs[idx], 0), flags=cv2.DFT_REAL_OUTPUT | cv2.DFT_SCALE)
        r = self.r
        return out[r:r + shape[0], r:r + shape[1]]

    def ridge_resp(self, F, t):
        return self._resp_any(F, t)

    def edge_resp(self, F, t):
        return np.abs(self._resp_any(F, len(self.ridge) + t))


def robust_sigma(x, mask=None):
    v = x[mask] if mask is not None else x.ravel()
    if v.size < 100:
        return float(np.std(x)) + 1e-9
    v = v[:: max(1, v.size // 60000)]
    return 1.4826 * float(np.median(np.abs(v - np.median(v)))) + 1e-9


FLAKE_DEBUG = None      # testing: list that collects (x_um, y_um, area_um2, sharp_border_fraction) per region


def flake_mask_bright(img, pix, valid=None, texture=True, min_area_um2=300.0, edge_um=6.0, min_sharp_border=0.25):
    """hBN flakes in ONE native SEM picture: regions whose brightness differs from the local substrate level
    (median over ~60 um, so slow shading and charging gradients do not count) or, with texture=True, that have
    edges / wrinkles. Thin lines vanish in the smoothing. The outer edge_um of the picture (scan-edge shading)
    is never flake. Holes inside flakes are filled (up to 3000 um^2), dust (< min_area_um2) is dropped."""
    H, W = img.shape
    f = max(1, int(round(1.0 / pix)))                     # work at ~1 um per pixel
    sw, sh = max(8, W // f), max(8, H // f)
    up = W * pix / sw                                     # um per small pixel
    small = cv2.resize(cv2.GaussianBlur(img, (0, 0), 0.6 / pix), (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    v = np.ones((sh, sw), bool) if valid is None else cv2.resize(valid.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
    b = max(1, int(round(edge_um / up)))
    v[:b] = v[-b:] = False
    v[:, :b] = v[:, -b:] = False
    if v.sum() < 50:
        return np.zeros((H, W), bool)
    lo, hi = np.percentile(small[v], [0.5, 99.5])
    u8 = np.clip((small - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8)
    k = max(3, int(round(60.0 / up)) | 1)
    bg = cv2.medianBlur(u8, k).astype(np.float32)
    r = u8.astype(np.float32) - bg
    rv = r[v]
    s = 1.4826 * float(np.median(np.abs(rv - np.median(rv)))) + 0.5
    m = (np.abs(r) > 4.0 * s) & v
    tcore = np.zeros((sh, sw), bool)
    if texture:
        tex = cv2.GaussianBlur(np.abs(g_bandpass(small, 1.0, 4.0)), (0, 0), 2.0)
        tv = tex[v]
        tz = (tex - np.median(tv)) / (1.4826 * np.median(np.abs(tv - np.median(tv))) + 1e-9)
        tcore = (tz > 5.0) & v
        m |= tcore
    ker = lambda um: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(um / up) | 1),) * 2)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, ker(5.0))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ker(1.5))
    # fill holes that are enclosed by a flake (not touching the picture edge) and not too large
    n, lab, st, _ = cv2.connectedComponentsWithStats((1 - m).astype(np.uint8), connectivity=4)
    for c in range(1, n):
        x, y, w, h, area = st[c]
        if x > 0 and y > 0 and x + w < sw and y + h < sh and area * up * up < 3000.0:
            m[lab == c] = 1
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, 4] * up * up >= min_area_um2       # hBN flakes; dust / particles are smaller
    # a flake has a sharp border all around; a charging halo around dust / markers / flakes fades out smoothly:
    # keep a region only if enough of its outline lies on a sharp edge
    sm = cv2.GaussianBlur(small, (0, 0), 0.7)
    gx, gy = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    gv = grad[v]
    edges_raw = (grad > np.median(gv) + 6.0 * 1.4826 * np.median(np.abs(gv - np.median(gv)))) & v
    edges = cv2.dilate(edges_raw.astype(np.uint8), ker(2.5)) > 0
    inner_b = cv2.erode((lab > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    border = (lab > 0) & (inner_b == 0) & v
    trimmed = np.zeros((sh, sw), bool)
    for c in np.nonzero(keep)[0]:
        comp = lab == c
        bd = border & comp
        sharp = float(edges[bd].mean()) if bd.sum() >= 8 else 1.0
        edge_len = float((edges_raw & comp).sum()) * up          # um of sharp edge inside the region
        if FLAKE_DEBUG is not None:
            x, y, w, h, a = st[c]
            FLAKE_DEBUG.append((int(x * up), int(y * up), int(a * up * up), round(sharp, 2), int(edge_len)))
        if sharp < min_sharp_border:
            keep[c] = False
            # mostly a smooth glow: the glow is fainter than the flake inside it -> raise the brightness
            # threshold until what remains has a sharp border (a dust particle then becomes too small)
            for kk in (6.0, 9.0, 12.0):
                sub = (comp & (np.abs(r) > kk * s)).astype(np.uint8)
                sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, ker(3.0))
                sub = cv2.morphologyEx(sub, cv2.MORPH_OPEN, ker(1.5))
                n2, lab2, st2, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
                found = False
                for c2 in range(1, n2):
                    if st2[c2, 4] * up * up < min_area_um2:
                        continue
                    part = lab2 == c2
                    bd2 = part & (cv2.erode(part.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
                    if bd2.sum() >= 8 and edges[bd2].mean() >= min_sharp_border:
                        trimmed |= part
                        found = True
                if found:
                    break
    m = (keep[lab] | trimmed).astype(np.uint8) & v.astype(np.uint8)
    return cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) > 0


def flake_mask(img, pix, valid=None, texture=True, lo_z=2.5, hi_z=5.0, close_um=6.0, max_hole_um2=30000.0,
                min_area_um2=150.0, edge_um=3.0, dbg=None):
    """hBN flakes in ONE native SEM picture. Thin flakes have almost the substrate brightness and are seen only by
    their sharp outlines: outline pieces (Canny edges at ~0.3 um, thresholds in units of the gradient noise) that lie
    close together are grouped and the convex hull of each group is taken as the flake. Bright / textured (thick)
    flakes come from flake_mask_bright."""
    H, W = img.shape
    a = img.astype(np.float32)
    v = np.ones((H, W), bool) if valid is None else valid.astype(bool)
    # outlines: Canny edges at ~0.3 um, thresholds in units of the gradient noise
    g = cv2.GaussianBlur(a, (0, 0), max(1.0, 0.3 / pix))
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    mv = mag[v]; med = float(np.median(mv)); sd = 1.4826 * float(np.median(np.abs(mv - med))) + 1e-12
    scale = 255.0 / (med + 12 * sd)
    gx16 = np.clip(gx * scale * 8, -32767, 32767).astype(np.int16); gy16 = np.clip(gy * scale * 8, -32767, 32767).astype(np.int16)
    e = cv2.Canny(gx16, gy16, (med + lo_z * sd) * scale * 8, (med + hi_z * sd) * scale * 8, L2gradient=True)
    e[~v] = 0
    b = max(1, int(round(edge_um / pix)))
    e[:b] = 0; e[-b:] = 0; e[:, :b] = 0; e[:, -b:] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats((e > 0).astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool); keep[1:] = np.maximum(st[1:, 2], st[1:, 3]) * pix >= 3.0
    e = keep[lab].astype(np.uint8)
    f = max(1, int(round(0.5 / pix))); sw, sh = W // f, H // f; up = W * pix / sw
    es = cv2.resize(e.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA) > 0.02
    ker = lambda um: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(um / up) | 1),) * 2)
    # outline pieces that lie close together belong to one flake: group them (dilate) and take the convex hull
    grp = cv2.dilate(es.astype(np.uint8), ker(close_um))
    m = np.zeros((sh, sw), np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(grp, connectivity=8)
    for c in range(1, n):
        if st[c, 4] * up * up < 4 * min_area_um2:
            continue
        ys, xs = np.nonzero((lab == c) & es)
        if len(xs) < 3:
            continue
        hull = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32))
        if cv2.contourArea(hull) * up * up > max_hole_um2:      # too large for one flake: keep the outlines only
            m |= (lab == c).astype(np.uint8)
            continue
        cv2.fillConvexPoly(m, hull, 1)
    if dbg is not None: dbg.append(es)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ker(2.0))
    if texture:
        old = flake_mask_bright(img, pix, valid=valid, texture=True)
        m |= cv2.resize(old.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool); keep[1:] = st[1:, 4] * up * up >= min_area_um2
    m = keep[lab].astype(np.uint8)
    return cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool) & v



def g_bandpass(x, s1, s2):
    return cv2.GaussianBlur(x, (0, 0), s1) - cv2.GaussianBlur(x, (0, 0), s2)


def alignment_check(a_img, b_img, valid):
    """Correlation of the clear structure (flake edges, markers ...) of after and aligned before content,
    and how many pixels of clear structure the after picture has."""
    ab = bandpass(a_img, 1.5, 10)
    bb = bandpass(b_img, 1.5, 10)
    strong = valid & (np.abs(ab) > 4 * robust_sigma(ab, valid))
    n = int(strong.sum())
    if n < 200:
        return 1.0, n
    x, y = ab[strong], bb[strong]
    if x.std() == 0 or y.std() == 0:
        return 0.0, n
    return float(np.corrcoef(x, y)[0, 1]), n


# --- before/after alignment check on edge maps, with one shared shift per after picture ------------------------------
# alignment_check() correlates signed intensities. Between the two acquisitions the contrast can invert (after growth
# the hBN flakes are dark on a dark, noisy background, before growth they are bright), and nearly empty pictures
# (markers + noise only) correlate weakly as well - so geometrically correct pairs were dropped. The strength of an
# edge (gradient magnitude) does not depend on the sign of the contrast: a flake border or a marker is an edge in both
# pictures. The pairs are therefore registered on edge maps and judged by how well the strong edges coincide.
#
# Correcting every pair on its own made neighbouring before pictures disagree by 1-3.6 um in compose_before (double
# images where they overlap, e.g. marker IZ). The before map is stitched consistently, and the edge registrations of
# the before pictures inside one after picture mostly agree (they share the after picture's own placement error), so
# ONE shift per after picture is measured (area-weighted median of the pairs with enough overlap) and applied to all its before
# pictures; each pair is then only verified at that shared placement.
# Thresholds were chosen on the Ch84 maps (2026-12-09): ~100 pairs the intensity check had dropped, ~30 after pictures
# with all their pairs, pictures 3/6/9/52/100 and copies of them shifted by 5-60 um.
EDGE_ITERS = 5            # registration steps; most pairs settle after 2-3, a few need 4-5
EDGE_TOL_UM = 0.3         # converged when the last step is smaller than this
EDGE_MIN_RESP = 0.02      # phase-correlation peak of an edge map against noise stays below ~0.02
EDGE_MAX_CORR_UM = 6.0    # largest accepted change of the placement: the whole-map solution was off by <= ~4 um in
                          # every verified pair; registrations that run farther lock onto another flake or marker
EDGE_MIN_SCORE = 0.35     # edge agreement (edge_score) of an accepted registration: good pairs 0.4-0.97,
                          # wrong positions 0.0-0.22
EDGE_KEEP_SCORE = 0.5     # no shift measured at all: the whole-map placement is kept only if the main pair's edges agree
EDGE_NEAR_UM = 1.5        # this well there and its (inconclusive) registration stayed this close to it; edge_score
                          # alone cannot tell a 5-9 um error along line-like structures (it scores 0.4-0.9 as well)
EDGE_BAD_SCORE = 0.15     # verification at the shared placement: a pair with clear edges on both sides that scores
                          # below this does not match (20-60 um off scores <= 0.1), even if alignment_check passes
SHARED_MIN_SIDE = 128     # pairs used to measure the shared shift: overlap at least this many px in both directions
SHARED_OUTLIER_UM = 1.5   # a pair whose own clear registration differs more than this from the shared shift (the
                          # detector's local_shift_um) would be misplaced at the shared placement ...
SHARED_OUTLIER_POLICY = "drop"   # ... so it is left out ("own": placed by its own registration; "keep": shared).
                          # Ch84: 6% of the pairs (never the main one), 1.5-4 um apart; leaving them out costs 0.3% of
                          # the after picture's area and gave the fewest double images (measured 12% of the overlap
                          # area > 1 um, against 18% with either their own or the shared placement)
SHARED_FRAME = "before_map"      # neighbours placed relative to each other as stitched in the before map
                          # ("pair": as corrected one by one by the whole-map solution - ~1 um apart, more ghosting)


def edge_map(x, s):
    """Edge strength, independent of the sign of the contrast: gradient magnitude of the smoothed picture minus its
    local mean (removes the noise floor and slow shading)."""
    g = cv2.GaussianBlur(x, (0, 0), s)
    m = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    return m - cv2.GaussianBlur(m, (0, 0), 15)


def edge_score(ea, eb, valid):
    """How well the strong edges (> 5 robust sigma) of the after picture fall on strong edges of the before content
    (dilated by +-3 px = +-0.5 um), corrected for chance: (hit fraction - area fraction of the before edges) /
    (1 - that area fraction). 1 = all coincide, 0 = no better than chance; None = too few edges to tell. Unlike a
    plain ratio to the chance level it does not depend on how dense the edges are."""
    sa = valid & (ea > 5 * robust_sigma(ea, valid))
    sb = valid & (eb > 5 * robust_sigma(eb, valid))
    n = int(sa.sum())
    if n < 200 or sb.sum() < 200:
        return None
    sbd = cv2.dilate(sb.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    p = float((sbd & valid).sum()) / float(valid.sum())
    h = float((sbd & sa).sum()) / n
    return (h - p) / max(1.0 - p, 1e-6)


def _taper(w, h, m=64):
    """Window that is 1 inside and falls to 0 over the outer m px (a Hanning window would suppress markers that sit
    near the picture border - often the only structure in an empty picture)."""
    def ramp(n):
        v = np.ones(n, np.float32)
        k = min(m, n // 2)
        t = (0.5 - 0.5 * np.cos(np.pi * (np.arange(k) + 0.5) / k)).astype(np.float32)
        v[:k] = t
        v[n - k:] = t[::-1]
        return v
    return np.outer(ramp(h), ramp(w))


# two ways of registering edge maps (edge smoothing sigma px, noise cut in robust sigma or None):
#  "thr": edges above 2 sigma only, soft window - works on nearly empty pictures (markers at the border + noise)
#  "all": all positive edge strength, Hanning window - steadier on pictures with many flakes
EDGE_MODES = {"thr": (2.5, 2.0), "all": (1.5, None)}


def _edge_phase(ea, eb, mode):
    k = EDGE_MODES[mode][1]
    if k is None:
        a, b = np.clip(ea, 0, None), np.clip(eb, 0, None)
        win = cv2.createHanningWindow((ea.shape[1], ea.shape[0]), cv2.CV_32F)
    else:
        a = np.clip(ea - k * robust_sigma(ea), 0, None)
        b = np.clip(eb - k * robust_sigma(eb), 0, None)
        win = _taper(ea.shape[1], ea.shape[0])
    (dx, dy), r = cv2.phaseCorrelate(np.ascontiguousarray(b), np.ascontiguousarray(a), win)
    return np.array([dx, dy]), float(r)


class PairEdges:
    """Edge maps of before picture j placed in after picture i (the before edge maps are computed once, in the
    before picture's own grid, and only shifted per placement)."""

    def __init__(self, A, i, B, j, a_edges, shape, border, min_side=64):
        self.A, self.i, self.B, self.j = A, i, B, j
        self.a_edges, self.shape, self.border, self.min_side = a_edges, shape, border, min_side
        self._b = {}

    def b_edges(self, s, M):
        if s not in self._b:
            self._b[s] = self.B.edges(self.j, s)
        return warp(self._b[s], M, self.shape, M[0, 0])

    def rect(self, corr):
        M = placement(self.A, self.i, self.B, self.j, corr)
        r = valid_rect(M, self.B.W, self.B.H, self.shape, inset=self.border)
        if r is None or r[2] - r[0] < self.min_side or r[3] - r[1] < self.min_side:
            return M, None
        return M, r

    def score(self, corr):
        """edge_score at this placement; None if the overlap is too small or has too few edges."""
        M, r = self.rect(corr)
        if r is None:
            return None
        x0, y0, x1, y1 = r
        va = np.zeros(self.shape, bool)
        va[y0:y1, x0:x1] = True
        return edge_score(self.a_edges(1.5), self.b_edges(1.5, M), va)

    def register(self, corr0):
        """Edge registration from corr0 in both modes. Returns (accepted correction or None, details). Accepted:
        converged, moved <= EDGE_MAX_CORR_UM, edge_score >= EDGE_MIN_SCORE and not clearly worse than at corr0."""
        corr0 = np.asarray(corr0, float)
        s0 = self.score(corr0)
        info = {"score0": s0}
        good = []
        for mode in ("thr", "all"):
            s = EDGE_MODES[mode][0]
            corr, step, r = corr0.copy(), None, 0.0
            for _ in range(EDGE_ITERS):
                M, rc = self.rect(corr)
                if rc is None:
                    step = None
                    break
                x0, y0, x1, y1 = rc
                c, r = _edge_phase(self.a_edges(s)[y0:y1, x0:x1], self.b_edges(s, M)[y0:y1, x0:x1], mode)
                corr = corr + c
                step = math.hypot(*c) * self.A.pix
                if step < EDGE_TOL_UM:
                    break
            dist = math.hypot(*(corr - corr0)) * self.A.pix
            conv = step is not None and step < EDGE_TOL_UM and r >= EDGE_MIN_RESP
            sc = self.score(corr) if conv else None
            info[mode] = {"corr": corr, "conv": conv, "r": r, "score": sc, "dist": dist}
            if sc is not None and dist <= EDGE_MAX_CORR_UM and sc >= max(EDGE_MIN_SCORE, (s0 or 0.0) - 0.05):
                # (not worse than the start: edge_score is coarse, but a clearly lower score means a wrong lock-on)
                good.append((sc, corr))
        if len(good) == 2 and math.hypot(*(good[0][1] - good[1][1])) * self.A.pix <= 1.5:
            # both ways agree to within ~1 um; what is left is how the two edge representations see a flake border
            # whose contrast changed (dark/bright halo): take the middle, which halves the error of either
            best = 0.5 * (good[0][1] + good[1][1])
            info["score"] = max(good[0][0], good[1][0])
        elif good:
            info["score"], best = max(good, key=lambda g: g[0])
        else:
            best = None
        return best, info


def _weighted_median(v, w):
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, 0.5 * c[-1])])


def shared_alignment(A, i, B, js, corr, a_img, a_edges, border, args):
    """Final placement of every before picture j of after picture i: {j: correction (after px) or None = left out},
    the shared shift (after px) and a dict with details per pair.

    1. the old intensity check at the whole-map placement (alignment_check)
    2. edge registration of the pairs with the largest overlap (main picture + neighbours with >= SHARED_MIN_SIDE px
       both ways): the shared shift is the area-weighted median of their accepted results. If none converges: the median of the old
       intensity phase fixes (pairs that fail the intensity check), else 0 if the main pair confirms the whole-map
       placement (EDGE_KEEP_SCORE), else all pairs are left out
    3. every pair is verified at the shared placement: kept if alignment_check passes there and its edges do not
       clearly disagree, or if its edges agree well; a pair whose own clear registration differs by more than
       SHARED_OUTLIER_UM is left out (SHARED_OUTLIER_POLICY)
    With SHARED_FRAME = "before_map" all before pictures start from the whole-map correction of the one with the largest
    overlap, i.e. keep their relative placement from the before-map stitching."""
    H, W = a_img.shape
    base = {j: np.asarray(corr[j], float) for j in js}
    pe = {j: PairEdges(A, i, B, j, a_edges, (H, W), border) for j in js}
    details = {j: {} for j in js}

    def intensity_check(j, c):
        M, r = pe[j].rect(c)
        if r is None:
            return None
        x0, y0, x1, y1 = r
        bj = warp(B.load(j), M, (H, W), M[0, 0])
        va = np.zeros((H, W), bool)
        va[y0:y1, x0:x1] = True
        cc, n = alignment_check(a_img, bj, va)
        return cc, n, bj, r, va

    # 1 + 2: measure
    def overlap_sides():                      # checkable pairs: (width, height) of the overlap
        out_ = {}
        for j_ in js:
            r_ = pe[j_].rect(base[j_])[1]
            if r_ is not None:
                out_[j_] = (r_[2] - r_[0], r_[3] - r_[1])
        return out_

    sides = overlap_sides()
    shift, how = np.zeros(2), "none"
    main, meas = None, {}
    if sides and SHARED_FRAME == "before_map":
        # place all before pictures as the before map is stitched (one common correction, that of the picture with
        # the largest overlap): the whole-map solution corrects every before picture on its own, and those
        # corrections differ by ~1 um (up to ~6 um) between neighbours - the main cause of double images
        ref = base[max(sides, key=lambda j: sides[j][0] * sides[j][1])].copy()
        base = {j: ref.copy() for j in js}
        sides = overlap_sides()
    if sides:
        main = max(sides, key=lambda j: sides[j][0] * sides[j][1])
        cand = [j for j in sides if j == main or min(sides[j]) >= SHARED_MIN_SIDE]
        meas = {}
        for j in cand:
            c, info = pe[j].register(base[j])
            details[j]["reg"] = info
            details[j]["own"] = None if c is None else c - base[j]
            details[j]["own_score"] = info.get("score")
            if c is not None:
                meas[j] = c - base[j]
        if meas:
            # median weighted by the overlap area (per axis): the main picture, with by far the largest overlap,
            # normally decides; the neighbours (narrow strips, less reliable) take over where it does not converge.
            # The plain median of 2-4 values jumped by ~1 um depending on which neighbours converged
            ks = list(meas)
            wts = np.array([sides[k][0] * sides[k][1] for k in ks], float)
            vals = np.array([meas[k] for k in ks])
            shift = np.array([_weighted_median(vals[:, ax], wts) for ax in range(2)])
            how = f"edge({len(meas)})"
        else:
            # nothing converged on edge maps (e.g. no structure at all): the old intensity re-registration
            fixes = []
            for j in cand:
                ic = intensity_check(j, base[j])
                if ic is None:
                    continue
                cc, n, bj, (x0, y0, x1, y1), va = ic
                if n < 1500 or cc >= 0.3 or (x1 - x0) < 128 or (y1 - y0) < 128:
                    continue
                c, r = phase(a_img[y0:y1, x0:x1], bj[y0:y1, x0:x1], 1.0, 10.0)
                if r >= args.min_resp and np.hypot(*c) < 0.4 * min(y1 - y0, x1 - x0):
                    M2 = placement(A, i, B, j, base[j] + c)
                    cc2, _ = alignment_check(a_img, warp(B.load(j), M2, (H, W), M2[0, 0]), va)
                    if cc2 >= 0.3:
                        fixes.append(c)
            if fixes:
                shift, how = np.median(np.array(fixes), axis=0), f"intensity({len(fixes)})"
            else:
                # nothing measured: the whole-map placement stands only if the main pair confirms it (see
                # EDGE_KEEP_SCORE); else every pair is left out - the neighbours' small overlaps cannot tell
                reg = details[main]["reg"]
                thr = reg.get("thr")
                if (reg["score0"] is not None and reg["score0"] >= EDGE_KEEP_SCORE and thr is not None
                        and thr["r"] >= EDGE_MIN_RESP and thr["dist"] <= EDGE_NEAR_UM):
                    how = "none(kept)"
                else:
                    for j in js:
                        details[j]["how"] = "unconfirmed"
                    return {j: None for j in js}, shift, "none(dropped)", details
    # 3: verify every pair at the shared placement
    out = {}
    for j in js:
        c = base[j] + shift
        d = details[j]
        own = d.get("own")
        outlier = own is not None and math.hypot(*(own - shift)) * A.pix > SHARED_OUTLIER_UM
        if pe[j].rect(c)[1] is None:          # too small an overlap to check: follows the shared shift
            out[j], d["how"] = c, "unchecked"
        else:
            cc, n, _, _, _ = intensity_check(j, c)
            sc = pe[j].score(c)
            d.update(cc=cc, n=n, score=sc)
            if (n < 1500 or cc >= 0.3) and (sc is None or sc >= EDGE_BAD_SCORE):
                out[j], d["how"] = c, "ok"
            elif sc is not None and sc >= (EDGE_KEEP_SCORE if j == main and j not in meas else EDGE_MIN_SCORE):
                # (the main picture placed by its neighbours' shift, not by its own registration, and not confirmed
                # by alignment_check either: only with clearly agreeing edges - a few um off still scores ~0.4)
                out[j], d["how"] = c, "ok-edges"
            else:
                out[j], d["how"] = None, "dropped"
        if outlier:
            d["outlier"] = True
            if SHARED_OUTLIER_POLICY == "own":
                out[j], d["how"] = base[j] + own, "own"
            elif SHARED_OUTLIER_POLICY == "drop" and out[j] is not None:
                out[j], d["how"] = None, "dropped-outlier"
    return out, shift, how, details


def compose_before(A, i, B, js, corr, shape):
    """Aligned before content in the pixel grid of after-picture i: (image, weight)."""
    acc = np.zeros(shape, np.float32)
    wsum = np.zeros(shape, np.float32)
    fe = np.minimum.outer(ss.ramp(B.H), ss.ramp(B.W)).astype(np.float32)
    fe = np.minimum(fe / 40.0, 1.0)
    for j in js:
        if corr.get(j) is None:          # left out: did not match the after picture
            continue
        M = placement(A, i, B, j, corr[j])
        merged = warp(cv2.merge([B.load(j) * fe, fe]), M, shape, M[0, 0])
        acc += merged[..., 0]
        wsum += merged[..., 1]
    img = np.where(wsum > 1e-3, acc / np.maximum(wsum, 1e-3), 0).astype(np.float32)
    return img, np.clip(wsum * 40.0, 0, 1).astype(np.float32)


def centre_lines(Z, T, angles):
    """Keep only the centre line of every ridge: a pixel survives if it is not smaller than its two neighbours
    across the line direction (non-maximum suppression), so close parallel lines stay separate."""
    keep = np.zeros(Z.shape, bool)
    for t, th in enumerate(angles):
        dx, dy = int(round(-math.sin(th))), int(round(math.cos(th)))     # normal of the line direction
        sel = T == t
        if not sel.any():
            continue
        p = np.roll(Z, (dy, dx), (0, 1))
        m = np.roll(Z, (-dy, -dx), (0, 1))
        keep |= sel & (Z >= p) & (Z >= m)
    return keep


def destripe(x):
    """Remove the brightness offset of every scan line (SEM line noise would look like horizontal lines)."""
    return x - np.median(x, axis=1, keepdims=True)


def segment(Nmap, args, pix, T, angles):
    """Straight pieces of ridge centre lines: neighbouring centre-line pixels are connected only if their directions
    agree (+-1 step), so noise does not chain up into long random paths. -> list of dicts (pixel units)."""
    nT = len(angles)
    cl = (Nmap >= args.low) & centre_lines(Nmap, T, angles)
    out = []
    for t in range(nT):
        m = cl & ((T == t) | (T == (t - 1) % nT) | (T == (t + 1) % nT))
        out += _pieces(m, Nmap, args, pix, angles[t])
    # every line is found in up to 3 overlapping direction windows: keep the strongest version
    out.sort(key=lambda c: -c["mean"] * c["len_px"])
    kept, grid = [], {}
    for c in out:
        gx, gy = int(c["cx"] // 8), int(c["cy"] // 8)
        near = [k for dx in (-1, 0, 1) for dy in (-1, 0, 1) for k in grid.get((gx + dx, gy + dy), ())]
        if all(math.hypot(c["cx"] - k["cx"], c["cy"] - k["cy"]) > 4 or abs((c["angle"] - k["angle"] + 90) % 180 - 90) > 20
               for k in near):
            kept.append(c)
            grid.setdefault((gx, gy), []).append(c)
    return kept


def _pieces(mask, Nmap, args, pix, theta):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    if n <= 1:
        return out
    min_px = args.min_length_um / pix
    # cheap, vectorised pre-selection (most pieces are short noise fragments)
    big = np.nonzero((stats[1:, 4] >= 0.6 * min_px) & (np.maximum(stats[1:, 2], stats[1:, 3]) >= 0.6 * min_px))[0] + 1
    for c in big:
        x, y, w, h, area = stats[c]
        sub = lab[y:y + h, x:x + w] == c
        vals = Nmap[y:y + h, x:x + w][sub]
        if vals.max() < args.threshold:
            continue
        yy, xx = np.nonzero(sub)
        xx = xx + x
        yy = yy + y
        pts = np.stack([xx, yy], 1).astype(np.float64)
        wgt = vals - args.low + 0.1
        cen = (pts * wgt[:, None]).sum(0) / wgt.sum()
        cov = np.cov((pts - cen).T, aweights=wgt) if len(pts) > 2 else np.eye(2)
        ev, evec = np.linalg.eigh(cov)
        d = evec[:, 1]
        proj = (pts - cen) @ d
        perp = (pts - cen) @ evec[:, 0]
        length = proj.max() - proj.min() + 1
        width = 2 * 1.4826 * float(np.median(np.abs(perp))) + 1      # robust: a few side branches do not count
        if length * pix < args.min_length_um or length < 4 * width:
            continue
        ang = (math.degrees(math.atan2(d[1], d[0]))) % 180
        if abs((ang - math.degrees(theta) + 90) % 180 - 90) > 20:     # shape must follow the filter direction
            continue
        out.append({"cx": float(cen[0]), "cy": float(cen[1]), "len_px": float(length), "width_px": float(width),
                    "angle": ang, "dir": d, "p0": cen + d * proj.min(), "p1": cen + d * proj.max(),
                    "peak": float(vals.max()), "mean": float(vals.mean()), "area": int(area), "pix": (yy, xx)})
    return out


def marker_free(A, i, half_um, shape):
    """False inside a square of +-half_um around every lattice marker that falls into after-picture i."""
    H, W = shape
    m = np.ones((H, W), bool)
    pitch = A.info.get("pitch_um", 200.0)
    tl = A.tl_um(i)
    r = int(round(half_um / A.pix))
    for mr in range(int((tl[1] - half_um) // pitch), int((tl[1] + H * A.pix + half_um) // pitch) + 2):
        for mc in range(int((tl[0] - half_um) // pitch), int((tl[0] + W * A.pix + half_um) // pitch) + 2):
            cx, cy = (mc * pitch - tl[0]) / A.pix - 0.5, (mr * pitch - tl[1]) / A.pix - 0.5
            x0, x1 = int(round(cx)) - r, int(round(cx)) + r + 1
            y0, y1 = int(round(cy)) - r, int(round(cy)) + r + 1
            if x1 > 0 and y1 > 0 and x0 < W and y0 < H:
                m[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = False
    return m


def _sample(img, x, y):
    H, W = img.shape
    xi = np.clip(np.round(x).astype(int), 0, W - 1)
    yi = np.clip(np.round(y).astype(int), 0, H - 1)
    return img[yi, xi]


def flake_border_line(c, a_sm, b_sm, b_valid, flake, pix, args):
    """True if the line runs along a flake border: brightness on its two sides differs clearly (in the after picture
    or, where available, in the before picture where the flake contrast is usually stronger), or the flake mask
    is on one side only."""
    yy, xx = c["pix"]
    d = np.asarray(c["dir"], float)
    n = np.array([-d[1], d[0]])
    x, y = xx.astype(float), yy.astype(float)
    # side levels: median over three distances, so a second (parallel) line next to this one does not count as a step
    offs = [f * args.edge_side_um / pix for f in (1.0, 1.7, 2.4)]

    def sides(img, sel=None):
        Ls, Rs = [], []
        for o in offs:
            l_ = _sample(img, x + o * n[0], y + o * n[1])
            r_ = _sample(img, x - o * n[0], y - o * n[1])
            if sel is not None:
                l_, r_ = l_[sel], r_[sel]
            Ls.append(float(np.mean(l_)))
            Rs.append(float(np.mean(r_)))
        return sorted(Ls)[1], sorted(Rs)[1]

    on = float(np.mean(_sample(a_sm, x, y)))
    L, R = sides(a_sm)
    amp = on - 0.5 * (L + R)
    if amp <= 0:
        # on a curved brightness ramp (shading of a flake) sides 2-4 um away can both be brighter than a faint line
        # between them: check again just next to the line, where the ramp is nearly straight
        near = [f * 0.6 / pix for f in (1.0, 1.4, 1.8)]
        Ln = sorted(float(np.mean(_sample(a_sm, x + o * n[0], y + o * n[1]))) for o in near)[1]
        Rn = sorted(float(np.mean(_sample(a_sm, x - o * n[0], y - o * n[1]))) for o in near)[1]
        amp = on - 0.5 * (Ln + Rn)
    if amp <= 0 or abs(L - R) > args.edge_step_ratio * amp:
        return True
    if b_sm is not None:
        ok = _sample(b_valid.astype(np.uint8), x, y) > 0
        if ok.mean() > 0.5:
            Lb, Rb = sides(b_sm, ok)
            sb = abs(Lb - Rb)
            # before: no line yet, so compare the step with the after line contrast (same brightness scale)
            if sb > args.edge_step_ratio * amp:
                return True
    # flake mask on one side only (mask is coarse: look a few um to both sides)
    o2 = args.edge_mask_um / pix
    fl = _sample(flake.astype(np.uint8), x + o2 * n[0], y + o2 * n[1]) > 0
    fr = _sample(flake.astype(np.uint8), x - o2 * n[0], y - o2 * n[1]) > 0
    return float((fl != fr).mean()) > 0.6


_PROF_OFFS = np.arange(-4.0, 4.01, 0.25)


def _ridge_in_profile(prof, win_um, side_um=1.25):
    """Strongest ridge within +-win_um of the profile centre: height above BOTH sides (side_um away), so a step
    (flake edge) does not count as a line. -> (height, offset_um)"""
    o = _PROF_OFFS
    best, bo = -1e9, 0.0
    for k in range(len(o)):
        if abs(o[k]) > win_um:
            continue
        lm = (o >= o[k] - side_um - 0.5) & (o <= o[k] - side_um)
        rm = (o >= o[k] + side_um) & (o <= o[k] + side_um + 0.5)
        if not lm.any() or not rm.any():
            continue
        v = min(prof[k] - prof[lm].mean(), prof[k] - prof[rm].mean())
        if v > best:
            best, bo = v, o[k]
    return best, bo


def before_parallel_line(c, ah, bh, b_w, pix, sx=0.0, sy=0.0):
    """Was there already a line (any ridge parallel to this one, within +-2 um) in the before map?
    Profiles across the line, averaged along it, in the after and the before picture (the two maps agree only to
    ~0.3-1 um, so the before line can sit a little beside the after line). -> (significance of the before ridge in
    noise units, before / after ridge height, after ridge height) or None where it cannot be measured."""
    H, W = ah.shape
    d = np.asarray(c["dir"], float)
    n = np.array([-d[1], d[0]])
    ts = np.arange(-0.45 * c["len_px"], 0.45 * c["len_px"], 1.0)
    if len(ts) < 8:
        return None
    offs = _PROF_OFFS / pix
    xs = c["cx"] + ts[None, :] * d[0] + offs[:, None] * n[0]
    ys = c["cy"] + ts[None, :] * d[1] + offs[:, None] * n[1]
    pa = cv2.remap(ah, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).mean(1)
    pb = cv2.remap(bh, (xs + sx).astype(np.float32), (ys + sy).astype(np.float32), cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_REFLECT).mean(1)
    a_r, _ = _ridge_in_profile(pa, 0.5)
    if a_r <= 0:
        return None
    cx, cy = int(c["cx"]), int(c["cy"])
    win = bh[max(0, cy - 60):cy + 60, max(0, cx - 60):cx + 60]
    wv = (b_w[max(0, cy - 60):cy + 60, max(0, cx - 60):cx + 60] > 0.5)
    if wv.sum() < 100:
        return None
    nb = float(np.std(win[wv])) / math.sqrt(max(1.0, len(ts) / 3.0)) + 1e-9
    b_r, _ = _ridge_in_profile(pb, 2.0)
    return b_r / nb, b_r / a_r, a_r


def step_ratio(c, ah, pix):
    """Brightness step across the line (left side vs right side, 0.75-1.5 um away) relative to the line height: a
    thin line (GNR) has the same level on both sides, the border of a bright (thick / bubbled) flake part does not."""
    d = np.asarray(c["dir"], float)
    n = np.array([-d[1], d[0]])
    ts = np.arange(-0.45 * c["len_px"], 0.45 * c["len_px"], 1.0)
    if len(ts) < 8:
        return 0.0
    offs = _PROF_OFFS / pix
    xs = c["cx"] + ts[None, :] * d[0] + offs[:, None] * n[0]
    ys = c["cy"] + ts[None, :] * d[1] + offs[:, None] * n[1]
    pa = cv2.remap(ah, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).mean(1)
    o = _PROF_OFFS
    centre = pa[np.abs(o) <= 0.25].max()
    left = pa[(o <= -0.75) & (o >= -1.5)].mean()
    right = pa[(o >= 0.75) & (o <= 1.5)].mean()
    amp = centre - 0.5 * (left + right)
    return 99.0 if amp <= 0 else abs(left - right) / amp


def local_shift(a_hp, b_hp, b_w, c, max_px):
    """(dx, dy): where the content of the after picture around line c sits in the composed before picture."""
    H, W = a_hp.shape
    half = int(max(96, min(192, 0.6 * c["len_px"] + 48)))
    cx, cy = int(round(c["cx"])), int(round(c["cy"]))
    x0, x1, y0, y1 = max(0, cx - half), min(W, cx + half), max(0, cy - half), min(H, cy + half)
    if x1 - x0 < 64 or y1 - y0 < 64 or b_hp is None or float((b_w[y0:y1, x0:x1] > 0.5).mean()) < 0.8:
        return 0.0, 0.0
    wa, wb = a_hp[y0:y1, x0:x1], b_hp[y0:y1, x0:x1]
    win = cv2.createHanningWindow((x1 - x0, y1 - y0), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(wa, wb, win)
    if resp < 0.08 or np.hypot(dx, dy) > max_px:
        return 0.0, 0.0
    return float(dx), float(dy)


def persistence(alpha, pend):
    """Fraction of a line's after-strength already present in the before map (see detect_tile)."""
    nr, dz, za_mean = pend
    before = float(np.mean(alpha * nr * dz))
    return max(before, 0.0) / za_mean


def finish_candidates(cands, alpha, args):
    """Second half of detect_tile(..., defer=True): the 'already there' test with the contrast ratio alpha."""
    out = []
    for c in cands:
        pend = c.pop("_pend", None)
        if pend is not None:
            persist = persistence(alpha, pend)
            if persist > args.max_persistence:
                continue                               # the line was already there
            c["persist"] = persist
            c["mean"] = c["after_sigma"] * (1 - min(persist, 1.0) if persist == persist else 1.0)
        out.append(c)
    return out


def detect_tile(A, B, i, js, corr, bank, args, alpha_ref, defer=False):
    """Candidates in after-picture i (picture pixel coordinates) + the alpha (contrast ratio) used.
    defer=True: the picture's own alpha is returned as before, but candidates whose 'already there' test needs alpha
    are returned with that test still open ("_pend"): finish_candidates(cands, alpha) completes them. Every other test
    does not depend on alpha, so the result is the same as detect_tile(..., alpha_ref=alpha)."""
    a_img = A.load(i)
    H, W = a_img.shape
    border = int(2.5 * args.sigma_l_px) + 4
    inner = np.zeros((H, W), bool)
    inner[border:H - border, border:W - border] = True
    nT = len(bank.angles)
    # 2. the same lines in the aligned BEFORE content (same direction, +-1 px tolerance)
    # all before pictures that cover this after picture get ONE shared correction (measured on edge maps, see
    # shared_alignment); each is verified there and left out if it does not match (no ghost images)
    a_edge_cache = {}

    def a_edges(s):        # edge maps of the after picture, computed once
        if s not in a_edge_cache:
            a_edge_cache[s] = edge_map(a_img, s)
        return a_edge_cache[s]

    corr, _, _, pdet = shared_alignment(A, i, B, js, corr, a_img, a_edges, border, args)
    for j in js:
        args.pair_fix[(i, j)] = corr[j]          # final placement: also used for the crops / before_aligned.tif
    n_checked = sum(1 for j in js if pdet[j].get("how") not in (None, "unchecked"))
    n_dropped = sum(1 for j in js if corr[j] is None)
    aligned = not (n_checked and n_dropped == len(js) and js)
    js_used = [j for j in js if corr[j] is not None]
    b_img, b_w = compose_before(A, i, B, js_used, corr, (H, W)) if js_used else (np.zeros_like(a_img), np.zeros_like(a_img))
    b_valid = cv2.erode((b_w > 0.5).astype(np.uint8), np.ones((2 * border + 1, 2 * border + 1), np.uint8)) > 0
    vb = b_valid & inner
    have_b = vb.sum() > 5000
    # hBN flakes: from the before map wherever it has a picture (the substrate is still clean before growth);
    # only where it has none (gaps between picture rows) from the after picture
    no_b = b_w < 0.5
    flake = np.zeros((H, W), bool)
    for j in js_used:                       # each before picture's own mask, placed like its content
        M = placement(A, i, B, j, corr[j])
        flake |= cv2.warpAffine(B.flakes(j).astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST) > 0
    if no_b.mean() > 0.05:
        gap = cv2.dilate(no_b.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
        flake |= A.flakes(i) & gap
    # the markers (cross + two letters, ~28 x 25 um) are never flakes and never GNRs: blank a square around every
    # marker of the lattice (its position is the cross centre, known to ~1 um from the stitching)
    no_marker = marker_free(A, i, args.marker_radius_um, (H, W))
    flake &= no_marker
    # pictures without any hBN flake cannot contain a GNR: skip the (expensive) line search there
    if not args.anywhere and int(flake.sum()) < int((args.min_total_um / A.pix) ** 2 * 0.05) + 500:
        return [], None
    # lines are only reported inside flakes and (unless --keep-unchecked) where the before map has a picture:
    # without any such place the picture is skipped; else the line search is limited to the surroundings of the
    # flakes (a line that is >= 70 % inside a flake lies within ~15 um of it)
    work = None
    if not args.anywhere:
        dist = cv2.distanceTransform((~flake).astype(np.uint8), cv2.DIST_L2, 3) * A.pix   # um to the next flake
        if not args.keep_unchecked and not ((dist <= 5.0) & vb).any():
            return [], None
        work = dist <= 15.0
    # 1. lines in the AFTER picture: best direction per pixel, noise units; ridges only (not step edges)
    a_hp = destripe(a_img - cv2.GaussianBlur(a_img, (0, 0), 8))
    # the line filters are only run on the 512 x 512 tiles near the flakes (where lines can be reported); if that is
    # most of the picture, on the whole picture at once
    T_ = 512
    cov = None
    if work is not None and H % T_ == 0 and W % T_ == 0:
        boxes = [(y0, x0) for y0 in range(0, H, T_) for x0 in range(0, W, T_) if work[y0:y0 + T_, x0:x0 + T_].any()]
        if len(boxes) * T_ * T_ <= 0.6 * H * W:
            cov = np.zeros((H, W), bool)
            for y0, x0 in boxes:
                cov[y0:y0 + T_, x0:x0 + T_] = True
    if cov is not None:
        if not cov.any():
            return [], None
        FA = bank.transform_tiles(a_hp, boxes, T_)
        inner_s = inner & cov
    else:
        FA = bank.transform(a_hp)
        inner_s = inner
    ZA = np.zeros((H, W), np.float32)
    TA = np.zeros((H, W), np.int8)
    sA = np.empty(nT)
    for t in range(nT):
        r = bank.ridge_resp(FA, t)
        sA[t] = robust_sigma(r, inner_s)
        e = bank.edge_resp(FA, t)
        z = r / sA[t]
        z[e / robust_sigma(e, inner_s) > args.edge_ratio * np.maximum(z, 0) + 2.0] = 0   # slope across = step edge
        better = z > ZA
        ZA[better] = z[better]
        TA[better] = t
        del r, e, z, better
    ZA[~inner] = 0
    ZS = ZA if work is None else np.where(work, ZA, 0).astype(np.float32)    # line search near the flakes only
    if ZS.max() < args.threshold:
        return [], None
    comps = segment(ZS, args, A.pix, TA, bank.angles)
    if not comps:
        return [], None
    ZBsel = np.zeros((H, W), np.float32)     # before response (before noise units) in the direction found in after
    nratio = np.ones((H, W), np.float32)     # before noise / after noise in that direction
    ratios = []
    if have_b:
        b_hp = np.where(b_w > 0.5, b_img - cv2.GaussianBlur(b_img, (0, 0), 8), 0).astype(np.float32)
        b_hp = np.where(b_w > 0.5, destripe(b_hp), 0).astype(np.float32)
        used_t = set()
        for c in comps:
            used_t.update(np.unique(TA[c["pix"]]).tolist())
        # the same line in the before map may be shifted a little (alignment ~0.3 um, the two maps have different
        # resolution / sharpness) and slightly rotated: take the strongest before response within persist_tol_um
        # and the neighbouring orientations; the typical maximum of pure noise in that window is subtracted again
        rr_ = max(1, int(round(args.persist_tol_um / A.pix)))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr_ + 1, 2 * rr_ + 1))
        FB = bank.transform_tiles(b_hp, boxes, T_) if cov is not None else bank.transform(b_hp)
        nT = len(bank.angles)
        resp_cache = {}

        def rb(t):
            t %= nT
            if t not in resp_cache:
                resp_cache[t] = bank.ridge_resp(FB, t)
            return resp_cache[t]

        for t in sorted(used_t):
            r = rb(t)
            sB = robust_sigma(r, vb if cov is None else vb & cov)
            rm = r
            zb = cv2.dilate(rm, ker) / sB              # noise level is removed locally, per line (see below)
            sel = TA == t
            ZBsel[sel] = zb[sel]
            nratio[sel] = sB / sA[t]
            strong = sel & vb & (ZA > 10) & (zb > 9.5)  # ridges clearly present in both maps -> amplitude ratio
            if strong.any():
                ratios.append(ZA[strong] * sA[t] / (zb[strong] * sB))
            del r, rm, zb, sel
        resp_cache.clear()
    alpha, used_alpha = alpha_ref, None
    if ratios:
        rr = np.concatenate(ratios)
        if rr.size >= 150:
            alpha = used_alpha = float(np.clip(np.median(rr), 0.2, 5.0))
    # 3. per line: how much of its after-strength was already there before (averaged along the whole line)
    out = []
    a_sm = cv2.GaussianBlur(a_img, (0, 0), max(0.6, 0.15 / A.pix))
    b_sm = cv2.GaussianBlur(b_img, (0, 0), max(0.6, 0.15 / A.pix)) if have_b else None
    shift_cache = {}
    ah8 = bh8 = None
    a_hp_img = (a_img - cv2.GaussianBlur(a_img, (0, 0), 6)).astype(np.float32)
    b_hp_img = (b_img - cv2.GaussianBlur(b_img, (0, 0), 6)).astype(np.float32) if have_b else None
    for c in comps:
        yy, xx = c["pix"]
        if float(no_marker[yy, xx].mean()) < 0.9:          # (part of) a marker
            continue
        # GNRs grow only inside hBN flakes: everything else is dropped
        in_flake = float(flake[yy, xx].mean())
        if in_flake < args.min_in_flake and not args.anywhere:
            continue
        za = ZA[yy, xx]
        cover = float(vb[yy, xx].mean()) if have_b else 0.0
        # checked against the before map if at least ~2 um of the line (or half of it) lies where it has data
        checked = have_b and (cover >= 0.5 or cover * c["len_px"] * A.pix >= args.min_checked_um)
        if not checked and not args.keep_unchecked:
            continue                                   # cannot tell whether it was there before (see below)
        # a bright line along the border of a flake (edge brightening) is not a GNR: the two sides of the line differ
        # (flake on one side, substrate on the other) much more than the line stands out
        if flake_border_line(c, a_sm, b_sm, vb if have_b else None, flake, A.pix, args):
            continue
        if checked:
            # the maps agree to ~0.3-1 um only (their pixel sizes / distortions differ slightly), which is more than a
            # line width: register the before map on the after picture locally, around this line, before comparing
            key = (int(c["cx"] // 96), int(c["cy"] // 96))      # one registration per ~13 um block is enough
            if key not in shift_cache:
                cc_ = dict(c, cx=(key[0] + 0.5) * 96, cy=(key[1] + 0.5) * 96, len_px=max(c["len_px"], 160))
                shift_cache[key] = local_shift(a_hp_img, b_hp_img, b_w, cc_, args.local_shift_um / A.pix)
            sx, sy = shift_cache[key]
            yb = np.clip(np.round(yy + sy).astype(int), 0, H - 1)
            xb = np.clip(np.round(xx + sx).astype(int), 0, W - 1)
            m = vb[yb, xb]
            if not m.any():
                m = vb[yy, xx]
                yb, xb = yy, xx
            # local noise level of the before response (its typical value around the line; the before map can be
            # much noisier / more textured in one place than another, so a global level is wrong)
            bx0, bx1 = max(0, int(c["cx"] + sx) - 64), min(W, int(c["cx"] + sx) + 64)
            by0, by1 = max(0, int(c["cy"] + sy) - 64), min(H, int(c["cy"] + sy) + 64)
            loc = ZBsel[by0:by1, bx0:bx1][vb[by0:by1, bx0:bx1]]
            floor = float(np.median(loc)) if loc.size > 200 else 1.5
            pend = (nratio[yb, xb][m], ZBsel[yb, xb][m] - floor, float(np.mean(za[m])))
            if defer and used_alpha is None:
                persist = None                         # needs alpha_ref: decided by finish_candidates
            else:
                persist = persistence(alpha, pend)
                if persist > args.max_persistence:
                    continue                           # the line was already there
            # ... or it is clearly visible in the before map, even if much fainter there (the before map may be
            # less sharp / noisier, so a thin line keeps only a small part of its after-strength): significance of
            # the before response averaged along the line, against the local before noise
            if loc.size > 200:
                s_loc = 1.4826 * float(np.median(np.abs(loc - floor))) + 1e-6
                n_eff = max(1.0, m.sum() / (2.5 * args.sigma_l_px))
                if float(np.mean(ZBsel[yb, xb][m] - floor)) / (s_loc / math.sqrt(n_eff)) > args.before_sigma:
                    continue
            # ... or a line runs parallel to it within +-2 um in the before map (the maps are shifted a little
            # against each other in places): tuned on the user's review of chip 50 (no confirmed GNR was dropped)
            if args.parallel_sigma > 0:
                if ah8 is None:
                    ah8 = (a_img - cv2.GaussianBlur(a_img, (0, 0), 8)).astype(np.float32)
                    bh8 = np.where(b_w > 0.5, b_img - cv2.GaussianBlur(b_img, (0, 0), 8), 0).astype(np.float32)
                pl = before_parallel_line(c, ah8, bh8, b_w, A.pix, sx, sy)
                if args.max_step > 0 and step_ratio(c, ah8, A.pix) > args.max_step:
                    continue
                if pl is not None and pl[0] > args.parallel_sigma and pl[1] > args.parallel_ratio:
                    continue
        else:
            # not imaged before (gap between the before map's picture rows): it cannot be told whether the line was
            # already there, and a line that was there before growth is never a GNR -> not reported
            if not args.keep_unchecked:
                continue
            persist = float("nan")
        c["after_sigma"] = float(za.mean())
        if persist is None:
            c["_pend"] = pend
        else:
            c["persist"] = persist
            c["mean"] = c["after_sigma"] * (1 - min(persist, 1.0) if persist == persist else 1.0)
        c["before_cover"] = cover
        c["checked"] = bool(checked)
        c["in_flake"] = in_flake
        c["aligned"] = aligned
        c["tile"] = i
        c["befores"] = js
        del c["pix"]
        out.append(c)
    if getattr(args, "debug_maps", None) is not None:   # testing hook
        args.debug_maps[i] = (ZA, ZBsel, alpha, comps, flake, b_img, b_w)
    return out, used_alpha


def pairs_in(cands, pix, max_gap_um=16.0):
    """Two parallel lines close to each other (0.15 .. 16 um apart - 14 um in the SJ close-up - side by side)."""
    for a in cands:
        a.setdefault("partner", None)
    for ia, a in enumerate(cands):
        for ib in range(ia + 1, len(cands)):
            b = cands[ib]
            if a["tile"] != b["tile"]:
                continue
            dang = abs((a["angle"] - b["angle"] + 90) % 180 - 90)
            if dang > 12:
                continue
            d = a["dir"]
            rel = np.array([b["cx"] - a["cx"], b["cy"] - a["cy"]])
            along, across = rel @ d, abs(rel @ np.array([-d[1], d[0]]))
            if not (0.15 / pix <= across <= max_gap_um / pix):
                continue
            if abs(along) > 0.5 * (a["len_px"] + b["len_px"]) * 0.7:
                continue
            if a["partner"] is None or b["mean"] > a["partner"]["mean"]:
                a["partner"] = b
            if b["partner"] is None or a["mean"] > b["partner"]["mean"]:
                b["partner"] = a


# -------------------------------------------------------------------------------------------- outputs
def crop_png(path, A, B, c, corr, args, title):
    i = c["tile"]
    a_img = A.load(i)
    H, W = a_img.shape
    b_img, b_w = compose_before(A, i, B, c["befores"], corr, (H, W)) if c["befores"] else (np.zeros_like(a_img),) * 2
    r = int(args.crop_um / A.pix)
    x0, y0 = int(round(c["cx"])) - r, int(round(c["cy"])) - r
    pad = lambda im: cv2.copyMakeBorder(im, r, r, r, r, cv2.BORDER_CONSTANT, value=0)
    sl = (slice(y0 + r, y0 + 3 * r + 1), slice(x0 + r, x0 + 3 * r + 1))
    ca, cb = pad(a_img)[sl], pad(b_img)[sl]

    def disp(x):
        x = cv2.GaussianBlur(x, (0, 0), 0.8)      # display only: less pixel noise, faint lines easier to see
        lo, hi = np.percentile(x, [1, 99.5]) if x.size else (0, 1)
        return np.clip((x - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)

    f = max(1, int(round(300 / ca.shape[0])))
    ua = cv2.resize(disp(ca), None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST)
    ub = cv2.resize(disp(cb), None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST)
    mk = cv2.cvtColor(ua, cv2.COLOR_GRAY2BGR)
    for p in (c["p0"], c["p1"]):          # ticks beside the line ends, the line itself stays visible
        q = ((np.asarray(p) - (x0, y0)) * f).astype(int)
        cv2.circle(mk, tuple(int(v) for v in q), 6, (78, 153, 106), 1, cv2.LINE_AA)   # green #6a994e (BGR)
    sep = np.full((ua.shape[0], 6, 3), 40, np.uint8)
    row = np.hstack([cv2.cvtColor(ub, cv2.COLOR_GRAY2BGR), sep, cv2.cvtColor(ua, cv2.COLOR_GRAY2BGR), sep, mk])
    head = np.full((26, row.shape[1], 3), 30, np.uint8)
    cv2.putText(head, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    sub = np.full((20, row.shape[1], 3), 30, np.uint8)
    for k, t in enumerate(("before", "after", "after, candidate marked")):
        cv2.putText(sub, t, (6 + k * (ua.shape[1] + 6), 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), np.vstack([head, row, sub]))


def render_before_aligned(A, B, pairs_of, corr_of, out, args):
    """before_aligned.tif: the before content rendered with the geometry of the after mosaic.tif."""
    mos = A.info["mosaic"]
    tif_after = A.out / "mosaic.tif"
    if not tif_after.exists():
        print("  (after mosaic.tif not found - before_aligned.tif skipped)")
        return None
    with tifffile.TiffFile(str(tif_after)) as t:
        mh, mw = t.series[0].levels[0].shape[:2]
    cx0, cy0 = mos["crop"]
    s = mos["scale"]
    ra = argparse.Namespace(scale=s, blend="feather", trim_um=1.0, pixel_um=A.pix, blend_power=None, fov_um=A.W * A.pix,
                            step_um=A.info.get("step_um", 200.0), step_y_um=A.info.get("step_y_um", A.info.get("step_um", 200.0)), seam_um=2.0, subpixel=False)
    tif = out / "before_aligned.tif"
    whole = getattr(args, "corr_whole", {}) or {}
    n_filled = [0]

    def loader(i):
        img, w = compose_before(A, i, B, pairs_of[i], corr_of[i], (A.H, A.W))
        # Pairs left out by the match check leave black windows in the map. For the VIEW only, fill the parts that no
        # verified before picture covers with the left-out pictures at their whole-map placement (usually a few um
        # off at most, and mostly where there is too little structure to check). The GNR search does not use these
        # pixels: lines there still count as not checked against the before map.
        fb_corr = {j: whole[(i, j)] for j in pairs_of[i] if corr_of[i].get(j) is None and (i, j) in whole}
        if fb_corr and float(w.min()) < 1.0:
            fb, fw = compose_before(A, i, B, list(fb_corr), fb_corr, (A.H, A.W))
            gap = (1.0 - w) * fw
            if float(gap.max()) > 0:
                n_filled[0] += 1
                img = img * w + fb * gap
                w = w + gap
                img = np.where(w > 1e-3, img / np.maximum(w, 1e-3), 0).astype(np.float32)
                w = np.clip(w, 0, 1).astype(np.float32)
        return img, w

    mm, *_ = ss.render(A.paths, A.P[:, 0], A.P[:, 1], A.W, A.H, ra, tif, None, None, None, None, loader=loader)
    if n_filled[0]:
        print(f"  {n_filled[0]} after pictures: gaps of left-out before pictures filled at the whole-map placement (view only)")
    full_shape = mm.shape
    del mm
    crop = (cx0, cy0, cx0 + mw, cy0 + mh) if (cx0, cy0) != (0, 0) or full_shape != (mh, mw) else None
    if crop and (crop[2] > full_shape[1] or crop[3] > full_shape[0]):
        crop = (cx0, cy0, min(crop[2], full_shape[1]), min(crop[3], full_shape[0]))
    ss.finalize_tiff(tif, full_shape, crop=crop, um_per_px=A.pix / s)
    return tif


# ------------------------------------------------------------------------------------------------ export
def load_alignment(A, B, out, args):
    """Placement of every before picture inside every after picture, as saved by the last comparison."""
    rows = list(csv.DictReader(open(out / "alignment.csv")))
    eA = np.array([[float(r["eA_x"]), float(r["eA_y"])] for r in rows if r["map"] == "after"])
    eB = np.array([[float(r["eB_x"]), float(r["eB_y"])] for r in rows if r["map"] == "before"])
    meas = [(int(r["picture"]) - 1, int(r["before"]) - 1, np.array([float(r["eA_x"]), float(r["eA_y"])]))
            for r in rows if r["map"] == "pair"]
    pairs_of = overlapping_pairs(A, B, args.search_um)
    corr_of = {i: {j: (eB[j] - eA[i]) / A.pix for j in pairs_of[i]} for i in range(A.N)}
    for i, j, d in meas:
        if j in corr_of[i] and np.hypot(*(d - (eB[j] - eA[i]))) <= 2.0:
            corr_of[i][j] = d / A.pix
    f = out / "pair_fixes.csv"
    if f.exists():
        for r in csv.DictReader(open(f)):
            i, j = int(r["picture"]) - 1, int(r["before"]) - 1
            if j in corr_of.get(i, {}):
                corr_of[i][j] = None if r["dx_px"] == "" else np.array([float(r["dx_px"]), float(r["dy_px"])])
    return pairs_of, corr_of


def read_review(out):
    """(chip x, chip y, status, corrected line or None) of every decision; corrected line = (x um, y um, angle,
    length um) when the end marks were dragged in the GUI."""
    f = out / "review.csv"
    if not f.exists():
        return []
    res = []
    for r in csv.DictReader(open(f)):
        adj = None
        try:
            if r.get("adj_length_um"):
                adj = (float(r["adj_x_um"]), float(r["adj_y_um"]), float(r["adj_angle_deg"]), float(r["adj_length_um"]))
        except (TypeError, ValueError):
            adj = None
        res.append((float(r["chip_x_um"]), float(r["chip_y_um"]), r["status"], adj))
    return res


def locator_png(path, A, c, title):
    """The whole after picture (reduced), with the candidate circled and the markers labelled: to find it on the chip."""
    i = c["tile"]
    img = A.load(i)
    H, W = img.shape
    f = min(1.0, 1200.0 / W)
    small = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    lo, hi = np.percentile(small, [0.5, 99.7])
    vis = cv2.cvtColor(np.clip((small - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    pitch = A.info.get("pitch_um", 200.0)
    tl = A.tl_um(i)
    nr, nc = A.info.get("marker_rows", max(A.rows, A.cols)), A.info.get("marker_cols", max(A.rows, A.cols))
    for mr in range(int(tl[1] // pitch) - 1, int((tl[1] + H * A.pix) // pitch) + 2):
        for mc in range(int(tl[0] // pitch) - 1, int((tl[0] + W * A.pix) // pitch) + 2):
            if not (0 <= mr < nr and 0 <= mc < nc):
                continue
            x, y = ((mc * pitch - tl[0]) / A.pix) * f, ((mr * pitch - tl[1]) / A.pix) * f
            if -40 <= x <= vis.shape[1] + 40 and -40 <= y <= vis.shape[0] + 40:
                p = (int(round(x)), int(round(y)))
                cv2.drawMarker(vis, p, (120, 220, 120), cv2.MARKER_CROSS, 34, 2, cv2.LINE_AA)
                cv2.putText(vis, ss.label_of(mr, mc, A.info.get("label_order", "rowcol")), (p[0] + 14, p[1] - 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (120, 220, 120), 2, cv2.LINE_AA)
    q = (int(round(c["cx"] * f)), int(round(c["cy"] * f)))
    rad = int(max(18, 0.6 * c["len_px"] * f))
    cv2.circle(vis, q, rad, (78, 153, 106), 2, cv2.LINE_AA)
    cv2.arrowedLine(vis, (q[0] + rad + 60, q[1] - rad - 60), (q[0] + int(rad * 0.75), q[1] - int(rad * 0.75)),
                    (78, 153, 106), 2, cv2.LINE_AA, tipLength=0.25)
    head = np.full((30, vis.shape[1], 3), 30, np.uint8)
    cv2.putText(head, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), np.vstack([head, vis]))


def export(args):
    """Reviewed list -> folder with gnr_list.csv (+ pictures: before/after crop and locator picture, index.html)."""
    out = Path(args.out)
    dest = Path(args.export)
    dest.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(out / "candidates.csv")))
    rev = read_review(out)

    def status(r):
        x, y = float(r["chip_x_um"]), float(r["chip_y_um"])
        for rx, ry, st, adj in rev:
            if abs(rx - x) < 1.0 and abs(ry - y) < 1.0:
                return st, adj
        return "", None

    try:   # picture pixel size (um), to move a corrected line inside its picture
        map_info_after = json.loads((Path(args.after) / "map_info.json").read_text())
        pix_after = map_info_after["pixel_um"]
    except (OSError, KeyError, ValueError):
        map_info_after, pix_after = None, None
    for r in rows:
        r["review"], adj = status(r)
        r["corrected"] = ""
        fitted = False
        if adj is None and (r.get("fit_length_um") or "").strip():
            # ends fitted by the rule learned from the corrected ends (gnr_ml.py)
            try:
                adj = (float(r["chip_x_um"]) + float(r["fit_dx_um"]), float(r["chip_y_um"]) + float(r["fit_dy_um"]),
                       float(r["fit_angle_deg"]), float(r["fit_length_um"]))
                fitted = True
            except (KeyError, ValueError):
                adj = None
        if adj is not None and pix_after:
            # line corrected by hand in the GUI: export its corrected position, direction and length
            ddx, ddy = adj[0] - float(r["chip_x_um"]), adj[1] - float(r["chip_y_um"])
            r["chip_x_um"], r["chip_y_um"] = f"{adj[0]:.2f}", f"{adj[1]:.2f}"
            r["dx_um"], r["dy_um"] = f"{float(r['dx_um']) + ddx:.1f}", f"{float(r['dy_um']) + ddy:.1f}"
            if map_info_after is not None:      # the corrected centre may be nearer to another marker
                try:
                    import gnr_manual
                    lab, mdx, mdy = gnr_manual.marker_of_info(map_info_after, adj[0], adj[1])
                    r["near_marker"], r["dx_um"], r["dy_um"] = lab, f"{mdx:.1f}", f"{mdy:.1f}"
                except Exception:  # noqa: BLE001
                    pass
            r["x_in_picture"] = f"{float(r['x_in_picture']) + ddx / pix_after:.1f}"
            r["y_in_picture"] = f"{float(r['y_in_picture']) + ddy / pix_after:.1f}"
            r["angle_deg"], r["length_um"] = f"{adj[2]:.0f}", f"{adj[3]:.2f}"
            r["corrected"] = "fitted" if fitted else "yes"
    which = args.export_which
    # "unsure" counts as reviewed (the user looked at it): exported with "reviewed" and "all", not with "gnr"
    sel = [r for r in rows if (r["review"] == "GNR") or (which in ("reviewed", "all") and r["review"] in ("no", "unsure"))
           or (which == "all" and r["review"] == "")]
    order = {"GNR": 0, "unsure": 1, "no": 2, "": 3}
    sel.sort(key=lambda r: (order.get(r["review"], 3), int(r["id"])))
    print(f"Exporting {len(sel)} lines ({sum(r['review'] == 'GNR' for r in sel)} marked as GNR) to {dest}")
    A = B = None
    if args.export_pictures and sel:
        B = Map(args.before, "before map")
        A = Map(args.after, "after map")
        pairs_of, corr_of = load_alignment(A, B, out, args)
        (dest / "pictures").mkdir(exist_ok=True)
    fields = ["no", "review", "id", "near_marker", "dx_um", "dy_um", "chip_x_um", "chip_y_um", "length_um", "angle_deg",
              "pair_with", "after_picture", "after_file", "x_in_picture", "y_in_picture", "crop_picture", "locator_picture",
              "line_corrected", "found_by"]
    html = []
    with open(dest / "gnr_list.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(fields)
        for n, r in enumerate(sel, 1):
            crop_f = loc_f = ""
            if A is not None:
                i = int(r["after_picture"]) - 1
                ang = math.radians(float(r["angle_deg"]))
                d = np.array([math.cos(ang), math.sin(ang)])
                L = float(r["length_um"]) / A.pix
                cen = np.array([float(r["x_in_picture"]), float(r["y_in_picture"])])
                c = {"tile": i, "cx": cen[0], "cy": cen[1], "len_px": L, "p0": cen - d * L / 2, "p1": cen + d * L / 2,
                     "befores": [j for j in pairs_of[i] if corr_of[i].get(j) is not None]}
                st = {"GNR": "GNR", "no": "not GNR", "unsure": "unsure", "": "not reviewed"}.get(r["review"], "")
                title = f"#{n}  {st}   {r['near_marker']} {float(r['dx_um']):+.1f}/{float(r['dy_um']):+.1f} um   {float(r['length_um']):.1f} um   picture {i + 1} ({r['after_file']})"
                crop_f = f"pictures/{n:03d}_{r['near_marker']}_crop.png"
                loc_f = f"pictures/{n:03d}_{r['near_marker']}_locator.png"
                crop_png(dest / crop_f, A, B, c, corr_of[i], args, title)
                locator_png(dest / loc_f, A, c, title)
                html.append((n, st, r, crop_f, loc_f))
                if n % 10 == 0:
                    print(f"  pictures {n}/{len(sel)}", flush=True)
            w.writerow([n, {"GNR": "GNR", "no": "not GNR", "unsure": "unsure", "": ""}.get(r["review"], ""), r["id"], r["near_marker"], r["dx_um"], r["dy_um"],
                        r["chip_x_um"], r["chip_y_um"], r["length_um"], r["angle_deg"], r["pair_with"], r["after_picture"],
                        r["after_file"], r["x_in_picture"], r["y_in_picture"], crop_f, loc_f, r["corrected"],
                        "added by hand" if (r.get("manual") or "").strip() else "search"])
    if html:
        items = "\n".join(
            f"<section><h2>#{n} &middot; {st} &middot; marker {r['near_marker']} "
            f"({float(r['dx_um']):+.1f} / {float(r['dy_um']):+.1f} &micro;m) &middot; {float(r['length_um']):.1f} &micro;m &middot; "
            f"picture {r['after_picture']}</h2><img src='{cf}' alt='before / after crop'><img src='{lf}' alt='locator'></section>"
            for n, st, r, cf, lf in html)
        (dest / "index.html").write_text(
            "<!DOCTYPE html><html><head><meta charset='utf-8'><title>GNR Finder export</title><style>"
            "body{font-family:Segoe UI,sans-serif;background:#2b1f40;color:#eee;margin:24px}"
            "h1{color:#b8d0cc}h2{font-size:15px;color:#d9c9ee}section{margin:0 0 28px}"
            "img{max-width:100%;display:block;margin:6px 0;border-radius:6px}</style></head><body>"
            f"<h1>GNR Finder &ndash; {len(html)} lines</h1><p>Positions: marker + offset in &micro;m (x right, y down), "
            f"chip coordinates in gnr_list.csv (&micro;m from marker AA).</p>{items}</body></html>", encoding="utf-8")
    print(f"Done. Export: {dest}")


# ------------------------------------------------------------------------------------------------ main
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--before", required=True, help="output folder of the stitched BEFORE-growth map")
    ap.add_argument("--after", required=True, help="output folder of the stitched AFTER-growth map")
    ap.add_argument("--out", required=True, help="folder for the comparison results")
    ap.add_argument("--line-width-um", type=float, default=0.25,
                    help="typical width of a nanoribbon line (measured on a close-up: ~0.3 um FWHM)")
    ap.add_argument("--line-length-um", type=float, default=2.0, help="length over which the line filter averages")
    ap.add_argument("--anywhere", action="store_true", help="also report candidates outside hBN flakes (testing only)")
    ap.add_argument("--min-in-flake", type=float, default=0.7,
                    help="fraction of a GNR candidate that must lie inside an hBN flake")
    ap.add_argument("--marker-radius-um", type=float, default=14.0,
                    help="half size of the square around each marker that is never a flake / GNR (marker ~28 x 25 um)")
    ap.add_argument("--before-sigma", type=float, default=8.0,
                    help="a line is already there if the before map shows it with at least this significance (noise units, "
                         "averaged along the line)")
    ap.add_argument("--local-shift-um", type=float, default=1.5,
                    help="before map re-registered around every line by up to this much before the already-there check")
    ap.add_argument("--persist-tol-um", type=float, default=0.3,
                    help="a line counts as already there if the before map shows it within this distance")
    ap.add_argument("--edge-side-um", type=float, default=1.5, help="flake-border test: distance of the two side samples")
    ap.add_argument("--edge-step-ratio", type=float, default=99.0,
                    help="flake-border test: a line is a flake border if its two sides differ by more than this x its contrast")
    ap.add_argument("--edge-mask-um", type=float, default=3.0, help="flake-border test: flake mask checked this far to both sides")
    ap.add_argument("--min-length-um", type=float, default=3.0, help="shortest reported line")
    ap.add_argument("--min-total-um", type=float, default=8.0,
                    help="shortest reported line after joining its pieces (GNRs on chip 50: 13-26 um)")
    ap.add_argument("--min-sigma", type=float, default=6.0, help="weakest line contrast (x noise) that is reported")
    ap.add_argument("--max-sigma", type=float, default=60.0,
                    help="strongest line contrast (x noise) that is reported; brighter = flake rims, folds")
    ap.add_argument("--max-persistence", type=float, default=0.16,
                    help="drop a line if the before map already shows this fraction of its strength "
                         "(a pre-existing crack that got brighter after growth: ~0.3; new lines: ~0-0.1)")
    ap.add_argument("--min-checked-um", type=float, default=2.0,
                    help="a line counts as checked against the before map if this much of it lies where the before map has data")
    ap.add_argument("--threshold", type=float, default=4.5, help="detection threshold (noise units) of a new line")
    ap.add_argument("--low", type=float, default=2.5, help="lower threshold: how far a line is followed")
    ap.add_argument("--edge-ratio", type=float, default=1.0, help="ridge vs. step-edge test (smaller = stricter)")
    ap.add_argument("--search-um", type=float, default=40.0, help="max misplacement between the maps before fine alignment")
    ap.add_argument("--min-resp", type=float, default=0.06, help="min phase-correlation peak to trust a picture pair")
    ap.add_argument("--max-candidates", type=int, default=20000)
    ap.add_argument("--crops", type=int, default=300, help="write before/after crops for the best N candidates")
    ap.add_argument("--crop-um", type=float, default=8.0, help="half size of a crop")
    ap.add_argument("--workers", type=int, default=0, help="parallel pictures (0 = from CPU cores and free memory)")
    ap.add_argument("--parallel-sigma", type=float, default=5.0,
                    help="drop a line if the before map shows a parallel line within +-2 um this many x noise (0 = off)")
    ap.add_argument("--parallel-ratio", type=float, default=0.3,
                    help="... and at least this fraction of the after line's contrast")
    ap.add_argument("--max-step", type=float, default=1.2,
                    help="drop a line whose sides differ in brightness by more than this x its own contrast (0 = off)")
    ap.add_argument("--keep-unchecked", action="store_true",
                    help="also report lines where the before map has no picture (cannot tell if they were there before)")
    ap.add_argument("--threads", action="store_true", help="search in threads instead of separate processes")
    ap.add_argument("--processes", action="store_true",
                    help="with automatic --workers: separate processes instead of threads (needs ~1.7 GB each)")
    ap.add_argument("--reuse-alignment", action="store_true", help="use alignment.csv from a previous run")
    ap.add_argument("--no-render", action="store_true", help="skip before_aligned.tif")
    ap.add_argument("--render-only", action="store_true",
                    help="only re-render before_aligned.tif (after the after map was re-rendered at another quality)")
    ap.add_argument("--pictures", help="only these after-pictures, e.g. 1-30,55 (testing)")
    ap.add_argument("--export", metavar="DIR", help="export the reviewed list (candidates.csv + review.csv in --out) to DIR")
    ap.add_argument("--export-which", choices=["gnr", "reviewed", "all"], default="gnr",
                    help="gnr = only lines marked as GNR; reviewed = GNR + unsure + not GNR; all = every candidate")
    ap.add_argument("--export-pictures", action="store_true", help="add a before/after crop and a locator picture per line")
    ap.add_argument("--other-maps-ok", action="store_true",
                    help="write into --out even if it holds the comparison of two other maps (their results are replaced)")
    return ap


# ------------------------------------------------------------------ which maps a results folder belongs to
MAPS_FILE = "maps.json"   # in --out: the before / after map folders this comparison belongs to (written first)


def _norm(p):
    return os.path.normcase(os.path.normpath(os.path.abspath(str(p)))) if p else ""


def _map_name(p):
    """Picture-folder name of a map folder (<pictures>\\_gnr_finder_map -> <pictures>), lower case."""
    q = Path(str(p).replace("\\", "/"))
    if q.name.lower() == "_gnr_finder_map":
        q = q.parent
    return q.name.lower()


def same_map(recorded, current):
    """True if a recorded map folder is the current one. Same path; or, when the recorded folder no longer exists
    (the folders were moved or the drive letter changed), the same picture-folder name."""
    if not recorded or not current:
        return not recorded and not current
    if _norm(recorded) == _norm(current):
        return True
    return not Path(recorded).exists() and _map_name(recorded) == _map_name(current)


def recorded_maps(out):
    """(before, after) map folders recorded in a results folder (maps.json, else compare_info.json), or None."""
    for name in (MAPS_FILE, "compare_info.json"):
        try:
            j = json.loads((Path(out) / name).read_text())
            return j.get("before", ""), j.get("after", "")
        except (OSError, ValueError, AttributeError):
            continue
    return None


def check_results_folder(args):
    """Refuse to overwrite the comparison of two other maps (on 10 Dec 2026 a Ch86 run went into the Ch84 results
    folder: its candidates and alignment were replaced, but the Ch84 review.csv stayed -> mismatched decisions).
    Then record which maps this folder belongs to, before anything else is written."""
    out = Path(args.out)
    rec = recorded_maps(out)
    if rec and not args.other_maps_ok and not (same_map(rec[0], args.before) and same_map(rec[1], args.after)):
        sys.exit(f"!! The results folder {out} holds the comparison of other maps:\n"
                 f"     before: {rec[0]}\n     after:  {rec[1]}\n"
                 "   Nothing was changed. Choose another results folder (GNR Finder picks one per chip by itself), "
                 "or add --other-maps-ok to replace those results.")
    out.mkdir(parents=True, exist_ok=True)
    if not rec or not (out / MAPS_FILE).exists() or args.other_maps_ok:
        (out / MAPS_FILE).write_text(json.dumps({"before": str(args.before), "after": str(args.after)}, indent=1))


def parse_ranges(s, n):
    out = set()
    for part in s.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a) - 1, int(b or a)))
    return sorted(i for i in out if 0 <= i < n)


# --- detection in separate processes: the line search is partly pure Python (piece analysis), which threads cannot
# run in parallel (Python's global lock); processes can. Each process opens the two maps itself.
_WK = {}


def _worker_init(before, after, argd, sigma_w):
    import argparse
    a = argparse.Namespace(**argd)
    B = Map(before, "before map")
    A = Map(after, "after map")
    for M_ in (A, B):          # small caches: each process works on a small block of neighbouring pictures at a time
        M_.cache = LRU(12 if M_ is A else BLOCK_BEFORE, M_._load)
        M_.fcache = LRU(12 if M_ is A else BLOCK_BEFORE, (lambda m: (lambda i: flake_mask(m.load(i), m.pix, texture=True)))(M_))
        M_.ecache = LRU(2 if M_ is A else 16, (lambda m: (lambda key: edge_map(m.load(key[0]), key[1])))(M_))
    _WK.update(A=A, B=B, args=a, bank=LineBank(sigma_w, a.sigma_l_px))


def _worker_job(job):
    i, js, corr, alpha = job
    a = _WK["args"]
    a.pair_fix = {}
    c, al = detect_tile(_WK["A"], _WK["B"], i, js, corr, _WK["bank"], a, alpha)
    return c, al, dict(a.pair_fix)


BLOCK = (2, 3)             # (columns, rows) of after pictures searched one after the other by one worker process
BLOCK_BEFORE = 20          # before pictures such a block overlaps (kept in the process' cache)


def _worker_block(jobs):
    """Several neighbouring after pictures (deferred alpha test, see detect_tile): [(i, cands, alpha, pair fixes)]."""
    a = _WK["args"]
    out = []
    for i, js, corr in jobs:
        a.pair_fix = {}
        c, al = detect_tile(_WK["A"], _WK["B"], i, js, corr, _WK["bank"], a, 1.0, defer=True)
        out.append((i, c, al, dict(a.pair_fix)))
    return out


def blocks_of(tiles, cols, bw, bh):
    """Pictures grouped into blocks of bw x bh neighbours (scan grid), blocks in reading order."""
    g = {}
    for i in tiles:
        r, c = divmod(i, cols)
        g.setdefault((r // bh, c // bw), []).append(i)
    return [g[k] for k in sorted(g)]


FIRST_CHUNK = 16
THREAD_BASE_GB = 1.6
THREAD_GB = 0.25


def free_memory_gb():
    """Available physical memory in GB (None if unknown)."""
    try:
        if os.name == "nt":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.ullAvailPhys / 1e9
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) / 1e6
    except Exception:
        pass
    return None


def auto_workers():
    """As many pictures in parallel as there are cores (one left for the rest of the PC), but only as many as the free
    memory allows (~1.7 GB per process) - running out of memory makes everything much slower instead of faster."""
    return auto_parallel()[0]


def auto_parallel():
    """(pictures in parallel, use threads). Threads share one set of pictures and caches (~1.6 GB plus ~0.25 GB per
    picture in parallel); on the full Ch84 map they were faster than separate processes (search 1272 s vs 1667 s with 3
    in parallel) and used far less memory (each process needs ~1.7 GB). So threads are used, as many as there are cores
    (one left for the rest of the PC) and the free memory allows. Same results either way."""
    cores = max(1, min(12, (os.cpu_count() or 2) - 1))
    mem = free_memory_gb()
    if mem is None:
        return min(cores, 4), True
    n = max(1, min(cores, int((mem - THREAD_BASE_GB) / THREAD_GB)))
    print(f"  {mem:.1f} GB memory free: {n} pictures in parallel")
    return n, True


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.workers <= 0:
        args.workers, thr = auto_parallel()
        args.threads = (args.threads or thr) and not args.processes
    if args.export:
        export(args)
        return
    if args.render_only:
        args.reuse_alignment = True
        if not (Path(args.out) / "alignment.csv").exists():
            sys.exit("No alignment yet - run the comparison first.")
    check_results_folder(args)
    out = Path(args.out)
    B = Map(args.before, "before map")
    A = Map(args.after, "after map")
    print(f"before: {B.N} pictures, {B.pix * 1000:.1f} nm/px ({B.paths[0].parent})")
    print(f"after : {A.N} pictures, {A.pix * 1000:.1f} nm/px ({A.paths[0].parent})")
    args.sigma_l_px = args.line_length_um / A.pix
    sigma_w = max(0.7, args.line_width_um / A.pix / 2.0)
    bank = LineBank(sigma_w, args.sigma_l_px)
    tiles = parse_ranges(args.pictures, A.N) if args.pictures else list(range(A.N))

    # 1. which before pictures can see which after picture
    margin = args.search_um
    pairs_of = overlapping_pairs(A, B, margin)
    n_pairs = sum(len(v) for v in pairs_of.values())
    print(f"{n_pairs} (after, before) picture pairs that may overlap")

    # 2. fine alignment
    align_csv = out / "alignment.csv"
    meas = []
    if args.reuse_alignment and align_csv.exists():
        rows = list(csv.DictReader(open(align_csv)))
        eA = np.array([[float(r["eA_x"]), float(r["eA_y"])] for r in rows if r["map"] == "after"])
        eB = np.array([[float(r["eB_x"]), float(r["eB_y"])] for r in rows if r["map"] == "before"])
        meas = [(int(r["picture"]) - 1, int(r["before"]) - 1, np.array([float(r["eA_x"]), float(r["eA_y"])]), float(r["eB_x"]))
                for r in rows if r["map"] == "pair"]
        print("Reusing alignment.csv")
    else:
        print("Aligning the pictures of both maps ...", flush=True)
        todo = [(i, j) for i in range(A.N) for j in pairs_of[i] if overlap_um(A, i, B, j) > 0.05 * A.W * A.H * A.pix ** 2]
        done = 0

        def job(i):
            a_img = A.load(i)
            res = []
            for j in pairs_of[i]:
                if overlap_um(A, i, B, j) <= 0.05 * A.W * A.H * A.pix ** 2:
                    continue
                r = register_pair(A, i, B, j, a_img, args)
                if r is not None:
                    res.append((i, j, r[0] * A.pix, float(min(1.0, r[1] / 0.2))))
            return res

        rows_of = [list(range(r * A.cols, (r + 1) * A.cols)) for r in range(A.rows)]
        with ThreadPoolExecutor(args.workers) as ex:
            for r, idxs in enumerate(rows_of):
                for res in ex.map(job, idxs):
                    meas += res
                done += len(idxs)
                print(f"  aligned row {r + 1}/{A.rows} ({len(meas)} good pairs so far)", flush=True)
        print(f"  {len(meas)} / {len(todo)} picture pairs aligned by their content")
        eA, eB, res = solve_corrections(A.N, B.N, (A.rows, A.cols), (B.rows, B.cols), meas)
        if meas:
            mag = np.hypot(*(np.array([m[2] for m in meas]).T))
            print(f"  measured misplacement between the maps: median {np.median(mag):.1f} um, max {mag.max():.1f} um; "
                  f"agreement after the solve: median {np.median(np.abs(res)):.2f} um")
        else:
            print("  WARNING: no picture pair could be aligned by content - using the marker positions only")

        def _f(x):      # full precision: a re-run with --reuse-alignment must give exactly the same result
            return repr(float(x))

        with open(align_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["map", "picture", "before", "eA_x", "eA_y", "eB_x", "eB_y"])
            for i in range(A.N):
                w.writerow(["after", i + 1, "", _f(eA[i, 0]), _f(eA[i, 1]), "", ""])
            for j in range(B.N):
                w.writerow(["before", j + 1, "", "", "", _f(eB[j, 0]), _f(eB[j, 1])])
            for i, j, d, q in meas:     # direct measurements (um): picture pair, shift, quality
                w.writerow(["pair", i + 1, j + 1, _f(d[0]), _f(d[1]), _f(q), ""])
    # placement of before picture j in after picture i: the direct measurement where the pair has structure,
    # else the smooth model (empty substrate - nothing to compare there anyway)
    corr_of = {i: {j: (eB[j] - eA[i]) / A.pix for j in pairs_of[i]} for i in range(A.N)}
    n_bad = 0
    for i, j, d, q in meas:
        # a direct measurement is more precise than the smooth solution, but only if it agrees with it
        # (a picture pair can lock onto a wrong, similar-looking structure)
        if np.hypot(*(np.asarray(d) - (eB[j] - eA[i]))) <= 2.0:
            corr_of[i][j] = np.asarray(d) / A.pix
        else:
            n_bad += 1
    if meas:
        print(f"  {len(meas) - n_bad} picture-pair measurements used directly, {n_bad} disagreed with the whole-map solution")
    tick("alignment")

    fixes_csv = out / "pair_fixes.csv"
    args.pair_fix = {}

    args.corr_whole = {}

    def apply_pair_fixes():
        for (i, j), c in args.pair_fix.items():
            if c is None and (i, j) not in args.corr_whole and corr_of[i].get(j) is not None:
                args.corr_whole[(i, j)] = corr_of[i][j]     # kept to fill holes in before_aligned.tif (display only)
            corr_of[i][j] = c

    if args.render_only:   # map quality changed: new mosaic coordinates for the candidates + new aligned before map
        if fixes_csv.exists():
            for r in csv.DictReader(open(fixes_csv)):
                v = None if r["dx_px"] == "" else np.array([float(r["dx_px"]), float(r["dy_px"])])
                args.pair_fix[(int(r["picture"]) - 1, int(r["before"]) - 1)] = v
            apply_pair_fixes()
        f = out / "candidates.csv"
        mos = A.info["mosaic"]
        if f.exists():
            rows = list(csv.DictReader(open(f)))
            for r in rows:
                i = int(r["after_picture"]) - 1
                r["mosaic_x"] = f"{(A.P[i, 0] + float(r['x_in_picture']) - mos['p_min'][0]) * mos['scale'] - mos['crop'][0]:.1f}"
                r["mosaic_y"] = f"{(A.P[i, 1] + float(r['y_in_picture']) - mos['p_min'][1]) * mos['scale'] - mos['crop'][1]:.1f}"
            if rows:
                with open(f, "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)
        print("Rendering the before map aligned to the after map ...", flush=True)
        render_before_aligned(A, B, pairs_of, corr_of, out, args)
        tick("before_aligned.tif")
        print("Done.")
        return

    # 3. detection
    print(f"Looking for new GNRs in {len(tiles)} after-pictures ({args.workers} in parallel) ...", flush=True)
    cands, alphas = [], []
    alpha_ref = [1.0]

    # pictures with the most structure first: they give the after/before contrast ratio used for the others
    def structure(i):
        x = cv2.resize(ss.load_gray(A.paths[i]), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        bp = bandpass(x, 1.0, 6.0)
        return float(np.percentile(np.abs(bp), 99.5) / (robust_sigma(bp) + 1e-9))

    with ThreadPoolExecutor(args.workers) as ex:
        st = list(ex.map(structure, tiles))
    # always the 16 best pictures (as in all runs so far with up to 8 workers): the result must not depend on how many
    # pictures run in parallel, which follows the free memory of the PC
    first = [tiles[k] for k in np.argsort(st)[::-1][:FIRST_CHUNK]]
    fs = set(first)
    rest = [i for i in tiles if i not in fs]
    chunks = [first] + [rest[k:k + A.cols] for k in range(0, len(rest), A.cols)]
    use_proc = args.workers > 1 and not getattr(args, "threads", False)
    # every picture is searched without waiting for the others; the contrast ratio alpha is applied afterwards, in the
    # order of `chunks`: a picture without enough shared ridges of its own gets the median alpha of all pictures in the
    # chunks before its own (as when the chunks were searched one after the other)
    found = {}
    n_done = [0, 0]

    def got(i, c, al, fixes):
        found[i] = (c, al)
        if fixes:
            args.pair_fix.update(fixes)
        n_done[0] += 1
        n_done[1] += len(c)
        if n_done[0] % A.cols == 0 or n_done[0] == len(tiles):
            print(f"  searched {n_done[0]}/{len(tiles)} pictures, {n_done[1]} candidate pieces", flush=True)

    if use_proc:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        argd = {k: v for k, v in vars(args).items() if k not in ("pair_fix", "debug_maps")}
        with ProcessPoolExecutor(args.workers, initializer=_worker_init,
                                 initargs=(str(Path(args.before).resolve()), str(Path(args.after).resolve()), argd,
                                           bank.sigma_w)) as ex:
            futs = [ex.submit(_worker_block, [(i, pairs_of[i], {j: corr_of[i][j] for j in pairs_of[i]}) for i in blk])
                    for blk in blocks_of(tiles, A.cols, *BLOCK)]
            for f in as_completed(futs):
                for i, c, al, fixes in f.result():
                    got(i, c, al, fixes)
    else:
        def djob(i):
            return detect_tile(A, B, i, pairs_of[i], corr_of[i], bank, args, 1.0, defer=True)

        with ThreadPoolExecutor(max(1, args.workers)) as ex:   # neighbouring pictures at the same time: shared caches
            for i, (c, al) in zip(tiles, ex.map(djob, tiles)):
                got(i, c, al, None)
    for n, chunk in enumerate(chunks):
        for i in chunk:
            c, al = found[i]
            cands += finish_candidates(c, al if al is not None else alpha_ref[0], args)
            if al is not None:
                alphas.append(al)
        if alphas:
            alpha_ref[0] = float(np.median(alphas))
        if n == 0:
            print(f"  after/before contrast ratio of shared ridges: {alpha_ref[0]:.2f} (from {len(alphas)} pictures)")
    # every pair of a searched after picture is in pair_fix (shared shift); unchanged = kept at the whole-map placement
    n_kept = sum(1 for (i, j), c in args.pair_fix.items()
                 if c is not None and corr_of[i][j] is not None and np.hypot(*(np.asarray(c) - corr_of[i][j])) < 1e-3)
    apply_pair_fixes()
    with open(fixes_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["picture", "before", "dx_px", "dy_px"])     # empty = before picture left out (did not match)
        for (i, j), c in sorted(args.pair_fix.items()):
            w.writerow([i + 1, j + 1, "" if c is None else f"{c[0]:.2f}", "" if c is None else f"{c[1]:.2f}"])
    n_fix = sum(1 for v in args.pair_fix.values() if v is not None)
    n_drop = sum(1 for v in args.pair_fix.values() if v is None)
    print(f"  picture pairs moved by the shared local correction: {n_fix - n_kept}; unchanged: {n_kept}; "
          f"left out because they did not match: {n_drop}")
    tick("detection")

    # 4. pairs, chip coordinates, de-duplication, ranking
    by_tile = {}
    for c in cands:
        by_tile.setdefault(c["tile"], []).append(c)
    for lst in by_tile.values():
        pairs_in(lst, A.pix)
    pitch = A.info.get("pitch_um", 200.0)
    nm = max(A.rows, A.cols)
    mos = A.info["mosaic"]
    for c in cands:
        i = c["tile"]
        X, Y = A.tl_um(i) + (np.array([c["cx"], c["cy"]]) + 0.5) * A.pix
        c["chip"] = (float(X), float(Y))
        mc, mr = int(np.clip(round(X / pitch), 0, nm - 1)), int(np.clip(round(Y / pitch), 0, nm - 1))
        c["marker"] = ss.label_of(mr, mc, A.info.get("label_order", "rowcol"))
        c["mdx"], c["mdy"] = X - mc * pitch, Y - mr * pitch
        fx = (A.P[i, 0] + c["cx"] - mos["p_min"][0]) * mos["scale"] - mos["crop"][0]
        fy = (A.P[i, 1] + c["cy"] - mos["p_min"][1]) * mos["scale"] - mos["crop"][1]
        c["mosaic"] = (float(fx), float(fy))
        c["length_um"] = c["len_px"] * A.pix
        # lines where the before map has no picture cannot be checked -> listed, but far below the verified ones
        # long, straight, clearly new lines first (GNRs: 10-17 um; most other new lines are short)
        c["score"] = c["mean"] * c["length_um"] * (1.5 if c["partner"] is not None else 1.0) \
            * (1.0 if c["checked"] else 0.1) * (1.0 if c["aligned"] else 0.05) \
            * (1.0 if c["in_flake"] >= 0.5 or args.anywhere else 0.1)      # GNRs grow inside the flakes
    # whole-line criteria, tuned on the reviewed list of chip 50 (10 GNRs, 149 not GNRs): every GNR was >= 13 um
    # long with a contrast of ~20-53 x noise (default line width); shorter / fainter lines were never GNRs
    n0 = len(cands)
    cands = [c for c in cands if c["length_um"] >= args.min_total_um and args.min_sigma <= c["after_sigma"] <= args.max_sigma]
    print(f"  {n0 - len(cands)} lines dropped by total length (< {args.min_total_um:g} um) or contrast "
          f"(outside {args.min_sigma:g}-{args.max_sigma:g} x noise)")
    cands.sort(key=lambda c: -c["score"])
    kept = []
    for c in cands:
        dup = False
        for k in kept:
            if abs(k["chip"][0] - c["chip"][0]) < 1.5 and abs(k["chip"][1] - c["chip"][1]) < 1.5 \
                    and abs((k["angle"] - c["angle"] + 90) % 180 - 90) < 15:
                dup = True
                break
        if not dup:
            kept.append(c)
        if len(kept) >= args.max_candidates:
            break
    ids = {id(c): n + 1 for n, c in enumerate(kept)}
    with open(out / "candidates.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "score", "after_sigma", "before_strength", "length_um", "angle_deg", "pair_with", "before_coverage",
                    "after_picture", "after_file", "x_in_picture", "y_in_picture", "before_pictures",
                    "chip_x_um", "chip_y_um", "near_marker", "dx_um", "dy_um", "mosaic_x", "mosaic_y", "aligned", "in_flake",
                    "checked"])
        for n, c in enumerate(kept, 1):
            pw = ids.get(id(c["partner"]), "") if c["partner"] is not None else ""
            w.writerow([n, f"{c['score']:.2f}", f"{c['after_sigma']:.1f}",
                        "" if c["persist"] != c["persist"] else f"{c['persist']:.2f}", f"{c['length_um']:.2f}",
                        f"{c['angle']:.0f}", pw, f"{c['before_cover']:.2f}", c["tile"] + 1, A.paths[c["tile"]].name,
                        f"{c['cx']:.1f}", f"{c['cy']:.1f}", ";".join(str(j + 1) for j in c["befores"]),
                        f"{c['chip'][0]:.2f}", f"{c['chip'][1]:.2f}", c["marker"], f"{c['mdx']:.1f}", f"{c['mdy']:.1f}",
                        f"{c['mosaic'][0]:.1f}", f"{c['mosaic'][1]:.1f}", int(c["aligned"]), int(c["in_flake"] >= 0.5),
                        int(c["checked"])])
    n_pair = sum(1 for c in kept if c["partner"] is not None)
    print(f"  {len(kept)} GNR candidates ({n_pair} in parallel pairs) -> candidates.csv")

    cdir = out / "crops"
    cdir.mkdir(exist_ok=True)
    for old in cdir.glob("*.png"):
        old.unlink()
    for n, c in enumerate(kept[:args.crops], 1):
        title = (f"#{n}  {c['marker']} {c['mdx']:+.1f}/{c['mdy']:+.1f} um   score {c['score']:.1f}   "
                 f"{c['length_um']:.1f} um   picture {c['tile'] + 1}" + ("   PAIR" if c["partner"] is not None else "")
                 + ("   (not in before map)" if not c["checked"] else "")
                 + ("   (ALIGNMENT UNCERTAIN)" if not c["aligned"] else "")
                 + ("   (outside flakes)" if c["in_flake"] < 0.5 else ""))
        crop_png(cdir / f"{n:04d}.png", A, B, c, corr_of[c["tile"]], args, title)
    print(f"  wrote {min(len(kept), args.crops)} before/after crops to {cdir}")
    tick("candidates + crops")

    if not args.no_render:
        # before_aligned.tif depends only on the two maps and the alignment: when they are unchanged since the last
        # run (e.g. "Search again" with other detection settings), the ~1.5 GB picture is not rendered again
        import hashlib
        h = hashlib.sha1()
        for M_ in (A, B):
            st = (M_.out / "mosaic.tif").stat() if (M_.out / "mosaic.tif").exists() else None
            h.update(repr((str(M_.out.resolve()), st.st_size if st else 0, int(st.st_mtime) if st else 0)).encode())
        h.update(repr(A.info["mosaic"]["scale"]).encode())
        for i in range(A.N):
            for j in sorted(corr_of[i]):
                v = corr_of[i][j]
                h.update(repr((i, j, None if v is None else (round(float(v[0]), 3), round(float(v[1]), 3)))).encode())
        key = h.hexdigest()
        kf = out / "before_aligned.key"
        if (out / "before_aligned.tif").exists() and kf.exists() and kf.read_text().strip() == key:
            print("Before map aligned to the after map: unchanged since the last run, kept", flush=True)
        else:
            print("Rendering the before map aligned to the after map ...", flush=True)
            if kf.exists():
                kf.unlink()
            render_before_aligned(A, B, pairs_of, corr_of, out, args)
            kf.write_text(key)
            tick("before_aligned.tif")
    info = {"before": str(Path(args.before).resolve()), "after": str(Path(args.after).resolve()),
            "after_mosaic": str((A.out / "mosaic.tif").resolve()), "scale": A.info["mosaic"]["scale"],
            "n_candidates": len(kept), "params": {k: v for k, v in vars(args).items() if isinstance(v, (int, float, str, bool))}}
    (out / "compare_info.json").write_text(json.dumps(info, indent=1))
    try:  # GNRs added by hand in the GUI (gnr_manual.py): back into the list, measured; corrected lines: marker
        import gnr_manual
        n_man = gnr_manual.put_back_manual(out)
        if n_man:
            print(f"  {n_man} GNR(s) added by hand put back into the list")
        gnr_manual.update_corrected(out, verbose=False)
    except Exception as e:  # never let this break a search
        print(f"Lines added by hand not put back: {e}")
    try:  # ML check (gnr_ml.py, trained on your G / X decisions): adds ml_prob, likely GNRs first
        import gnr_ml
        gnr_ml.score(out)
    except Exception as e:  # never let the ML step break a search
        print(f"ML check skipped: {e}")
    print(f"Done. See {out / 'candidates.csv'}, {cdir}, before_aligned.tif")


if __name__ == "__main__":
    main()
