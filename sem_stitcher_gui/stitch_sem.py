#!/usr/bin/env python3
"""
Stitch a SEM tile scan (default 26 columns x 39 rows = 1014 pictures; older maps 26 x 26) into one map, using the local
alignment markers (AA ... ZZ, 200 x 200 um grid) as absolute anchors.

Acquisition order (raster): picture 1 = row 0, col 0 ... picture 26 = row 0, col 25.
File names: 'name' = picture 1, 'name-1' = picture 2, ... 'name-1013' = picture 1014.

Pipeline
--------
1. Neighbour registration: phase correlation in the overlap, refined to sub-pixel
   accuracy with ECC (less blur in the overlaps).
2. Marker detection: template matching on background-flattened, slightly smoothed
   pictures. Detections are assigned to the 200 um marker lattice (AA..ZZ).
3. Guided marker search: pictures that got no marker are searched again at the
   positions where the lattice predicts a marker, with a relaxed threshold and
   also for markers that are partly cut off by the picture edge.
4. Robust global least squares (outlier matches are down-weighted) over all
   neighbour offsets and marker anchors.
5. Brightness equalisation: per-picture gain/offset solved from the overlaps
   (removes brightness steps/seams). Optional --flatfield removes a shading
   pattern that is the same in every picture.
6. Rendering with sub-pixel placement and a narrow feathered overlay,
   written as a compressed, tiled TIFF with zoom levels.

Usage
-----
  python stitch_sem.py --folder FOLDER --pick-template            # once, mouse
  python stitch_sem.py --folder FOLDER --template marker_template.png --out RESULT
  python stitch_sem.py ... --out RESULT --render-only --scale 1    # re-render only
  python stitch_sem.py ... --out RESULT --render-only --roi AA CC --scale 1

Requires: numpy, scipy, opencv-python, tifffile
"""
import argparse
import csv
import gc
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # hide harmless "Unknown field with tag ..." TIFF warnings
import cv2
import numpy as np
import tifffile

try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass

_T = [time.time()]


def tick(label):
    """Print how long the last stage took (helps to estimate the run time)."""
    now = time.time()
    print(f"  [{label}: {now - _T[0]:.0f} s]")
    _T[0] = now


STITCH_VERSION = 2   # 2: letter-free marker template + smooth stage model (maps of version 1 are re-stitched)
IMG_EXT = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}

# ============================== YOUR SETTINGS (edit here) ==============================
SCRIPT_DIR = Path(__file__).resolve().parent
FOLDER = r"C:\Users\nopa\Desktop\SEM stitch script\Chip50_lineinteg6"   # folder with the 676 pictures
OUT = str(SCRIPT_DIR / "result")                                           # results are written here
TEMPLATE = str(SCRIPT_DIR / "marker_template.png")                         # marker template (made by menu option 1)
ROWS, COLS = 39, 26     # default map: 26 columns x 39 rows (older maps: 26 x 26, read from the SEM files)
FOV_UM = 220.0     # field of view of one picture
STEP_UM = 200.0    # stage step between neighbouring pictures of a row
STEP_Y_UM = 400.0 / 3   # stage step between rows of the default 26 x 39 map (5200 um / 39)
PITCH_UM = 200.0   # marker spacing
# =======================================================================================


# --------------------------------------------------------------------------- io
def order_key(p):
    """'name' = picture 1, 'name-1' = picture 2, ...  (also 'name (1)', 'name_1')."""
    m = re.match(r"^(.*?)(?:[\s_\-]+(\d+)|\s*\((\d+)\))$", p.stem)
    if m and m.group(1):
        return (m.group(1).lower(), int(m.group(2) or m.group(3)) + 1)
    return (p.stem.lower(), 0)


def list_images(folder, n_expected):
    files = [p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXT]
    files.sort(key=order_key)
    if len(files) != n_expected:
        miss = missing_pictures(files, n_expected)
        sys.exit(f"Found {len(files)} images in {folder}, expected {n_expected}. "
                 + (f"Missing: {miss}. " if miss else "")
                 + "Check the folder (was the copy complete?) / --rows / --cols.")
    if len({order_key(p)[0] for p in files}) > 1:
        print("WARNING: file names do not share one base name - check the order below!")
    print("Picture order (first 3 / last 3):")
    for i in (0, 1, 2, n_expected - 3, n_expected - 2, n_expected - 1):
        print(f"  picture {i + 1:3d}: {files[i].name}")
    return files


def missing_pictures(files, n_expected):
    """Pictures 1..n_expected not in the folder, as file names ('name' = picture 1, 'name-1' = picture 2 ...)."""
    keys = [order_key(p) for p in files]
    if not keys:
        return ""
    base = max(set(k[0] for k in keys), key=[k[0] for k in keys].count)
    have = {k[1] for k in keys if k[0] == base}
    sep = next((m.group(1) for p in files if (m := re.match(r"^.*?([\s_\-]+)\d+$", p.stem))), "-")
    stem = next((m.group(1) for p in files if (m := re.match(r"^(.*?)[\s_\-]+\d+$", p.stem))), base)
    gone = [k for k in range(n_expected) if (k + 1 if k else 0) not in have]     # order_key: 'name-k' -> k + 1
    ext = files[0].suffix
    names = [(stem if k == 0 else f"{stem}{sep}{k}") + ext for k in gone]
    return ", ".join(names[:30]) + (f" ... ({len(names)} in all)" if len(names) > 30 else f" ({len(names)})") if names else ""


def read_stage_um(path):
    """Stage position (x, y) in um stored by the SEM (FEI / Thermo Fisher metadata), or None."""
    try:
        with tifffile.TiffFile(str(path)) as t:
            tags = t.pages[0].tags
            for name in ("FEI_HELIOS", "FEI_SFEG"):
                if name in tags:
                    st = tags[name].value.get("Stage", {})
                    if "StageX" in st and "StageY" in st:
                        return float(st["StageX"]) * 1e6, float(st["StageY"]) * 1e6
    except Exception:
        pass
    return None


def stage_steps(paths, cols):
    """(step along a row, step between rows) in um from the stage positions in the SEM files, or None."""
    pos = [q for q in (read_stage_um(p) for p in paths[:2 * cols + 2]) if q]
    if len(pos) < 4:
        return None
    sx = [abs(b[0] - a[0]) for a, b in zip(pos, pos[1:]) if abs(b[1] - a[1]) < 5 and 5 < abs(b[0] - a[0]) < 1000]
    sy = [abs(b[1] - a[1]) for a, b in zip(pos, pos[1:]) if 5 < abs(b[1] - a[1]) < 1000]
    if not sx or not sy:
        return None
    sx, sy = float(np.median(sx)), float(np.median(sy))
    return (sx, sy) if 20 < sx < 2000 and 20 < sy < 2000 else None


def read_pixel_um(path):
    """Pixel size (um) stored by the SEM in the TIFF (FEI / Thermo Fisher metadata), or None."""
    try:
        with tifffile.TiffFile(str(path)) as t:
            tags = t.pages[0].tags
            for name in ("FEI_HELIOS", "FEI_SFEG"):
                if name in tags:
                    v = tags[name].value
                    for sec in ("Scan", "EScan"):
                        pw = v.get(sec, {}).get("PixelWidth")
                        if pw:
                            return float(pw) * 1e6
    except Exception:
        pass
    return None


def template_pixel_um(template):
    """Pixel size the marker template was cut at (saved next to it as <template>.txt), or None."""
    try:
        for l in Path(str(template) + ".txt").read_text().splitlines():
            if l.startswith("um_per_px="):
                return float(l.split("=", 1)[1])
    except (OSError, ValueError):
        pass
    return None


def load_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        sys.exit(f"Cannot read {path}")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY if img.shape[2] == 3 else cv2.COLOR_BGRA2GRAY)
    scale = 65535.0 if img.dtype == np.uint16 else 255.0
    return img.astype(np.float32) / scale


# ------------------------------------------------------------- picture skew
# The SEM pictures are slightly skewed / rotated against the stage and the chip (scan distortion, measured on Ch84 -
# Ch88: up to ~0.6 deg, i.e. ~10 px at the picture corners; the chip lattice also sits at a different small angle on
# every mount). Placing the pictures by translation only then cannot match the markers AND the overlaps at the same
# time: markers come out doubled. PIC_AFFINE (2 x 2, raw picture px -> stitched frame px, about the picture centre) is
# measured per map from the marker lattice (estimate_picture_affine) and applied to every picture before placing it.
PIC_AFFINE = None


def affine_matrix(A, W, H, shift=(0.0, 0.0)):
    """cv2 2x3 matrix: picture of W x H px, corrected with the 2x2 matrix A about its centre, then shifted."""
    A = np.asarray(A, np.float64)
    c = np.array([(W - 1) / 2.0, (H - 1) / 2.0])
    t = c - A @ c + np.asarray(shift, np.float64)
    return np.float32(np.hstack([A, t[:, None]]))


def correct_picture(img, A, border=cv2.BORDER_REPLICATE, flags=cv2.INTER_LINEAR):
    """Picture in the stitched frame (geometry only; same size, the few px pushed over the border are dropped)."""
    if A is None:
        return img
    H, W = img.shape[:2]
    return cv2.warpAffine(img, affine_matrix(A, W, H), (W, H), flags=flags, borderMode=border)


def correct_point(A, x, y, W, H):
    if A is None:
        return x, y
    c = np.array([(W - 1) / 2.0, (H - 1) / 2.0])
    q = np.asarray(A, np.float64) @ (np.array([x, y], np.float64) - c) + c
    return float(q[0]), float(q[1])


def load_geo(path):
    """Picture for position measurements (marker search): raw picture corrected with PIC_AFFINE."""
    return correct_picture(load_gray(path), PIC_AFFINE)


def estimate_picture_affine(dets, pairs, rows, cols, W, H, pitch_px):
    """PIC_AFFINE from the marker candidates (raw picture px) and the neighbour overlaps (raw px).
    The 200 um marker lattice is square: the vector from a marker to its right neighbour must be (pitch, 0) and to the
    one below (0, pitch). The right one is seen inside a single picture (or across a row neighbour), the one below
    across one or two picture rows (offset of the pictures from their overlaps). A = pitch * [h v]^-1.
    Returns (A or None, report)."""
    P = float(pitch_px)
    off = {(int(i), int(j)): np.array([dx, dy], np.float64) for i, j, dx, dy, q in pairs}
    pts = {i: np.array([(cx, cy) for cx, cy, s in l], np.float64) for i, l in dets.items() if l}
    hs, vs = [], []

    def collect(i, j, d, target, out):
        if i not in pts or j not in pts:
            return
        D = (d[None, None, :] + pts[j][None, :, :] - pts[i][:, None, :]).reshape(-1, 2)
        ok = np.hypot(D[:, 0] - target[0], D[:, 1] - target[1]) < 0.04 * P
        out.extend(D[ok])

    for i in pts:
        collect(i, i, np.zeros(2), (P, 0.0), hs)
    N = rows * cols
    for i in range(N):
        if i % cols < cols - 1 and (i, i + 1) in off:
            collect(i, i + 1, off[(i, i + 1)], (P, 0.0), hs)
        j1, j2 = i + cols, i + 2 * cols
        if (i, j1) in off:
            collect(i, j1, off[(i, j1)], (0.0, P), vs)
            if (j1, j2) in off:
                collect(i, j2, off[(i, j1)] + off[(j1, j2)], (0.0, P), vs)
    rep = {"h": len(hs), "v": len(vs)}
    if len(hs) < 8 or len(vs) < 8:
        return None, rep
    hs, vs = np.array(hs), np.array(vs)
    h, v = np.median(hs, 0), np.median(vs, 0)
    # second pass: only the sightings close to the first estimate (wrong marker candidates are far off)
    hs = hs[np.hypot(*(hs - h).T) < 6.0]
    vs = vs[np.hypot(*(vs - v).T) < 6.0]
    if len(hs) < 8 or len(vs) < 8:
        return None, rep
    h, v = np.median(hs, 0), np.median(vs, 0)
    A = P * np.linalg.inv(np.column_stack([h, v]))
    rep.update({"h_px": [round(float(x), 2) for x in h], "v_px": [round(float(x), 2) for x in v],
                "h_used": len(hs), "v_used": len(vs)})
    if np.abs(A - np.eye(2)).max() > 0.05:
        rep["rejected"] = "implausibly large"
        return None, rep
    corner = np.abs((A - np.eye(2)) @ np.array([W / 2.0, H / 2.0])).max()
    rep["corner_px"] = round(float(corner), 2)
    if corner < 0.5:
        return None, rep
    return A, rep


# 1/4-size copies of the pictures, made while they are read for the measuring pass anyway: the brightness model,
# the contrast stretch and the overview rendering (scale 0.25) then need no second / third pass over the files
SMALL_K = 4
_SMALL = {}


def keep_small(path, img):
    h, w = img.shape
    _SMALL[str(path)] = cv2.resize(img, (int(round(w / SMALL_K)), int(round(h / SMALL_K))), interpolation=cv2.INTER_AREA)


def small_of(path):
    """Cached 1/4-size picture, or None."""
    return _SMALL.get(str(path))


# ----------------------------------------------------------------- registration
def highpass(a, sigma=3.0):
    return a - cv2.GaussianBlur(a, (0, 0), sigma)


def refine_ecc(a, b, sx, sy):
    """Sub-pixel refinement of the shift (b = a shifted by (sx, sy)) with ECC. Returns (sx, sy, cc) or None."""
    h, w = a.shape
    f = int(min(4, max(1, np.sqrt(w * h / 4e5))))
    if f > 1:
        a = cv2.resize(a, (w // f, h // f), interpolation=cv2.INTER_AREA)
        b = cv2.resize(b, (w // f, h // f), interpolation=cv2.INTER_AREA)
    warp = np.array([[1, 0, sx / f], [0, 1, sy / f]], np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-5)
    try:
        cc, warp = cv2.findTransformECC(np.ascontiguousarray(a), np.ascontiguousarray(b), warp,
                                        cv2.MOTION_TRANSLATION, crit, None, 5)
    except cv2.error:
        return None
    return float(warp[0, 2]) * f, float(warp[1, 2]) * f, float(cc)


def register_pair(A, B, nom_dx, nom_dy, max_shift, min_resp, refine=True):
    """Measure pos_B - pos_A (pixels) around the nominal offset. Returns (dx, dy, quality) or None."""
    H, W = A.shape
    ox, oy = int(round(nom_dx)), int(round(nom_dy))
    ax0, ax1 = max(ox, 0), min(W, W + ox)
    ay0, ay1 = max(oy, 0), min(H, H + oy)
    w, h = ax1 - ax0, ay1 - ay0
    if w < 32 or h < 32:
        return None
    bx0, by0 = ax0 - ox, ay0 - oy
    a = highpass(A[ay0:ay1, ax0:ax1])
    b = highpass(B[by0:by0 + h, bx0:bx0 + w])
    win = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (sx, sy), resp = cv2.phaseCorrelate(a, b, win)
    if resp < min_resp:
        return None
    q = float(min(1.0, max(0.05, resp / 0.2)))
    if refine:
        r = refine_ecc(a, b, sx, sy)
        if r is not None and abs(r[0] - sx) < 4 and abs(r[1] - sy) < 4 and r[2] > 0.05:
            sx, sy = r[0], r[1]
            q = float(min(1.0, max(0.05, r[2] / 0.4)))
    dx, dy = ox - sx, oy - sy
    if abs(dx - nom_dx) > max_shift or abs(dy - nom_dy) > max_shift:
        return None
    return dx, dy, q


# ---------------------------------------------------------------------- markers
def lowpass(img, sigma):
    """Large-sigma Gaussian, computed on a down-sampled copy (fast)."""
    if sigma <= 6:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    k = max(2, int(sigma / 3))
    h, w = img.shape
    small = cv2.resize(img, (max(1, w // k), max(1, h // k)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def prep_match(img, a):
    """Suppress pixel noise and flatten the background before marker matching."""
    x = cv2.GaussianBlur(img, (0, 0), a.marker_blur) if a.marker_blur > 0 else img
    if a.marker_bg > 0:
        x = x - lowpass(x, a.marker_bg)
    return x


def subpixel_peak(res, x, y):
    dx = dy = 0.0
    if 0 < x < res.shape[1] - 1:
        l, c, r = res[y, x - 1], res[y, x], res[y, x + 1]
        den = l - 2 * c + r
        dx = 0.5 * (l - r) / den if den != 0 else 0.0
    if 0 < y < res.shape[0] - 1:
        u, c, d = res[y - 1, x], res[y, x], res[y + 1, x]
        den = u - 2 * c + d
        dy = 0.5 * (u - d) / den if den != 0 else 0.0
    return float(np.clip(dx, -1, 1)), float(np.clip(dy, -1, 1))


def detect_markers(img_p, tmpl_p, thr, min_dist, max_n=8, coarse=1):
    """Template search in the whole picture. coarse=2: search at half resolution (4x faster), position refined
    afterwards by the caller if needed (accuracy ~1 px)."""
    if coarse > 1:
        f = 1.0 / coarse
        small = cv2.resize(img_p, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        ts = cv2.resize(np.asarray(tmpl_p), None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        if getattr(tmpl_p, "mask", None) is not None:
            ts = MarkerTemplate(ts, cv2.resize(tmpl_p.mask, (ts.shape[1], ts.shape[0]), interpolation=cv2.INTER_AREA) > 0.5)
        out = detect_markers(small, ts, thr, min_dist * f, max_n)
        return [((x + 0.5) * coarse - 0.5, (y + 0.5) * coarse - 0.5, s) for x, y, s in out]
    th, tw = tmpl_p.shape
    # pad by half a template so markers that are partly cut off by the picture edge can be found too
    ph, pw = th // 2, tw // 2
    if getattr(tmpl_p, "mask", None) is not None:
        padded = cv2.copyMakeBorder(img_p, ph, ph, pw, pw, cv2.BORDER_CONSTANT, value=0)
        valid = cv2.copyMakeBorder(np.ones(img_p.shape, np.float32), ph, ph, pw, pw, cv2.BORDER_CONSTANT, value=0)
        ncc, frac = masked_ncc(padded, valid, tmpl_p)
        res = np.where(frac >= 0.5, ncc - 0.25 * (1 - frac), -1.0).astype(np.float32)
        img_p = padded
    else:
        img_p = cv2.copyMakeBorder(img_p, ph, ph, pw, pw, cv2.BORDER_CONSTANT, value=0)
        if img_p.shape[0] < th or img_p.shape[1] < tw:
            return []
        res = cv2.matchTemplate(img_p, tmpl_p, cv2.TM_CCOEFF_NORMED)
    res = np.nan_to_num(res)
    k = int(min_dist) | 1
    dil = cv2.dilate(res, np.ones((k, k), np.uint8))
    ys, xs = np.nonzero((res >= thr) & (res >= dil))
    out = []
    for y, x in zip(ys, xs):
        dx, dy = subpixel_peak(res, x, y)
        out.append((x + dx + (tw - 1) / 2 - pw, y + dy + (th - 1) / 2 - ph, float(res[y, x])))
    out.sort(key=lambda t: -t[2])
    return out[:max_n]


def label_of(mr, mc, order):
    a, b = (mr, mc) if order == "rowcol" else (mc, mr)
    return chr(65 + a) + chr(65 + b)


def idx_of(label, order):
    a, b = ord(label[0].upper()) - 65, ord(label[1].upper()) - 65
    return (a, b) if order == "rowcol" else (b, a)  # (mr, mc)


def lattice_origin(dets, nomx, nomy, pitch_px, mr0, mc0, cols):
    """Origin of the marker lattice in the frame of picture 1, from the lattice phase of the markers seen in the
    first pictures. The first marker (e.g. AA) is assumed to lie within -0.25 .. +0.75 pitch of the upper-left
    corner of picture 1, so it also works when drift has pushed AA (partly) out of picture 1."""
    pts = [(nomx[i] + cx, nomy[i] + cy) for i, lst in dets.items()
           if i // cols < 3 and i % cols < 3 for cx, cy, _ in lst]
    if not pts:
        return -mc0 * pitch_px, -mr0 * pitch_px, False

    def phase(v):
        ang = np.asarray(v) / pitch_px * 2 * np.pi
        m = np.angle(np.mean(np.exp(1j * ang))) / (2 * np.pi) * pitch_px
        return (m + 0.25 * pitch_px) % pitch_px - 0.25 * pitch_px

    return (phase([p[0] for p in pts]) - mc0 * pitch_px,
            phase([p[1] for p in pts]) - mr0 * pitch_px, True)


def masked_ncc(win, wm, tmpl):
    """Normalised cross-correlation of tmpl over win that only uses pixels where wm == 1 (and where the template's
    own mask is 1), so a marker that is cut by the picture / map border is compared on its visible part only.
    Returns (ncc, visible_fraction) maps."""
    tm = tmask_of(tmpl)
    tp = np.asarray(tmpl, np.float32) * tm
    win = np.asarray(win, np.float32)
    wm = np.asarray(wm, np.float32)
    cc = lambda im, k: cv2.matchTemplate(im, k, cv2.TM_CCORR)
    wi = win * wm
    N = cc(wm, tm)
    SI, SII = cc(wi, tm), cc(win * wi, tm)
    ST, STT, SIT = cc(wm, tp), cc(wm, tp * tp), cc(wi, tp)
    Nn = np.maximum(N, 1.0)
    den = np.sqrt(np.maximum(SII - SI * SI / Nn, 1e-9) * np.maximum(STT - ST * ST / Nn, 1e-9))
    frac = N / float(tm.sum())
    return np.where(frac >= 0.3, (SIT - SI * ST / Nn) / den, -1.0), frac


def best_masked(win, wm, tmpl_p, thr):
    """Best position of the template in a window (partly cut markers allowed). Returns (x, y, score) or None.
    The score of a partly visible marker has to be higher (penalty 0.25 x hidden fraction)."""
    ncc, frac = masked_ncc(win, wm, tmpl_p)
    adj = ncc - 0.25 * (1 - frac)
    yy, xx = np.unravel_index(np.argmax(adj), adj.shape)
    if adj[yy, xx] < thr:
        return None
    dx, dy = subpixel_peak(adj, xx, yy)
    return xx + dx, yy + dy, float(ncc[yy, xx])


def guided_markers(paths, idxs, tmpl_p, px, py, orgx, orgy, pitch_px, nm, W, H, a, have, ring=False):
    """Search every lattice marker predicted inside a picture (incl. partly cut-off ones)
    in a small window with a relaxed threshold."""
    th, tw = tmpl_p.shape
    tol = a.guided_tol_um / a.pixel_um
    pad = int(tol + max(th, tw)) + 2
    new = {}
    for n, i in enumerate(idxs):
        img = prep_match(load_geo(paths[i]), a)
        padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        valid = np.zeros_like(padded)
        valid[pad:pad + H, pad:pad + W] = 1
        mcs = range(max(0, int(np.ceil((px[i] - orgx) / pitch_px))), min(nm, int(np.ceil((px[i] - orgx + W) / pitch_px))))
        mrs = range(max(0, int(np.ceil((py[i] - orgy) / pitch_px))), min(nm, int(np.ceil((py[i] - orgy + H) / pitch_px))))
        for mr in mrs:
            for mc in mcs:
                if (mr, mc) in have.get(i, ()):
                    continue
                if ring and not (mr in (0, nm - 1) or mc in (0, nm - 1)):
                    continue
                cx, cy = orgx + mc * pitch_px - px[i], orgy + mr * pitch_px - py[i]
                x0 = int(round(cx - tol - (tw - 1) / 2)) + pad
                y0 = int(round(cy - tol - (th - 1) / 2)) + pad
                win = padded[y0:y0 + int(2 * tol) + th + 1, x0:x0 + int(2 * tol) + tw + 1]
                if win.shape[0] < th + 2 or win.shape[1] < tw + 2:
                    continue
                hit = best_masked(win, valid[y0:y0 + win.shape[0], x0:x0 + win.shape[1]], tmpl_p, a.guided_thr)
                if hit is None:
                    continue
                new.setdefault(i, []).append((x0 - pad + hit[0] + (tw - 1) / 2, y0 - pad + hit[1] + (th - 1) / 2, hit[2]))
        if (n + 1) % 50 == 0:
            print(f"  guided search {n + 1}/{len(idxs)}", flush=True)
    return new


class MarkerTemplate(np.ndarray):
    """Template image with a .mask (1 = compare this pixel, 0 = ignore it)."""

    def __new__(cls, img, mask):
        obj = np.ascontiguousarray(img, np.float32).view(cls)
        obj.mask = np.ascontiguousarray(mask, np.float32)
        return obj

    def __array_finalize__(self, obj):
        self.mask = getattr(obj, "mask", None)


def tmask_of(tmpl):
    m = getattr(tmpl, "mask", None)
    return m if m is not None and m.shape == tmpl.shape else np.ones(tmpl.shape, np.float32)


def _sym_centre(p, lo, hi):
    """Centre of the most symmetric bright structure in a 1-D profile (the two bright edges of a cross arm)."""
    p = np.asarray(p, np.float64)
    p = p - np.median(p)
    p[p < 0] = 0
    c = np.convolve(p, p)                      # peaks at 2 x centre of symmetry
    lo2, hi2 = 2 * lo, 2 * hi
    k = lo2 + int(np.argmax(c[lo2:hi2]))
    return k / 2.0, float(c[k] / (np.median(c[lo2:hi2]) + 1e-12))


def cross_template(tmpl):
    """Letter-free version of the marker template: only the cross is compared.
    Every marker has its own two letters (AA, AB, ... ZZ), so a template that contains the letters of ONE marker
    matches the others poorly and the search then picks flake edges instead. The cross arms are the same for all
    markers: the template keeps its pixels, but a mask restricts the comparison to two bands along the arms, and it
    is cropped symmetrically around the crossing point (so a detection = the cross centre).
    Returns (MarkerTemplate, info) or (tmpl, None) when no clear cross is found."""
    t = np.asarray(tmpl, np.float32)
    H, W = t.shape
    if H < 24 or W < 24:
        return t, None
    # the arms are long straight edges: per row, the MEDIAN over all columns of the vertical gradient is high only on
    # the two edges of the horizontal arm (letters / dirt cover just a part of a row); the same for the vertical arm
    sm = cv2.GaussianBlur(t, (0, 0), 1.0)
    gy = np.abs(cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3))
    gx = np.abs(cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3))
    rp = cv2.GaussianBlur(np.median(gy, 1).reshape(-1, 1).astype(np.float32), (0, 0), 1.0).ravel()
    cp = cv2.GaussianBlur(np.median(gx, 0).reshape(-1, 1).astype(np.float32), (0, 0), 1.0).ravel()
    cy, qy = _sym_centre(rp, int(0.2 * H), int(0.8 * H))
    cx, qx = _sym_centre(cp, int(0.2 * W), int(0.8 * W))
    if qy < 2.0 or qx < 2.0:
        return t, None
    cyi, cxi = int(round(cy)), int(round(cx))

    def half_width(p, c):
        """Half distance between the two bright edges of an arm (+ a small margin)."""
        c = int(round(c))
        p = np.asarray(p)
        base = np.median(p)
        thr = base + 0.35 * (p[max(0, c - 25):c + 26].max() - base)
        w = 3
        for d in range(1, 40):
            if c - d < 0 or c + d >= len(p):
                break
            if p[c - d] > thr or p[c + d] > thr:
                w = d
        return w + 3

    hy, hx = half_width(rp, cy), half_width(cp, cx)
    yy, xx = np.mgrid[0:H, 0:W]
    mask = ((np.abs(yy - cy) <= hy) | (np.abs(xx - cx) <= hx)).astype(np.float32)
    rx, ry = min(cxi, W - 1 - cxi), min(cyi, H - 1 - cyi)
    sl = (slice(cyi - ry, cyi + ry + 1), slice(cxi - rx, cxi + rx + 1))
    return MarkerTemplate(t[sl], mask[sl]), {"cx": cx, "cy": cy, "arm_half_width_px": (hx, hy)}


# ------------------------------------------------------------------- measuring
def n_workers():
    return max(1, min(8, (os.cpu_count() or 2) - 1))


def measure_all(paths, a, tmpl_p, step_px, step_y_px=None):
    """One pass over the scan, keeping only two rows in memory. Pictures of a row are loaded, searched for markers and
    registered with their neighbours in parallel (OpenCV releases the GIL, so threads use all cores)."""
    from concurrent.futures import ThreadPoolExecutor
    pairs, dets, prev = [], {}, None
    max_shift = a.max_shift_um / a.pixel_um
    coarse = 2 if getattr(tmpl_p, "mask", None) is not None else 1

    def load_detect(i):
        img = load_gray(paths[i])
        keep_small(paths[i], img)
        d = []
        if tmpl_p is not None:
            # all reasonable matches are kept as CANDIDATES; which of them are real markers is decided later
            # by their agreement with the smooth stage model (stage_model_solve)
            d = detect_markers(prep_match(img, a), tmpl_p, min(a.marker_thr, a.guided_thr), 0.6 * max(tmpl_p.shape),
                               max_n=6, coarse=coarse)
        return img, d

    with ThreadPoolExecutor(n_workers()) as ex:
        for r in range(a.rows):
            idx = [r * a.cols + c for c in range(a.cols)]
            res = list(ex.map(load_detect, idx))
            cur = [t[0] for t in res]
            for i, t in zip(idx, res):
                dets[i] = t[1]
            jobs = []
            for c in range(a.cols):
                i = r * a.cols + c
                if c > 0:
                    jobs.append((i - 1, i, cur[c - 1], cur[c], step_px, 0))
                if prev is not None:
                    jobs.append((i - a.cols, i, prev[c], cur[c], 0, step_px if step_y_px is None else step_y_px))
            for (i0, i1, A_, B_, nx, ny), m in zip(jobs, ex.map(
                    lambda j: register_pair(j[2], j[3], j[4], j[5], max_shift, a.min_resp, a.ecc), jobs)):
                if m:
                    pairs.append((i0, i1, *m))
            prev = cur
            print(f"  measured row {r + 1}/{a.rows}", flush=True)
    return pairs, dets


# -------------------------------------------------------------------- solving
def smooth_rows(grid):
    """Index triples (i-1, i, i+1) along the scan rows and columns: the stage error is smooth, so a picture
    without its own marker / overlap follows the drift of its neighbours (zero second difference)."""
    rows, cols = grid
    t = [(r * cols + c - 1, r * cols + c, r * cols + c + 1) for r in range(rows) for c in range(1, cols - 1)]
    t += [((r - 1) * cols + c, r * cols + c, (r + 1) * cols + c) for r in range(1, rows - 1) for c in range(cols)]
    return t


def solve_axis(N, nominal, pairs, anchors, org0, w_prior=0.01, grid=None, w_smooth=0.05):
    """Unknowns: delta_i (tile position minus nominal) and the marker-lattice origin.
    pairs  : (i, j, d, w)   pos_j - pos_i = d
    anchors: (i, m, g, w)   pos_i + m = org + g
    grid   : (rows, cols) -> weak smoothness of delta along rows/columns"""
    trip = smooth_rows(grid) if grid and N == grid[0] * grid[1] else []
    n_eq = len(pairs) + len(anchors) + N + 1 + len(trip)
    A = np.zeros((n_eq, N + 1))
    b = np.zeros(n_eq)
    k = 0
    for i0, i1, i2 in trip:
        A[k, i0], A[k, i1], A[k, i2] = w_smooth, -2 * w_smooth, w_smooth
        k += 1
    for i, j, d, w in pairs:
        A[k, j], A[k, i] = w, -w
        b[k] = w * (d - (nominal[j] - nominal[i]))
        k += 1
    for i, m, g, w in anchors:
        A[k, i], A[k, N] = w, -w
        b[k] = w * (g - m - nominal[i])
        k += 1
    for i in range(N):
        A[k, i] = w_prior
        k += 1
    A[k, N] = w_prior
    b[k] = w_prior * org0
    sol = np.linalg.solve(A.T @ A, A.T @ b)
    return nominal + sol[:N], sol[N]


def solve_robust(N, nominal, pairs, anchors, org0, iters=3, grid=None, w_prior=0.01):
    """Iteratively re-weighted least squares: bad matches / wrong marker sightings lose weight."""
    pairs, anchors = list(pairs), list(anchors)
    w0p, w0a = [t[3] for t in pairs], [t[3] for t in anchors]
    p, org = solve_axis(N, nominal, pairs, anchors, org0, grid=grid, w_prior=w_prior)
    for _ in range(iters):
        rp = np.array([(p[j] - p[i]) - d for i, j, d, _ in pairs])
        ra = np.array([(p[i] + m) - org - g for i, m, g, _ in anchors])
        r = np.abs(np.concatenate([rp, ra]))
        if r.size == 0:
            break
        c = max(1.0, 2.5 * 1.4826 * float(np.median(r)))
        pairs = [(i, j, d, w0 * min(1.0, c / max(abs(x), 1e-9))) for (i, j, d, _), w0, x in zip(pairs, w0p, rp)]
        anchors = [(i, m, g, w0 * min(1.0, c / max(abs(x), 1e-9))) for (i, m, g, _), w0, x in zip(anchors, w0a, ra)]
        p, org = solve_axis(N, nominal, pairs, anchors, org0, grid=grid, w_prior=w_prior)
    return p, org


def assign_markers(dets, px, py, orgx, orgy, pitch_px, nm, tol_px):
    """Assign every detection to its lattice marker using the current positions."""
    out = []
    for i, lst in dets.items():
        for cx, cy, s in lst:
            gx, gy = px[i] + cx - orgx, py[i] + cy - orgy
            mc, mr = int(round(gx / pitch_px)), int(round(gy / pitch_px))
            if not (0 <= mc < nm and 0 <= mr < nm):
                continue
            if np.hypot(gx - mc * pitch_px, gy - mr * pitch_px) > tol_px:
                continue
            out.append((i, cx, cy, mr, mc, s))
    return out


def global_solve(N, nomx, nomy, pairs, dets, orgx0, orgy0, pitch_px, nm, a):
    pw = [(i, j, dx, q) for i, j, dx, dy, q in pairs]
    ph = [(i, j, dy, q) for i, j, dx, dy, q in pairs]
    g = (a.rows, a.cols)
    px, orgx = solve_robust(N, nomx, pw, [], orgx0, grid=g)
    py, orgy = solve_robust(N, nomy, ph, [], orgy0, grid=g)
    assigned = []
    if any(dets.values()):
        for tol in (0.4, 0.15, 0.08, 0.08):
            assigned = assign_markers(dets, px, py, orgx, orgy, pitch_px, nm, tol * pitch_px)
            ax = [(i, cx, mc * pitch_px, a.anchor_weight) for i, cx, cy, mr, mc, s in assigned]
            ay = [(i, cy, mr * pitch_px, a.anchor_weight) for i, cx, cy, mr, mc, s in assigned]
            px, orgx = solve_robust(N, nomx, pw, ax, orgx0, grid=g)
            py, orgy = solve_robust(N, nomy, ph, ay, orgy0, grid=g)
    return px, py, orgx, orgy, assigned


def _poly(r, c, rows, cols):
    """Smooth stage-error model: 2nd-order polynomial of the (normalised) picture row and column."""
    r = np.asarray(r, np.float64) / max(rows - 1, 1) - 0.5
    c = np.asarray(c, np.float64) / max(cols - 1, 1) - 0.5
    return np.stack([np.ones_like(r), c, r, c * r, c * c, r * r], -1)


def _fit_poly(X, v, w=None):
    w = np.ones(len(v)) if w is None else w
    sw = np.sqrt(w)[:, None]
    return np.linalg.lstsq(X * sw, v * sw[:, 0], rcond=None)[0]


def _wrap(v, p):
    return (v + 0.5 * p) % p - 0.5 * p


def pixel_scale_from_markers(assigned, pitch_px):
    """(measured pitch / nominal pitch, number of pictures) from pictures that contain two horizontally (or
    vertically) neighbouring markers, or None."""
    by = {}
    for i, cx, cy, mr, mc, s in assigned:
        by.setdefault(i, {})[(mr, mc)] = (cx, cy)
    r = []
    for i, d in by.items():
        for (mr, mc), (cx, cy) in d.items():
            if (mr, mc + 1) in d:
                r.append(np.hypot(d[(mr, mc + 1)][0] - cx, d[(mr, mc + 1)][1] - cy) / pitch_px)
            if (mr + 1, mc) in d:
                r.append(np.hypot(d[(mr + 1, mc)][0] - cx, d[(mr + 1, mc)][1] - cy) / pitch_px)
    if len(r) < 3:
        return None
    r = np.array(r)
    med = float(np.median(r))
    r = r[np.abs(r - med) < 0.005]
    return (float(np.mean(r)), len(r)) if len(r) >= 3 else None


def stage_model_solve(N, nomx, nomy, pairs, dets, orgx0, orgy0, pitch_px, nm, a, paths=None, tmpl_p=None, W=0, H=0):
    """Robust positions from marker sightings that agree with a SMOOTH stage error.

    The stage error (picture position minus nominal grid) changes slowly over the scan: rotation, scale and a bit of
    curvature (measured on chip 50: < 1 um scatter around a 2nd-order polynomial). A wrong marker sighting (a flake
    edge or a crossing of two lines that looks like a cross) disagrees with that by tens of um, so:
      1. every candidate gives a stage error for its picture (modulo one marker pitch);
      2. candidates confirmed by candidates in neighbouring pictures (same error within a few um) are seeds;
      3. a 2nd-order polynomial is fitted robustly to the seeds -> every picture's predicted position;
      4. the markers are searched again in EVERY picture in a small window around the predicted position
         (partly cut-off markers too), and only sightings that agree with the model are used as anchors;
      5. final least squares: anchors + neighbour overlaps (only those that agree with the model), and the model as
         the prior for pictures without either - they can no longer be pulled away by a single bad match.
    Returns px, py, orgx, orgy, assigned (same as global_solve) and a small report dict."""
    rows, cols = a.rows, a.cols
    rr, cc = np.divmod(np.arange(N), cols)
    X = _poly(rr, cc, rows, cols)
    um = a.pixel_um
    cand = []          # (i, cx, cy, s, ddx, ddy)  ddx/ddy = implied stage error, wrapped to +-pitch/2
    for i, lst in dets.items():
        for cx, cy, s in lst:
            gx, gy = nomx[i] + cx - orgx0, nomy[i] + cy - orgy0
            cand.append((i, cx, cy, s, _wrap(-gx, pitch_px), _wrap(-gy, pitch_px)))
    rep = {"candidates": len(cand)}
    px, py = nomx.astype(np.float64).copy(), nomy.astype(np.float64).copy()
    if not cand:
        return px, py, orgx0, orgy0, [], rep
    C = np.array([[t[0], t[4], t[5]] for t in cand])
    ti = C[:, 0].astype(int)
    # 2. neighbour consensus (pictures up to 2 rows / columns away, error may differ by ~1 um per picture)
    votes = np.zeros(len(cand), int)
    by_tile = {}
    for k, i in enumerate(ti):
        by_tile.setdefault(i, []).append(k)
    for k, i in enumerate(ti):
        r0, c0 = divmod(i, cols)
        seen = set()
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                r1, c1 = r0 + dr, c0 + dc
                if (dr == 0 and dc == 0) or not (0 <= r1 < rows and 0 <= c1 < cols):
                    continue
                tol = (3.0 + 1.5 * max(abs(dr), abs(dc))) / um
                for j in by_tile.get(r1 * cols + c1, ()):
                    if np.hypot(_wrap(C[j, 1] - C[k, 1], pitch_px), _wrap(C[j, 2] - C[k, 2], pitch_px)) < tol:
                        seen.add(r1 * cols + c1)
                        break
        votes[k] = len(seen)
    need = 2 if (votes >= 2).sum() >= 12 else 1
    seed = votes >= need
    if seed.sum() < 6:                       # hardly any markers: fall back to the old solver
        rep["fallback"] = True
        p = global_solve(N, nomx, nomy, pairs, dets, orgx0, orgy0, pitch_px, nm, a)
        return (*p, rep)
    # common centre of the errors (circular mean), so the wrap-around cannot split the seeds
    ang = lambda v: np.angle(np.mean(np.exp(2j * np.pi * v / pitch_px))) / (2 * np.pi) * pitch_px
    cx0, cy0 = ang(C[seed, 1]), ang(C[seed, 2])
    ex = cx0 + _wrap(C[:, 1] - cx0, pitch_px)
    ey = cy0 + _wrap(C[:, 2] - cy0, pitch_px)
    keep = seed.copy()
    # 3. robust polynomial fit: the tolerance shrinks step by step, so a group of wrong sightings that agree among
    # themselves (e.g. the same flake feature in several pictures) cannot pull the model towards them
    for tol_um in (20.0, 12.0, 8.0, 5.0, 3.5, 2.5, 2.5):
        bx, by = _fit_poly(X[ti[keep]], ex[keep]), _fit_poly(X[ti[keep]], ey[keep])
        res = np.hypot(ex - X[ti] @ bx, ey - X[ti] @ by)
        new = (res < tol_um / um) & (seed | (res < 0.5 * tol_um / um))
        if new.sum() < 6:
            break
        keep = new
    bx, by = _fit_poly(X[ti[keep]], ex[keep]), _fit_poly(X[ti[keep]], ey[keep])
    res = np.hypot(ex - X[ti] @ bx, ey - X[ti] @ by)
    sig = 1.4826 * float(np.median(res[keep])) + 1e-9
    pred_x, pred_y = X @ bx, X @ by          # stage error per picture (px)
    rep["seeds"] = int(seed.sum())
    rep["model_scatter_um"] = round(sig * um, 2)

    def accept(i, cx, cy, s, tol_px):
        gx, gy = nomx[i] + cx - orgx0, nomy[i] + cy - orgy0
        mc, mr = int(round((gx + pred_x[i]) / pitch_px)), int(round((gy + pred_y[i]) / pitch_px))
        if not (0 <= mc < nm and 0 <= mr < nm):
            return None
        e = np.hypot(mc * pitch_px - gx - pred_x[i], mr * pitch_px - gy - pred_y[i])
        return (i, cx, cy, mr, mc, s, e) if e <= tol_px else None

    tol_acc = min(max(2.5 / um, 4.0 * sig), 5.0 / um)
    best = {}
    for i, cx, cy, s, _, _ in cand:
        t = accept(i, cx, cy, s, tol_acc)
        if t and ((t[0], t[3], t[4]) not in best or s > best[(t[0], t[3], t[4])][5]):
            best[(t[0], t[3], t[4])] = t
    rep["accepted_first_pass"] = len(best)
    # 4. guided search in every picture around the predicted marker positions (cut-off markers allowed)
    if paths is not None and tmpl_p is not None and a.guided != "off":
        th, tw = tmpl_p.shape
        tol = int(np.ceil(max(4.0 / um, 4.0 * sig))) + 2
        pad = tol + max(th, tw) + 2
        from concurrent.futures import ThreadPoolExecutor

        def search(i):
            found = []
            ppx, ppy = nomx[i] + pred_x[i], nomy[i] + pred_y[i]
            todo = []
            for mr in range(max(0, int(np.floor((ppy - orgy0 - th) / pitch_px))), min(nm, int(np.ceil((ppy - orgy0 + H + th) / pitch_px)) + 1)):
                for mc in range(max(0, int(np.floor((ppx - orgx0 - tw) / pitch_px))), min(nm, int(np.ceil((ppx - orgx0 + W + tw) / pitch_px)) + 1)):
                    cx, cy = orgx0 + mc * pitch_px - ppx, orgy0 + mr * pitch_px - ppy
                    # at least ~40 % of the marker inside the picture
                    # (markers already found are searched again: precise full-resolution position)
                    if -0.3 * tw <= cx <= W - 1 + 0.3 * tw and -0.3 * th <= cy <= H - 1 + 0.3 * th:
                        todo.append((mr, mc, cx, cy))
            if not todo:
                return found
            img = prep_match(load_geo(paths[i]), a)
            padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
            valid = np.zeros_like(padded)
            valid[pad:pad + H, pad:pad + W] = 1
            for mr, mc, cx, cy in todo:
                x0 = int(round(cx - tol - (tw - 1) / 2)) + pad
                y0 = int(round(cy - tol - (th - 1) / 2)) + pad
                if x0 < 0 or y0 < 0:
                    continue
                win = padded[y0:y0 + 2 * tol + th + 1, x0:x0 + 2 * tol + tw + 1]
                if win.shape[0] < th + 2 or win.shape[1] < tw + 2:
                    continue
                hit = best_masked(win, valid[y0:y0 + win.shape[0], x0:x0 + win.shape[1]], tmpl_p, a.guided_thr)
                if hit is None:
                    continue
                hx, hy = x0 - pad + hit[0] + (tw - 1) / 2, y0 - pad + hit[1] + (th - 1) / 2
                t = accept(i, hx, hy, hit[2], tol_acc)
                if t and t[3] == mr and t[4] == mc:
                    found.append(t)
            return found

        n_new = 0
        with ThreadPoolExecutor(n_workers()) as ex:
            for k, found in enumerate(ex.map(search, range(N))):
                for t in found:
                    n_new += (t[0], t[3], t[4]) not in best
                    best[(t[0], t[3], t[4])] = t
                if (k + 1) % 52 == 0:
                    print(f"  guided marker search {k + 1}/{N}", flush=True)
        rep["accepted_guided"] = n_new
    assigned = [t[:6] for t in best.values()]
    # refit the model with every accepted sighting (more anchors -> better prediction for the rest)
    if len(assigned) >= 6:
        ii = np.array([t[0] for t in assigned])
        ex = np.array([t[4] * pitch_px - (nomx[t[0]] + t[1] - orgx0) for t in assigned])
        ey = np.array([t[3] * pitch_px - (nomy[t[0]] + t[2] - orgy0) for t in assigned])
        bx, by = _fit_poly(X[ii], ex), _fit_poly(X[ii], ey)
        res = np.hypot(ex - X[ii] @ bx, ey - X[ii] @ by)
        sig = 1.4826 * float(np.median(res)) + 1e-9
        ok = res <= min(max(2.5 / um, 4.0 * sig), 5.0 / um)
        assigned = [t for t, o in zip(assigned, ok) if o]
        pred_x, pred_y = X @ bx, X @ by
        rep["model_scatter_um"] = round(sig * um, 2)
    # 5. final solve around the model
    mx, my = nomx + pred_x, nomy + pred_y
    ptol = max(2.0 / um, 3.0 * sig)
    good = [p for p in pairs if abs(p[2] - (mx[p[1]] - mx[p[0]])) < ptol and abs(p[3] - (my[p[1]] - my[p[0]])) < ptol]
    rep["pairs_used"] = f"{len(good)}/{len(pairs)}"
    pw = [(i, j, dx, q) for i, j, dx, dy, q in good]
    ph = [(i, j, dy, q) for i, j, dx, dy, q in good]
    ax = [(i, cx, mc * pitch_px, a.anchor_weight) for i, cx, cy, mr, mc, s in assigned]
    ay = [(i, cy, mr * pitch_px, a.anchor_weight) for i, cx, cy, mr, mc, s in assigned]
    g = (rows, cols)
    # the model is a strong prior (its scatter is ~1 um): overlaps only fine-tune the seams, they cannot add up
    # to a drift along a row
    wp = getattr(a, "model_weight", 0.3)
    px, orgx = solve_robust(N, mx, pw, ax, orgx0, grid=g, w_prior=wp)
    py, orgy = solve_robust(N, my, ph, ay, orgy0, grid=g, w_prior=wp)
    rep["anchored_pictures"] = len({t[0] for t in assigned})
    dev = np.hypot(px - mx, py - my) * um
    rep["max_dev_from_model_um"] = round(float(dev.max()), 2)
    return px, py, orgx, orgy, assigned, rep


# ------------------------------------------------------------ brightness / shading
def compute_flatfield(paths, a, size=64):
    """Shading pattern common to all pictures (mean of the normalised low-resolution pictures)."""
    acc = np.zeros((size, size), np.float64)
    sel = paths[::3]
    for p in sel:
        t = cv2.resize(load_gray(p), (size, size), interpolation=cv2.INTER_AREA).astype(np.float64)
        acc += t / max(t.mean(), 1e-6)
    S = cv2.GaussianBlur((acc / len(sel)).astype(np.float32), (0, 0), size / 16)
    return (S / S.mean()).astype(np.float32)


def _accumulate(Q, A, B, i, j, px, py, W, H, stride):
    dx, dy = int(round(px[j] - px[i])), int(round(py[j] - py[i]))
    ax0, ax1, ay0, ay1 = max(0, dx), min(W, W + dx), max(0, dy), min(H, H + dy)
    if ax1 - ax0 < 16 or ay1 - ay0 < 16:
        return
    a = A[ay0:ay1:stride, ax0:ax1:stride]
    b = B[ay0 - dy:ay1 - dy:stride, ax0 - dx:ax1 - dx:stride]
    xs = np.arange(ax0, ax1, stride, dtype=np.float32)
    ys = np.arange(ay0, ay1, stride, dtype=np.float32)
    one = np.ones((len(ys), len(xs)), np.float32)
    xi = ((xs + 0.5) / W - 0.5)[None, :] * one          # position inside picture i (-0.5..0.5)
    yi = ((ys + 0.5) / H - 0.5)[:, None] * one
    xj = ((xs - dx + 0.5) / W - 0.5)[None, :] * one     # same pixels, position inside picture j
    yj = ((ys - dy + 0.5) / H - 0.5)[:, None] * one
    V = np.stack([a, one, xi, yi, -b, -one, -xj, -yj], -1).reshape(-1, 8).astype(np.float64)
    idx = [4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3, 4 * j, 4 * j + 1, 4 * j + 2, 4 * j + 3]
    Q[np.ix_(idx, idx)] += V.T @ V / len(V)


def estimate_gains(paths, px, py, W, H, a, flat_up=None):
    """Per-picture brightness model  g*I + o + gx*x + gy*y  (contrast, brightness, slight shading across
    the picture) solved so that all overlaps agree. Returns an (N, 4) array [g, o, gx, gy]."""
    N = a.rows * a.cols
    Q = np.zeros((4 * N, 4 * N))
    means = np.zeros(N)
    stride = 2 if min(W, H) >= 1000 else 1
    use_small = all(small_of(p) is not None for p in paths)
    if use_small:                      # 1/4-size copies from the measuring pass (no second read of the files)
        k = SMALL_K
        sh0, sw0 = small_of(paths[0]).shape
        px, py, W, H, stride = np.asarray(px) / k, np.asarray(py) / k, sw0, sh0, 1
        flat_s = cv2.resize(flat_up, (sw0, sh0), interpolation=cv2.INTER_AREA) if flat_up is not None else None
    prev = None
    for r in range(a.rows):
        cur = []
        for c in range(a.cols):
            if use_small:
                img = small_of(paths[r * a.cols + c])
                if flat_s is not None:
                    img = img / flat_s
            else:
                img = load_gray(paths[r * a.cols + c])
                if flat_up is not None:
                    img = img / flat_up
            means[r * a.cols + c] = float(img[::8, ::8].mean())
            cur.append(img)
        for c in range(a.cols):
            i = r * a.cols + c
            if c > 0:
                _accumulate(Q, cur[c - 1], cur[c], i - 1, i, px, py, W, H, stride)
            if prev is not None:
                _accumulate(Q, prev[c], cur[c], i - a.cols, i, px, py, W, H, stride)
        prev = cur
        print(f"  brightness pass row {r + 1}/{a.rows}", flush=True)
    lam = np.tile([1e-2, 1e-2, 1e-1, 1e-1], N)
    th = np.linalg.solve(Q + np.diag(lam), lam * np.tile([1.0, 0.0, 0.0, 0.0], N))
    G = th.reshape(N, 4).copy()
    G[:, 0] = np.clip(G[:, 0], 0.4, 2.5)
    G /= G[:, 0].mean()
    G[:, 2:] = np.clip(G[:, 2:], -0.5, 0.5)
    G[:, 1] += means.mean() - (G[:, 0] * means + G[:, 1]).mean()  # keep the average brightness
    return G


def get_gains(paths, px, py, W, H, a, out, flat_up, fresh):
    f = out / "tile_gains.csv"
    if f.exists() and not fresh:
        rows = list(csv.DictReader(open(f)))
        if len(rows) == len(paths) and "grad_x" in rows[0]:
            return np.array([[float(r["gain"]), float(r["offset"]), float(r["grad_x"]), float(r["grad_y"])] for r in rows])
    print("Estimating per-picture brightness / contrast from the overlaps ...")
    G = estimate_gains(paths, px, py, W, H, a, flat_up)
    with open(f, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["index", "gain", "offset", "grad_x", "grad_y"])
        for i in range(len(G)):
            w.writerow([i + 1] + [f"{v:.5f}" for v in G[i]])
    print(f"  gain range {G[:, 0].min():.3f} .. {G[:, 0].max():.3f}")
    return G


MIN_STRETCH = 1.2   # narrowest contrast stretch (in even-brightness units) for maps drawn with even brightness


def get_contrast(paths, gains, flat_up, a, out, fresh):
    """Global linear contrast stretch (percentiles of a thumbnail sample) so the map uses the full 8-bit range."""
    f = out / "contrast.txt"
    if f.exists() and not fresh:
        try:
            lo, hi = map(float, f.read_text().split())
            if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                return lo, hi
        except ValueError:
            pass                                 # unreadable or NaN (e.g. from a NaN brightness model): measure again
    vals = []
    for i in range(0, len(paths), 4):
        img = small_of(paths[i])
        if img is not None:
            if flat_up is not None:
                img = img / cv2.resize(flat_up, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
        else:
            img = load_gray(paths[i])
            if flat_up is not None:
                img = img / flat_up
        st = max(1, min(img.shape) // 256)          # real pixels (no averaging), so the true extremes are seen
        t = img[::st, ::st]
        if gains is not None:
            g = gains[i]
            xs = np.linspace(-0.5, 0.5, t.shape[1], dtype=np.float32)
            ys = np.linspace(-0.5, 0.5, t.shape[0], dtype=np.float32)
            t = t * np.float32(g[0]) + np.float32(g[1]) + np.float32(g[2]) * xs[None, :] + np.float32(g[3]) * ys[:, None]
        vals.append(t[8:-8, 8:-8].ravel())
    lo, hi = np.nanpercentile(np.concatenate(vals), a.contrast_pct)
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi - lo < 1e-3:
        lo, hi = 0.0, 1.0
    if gains is not None and hi - lo < MIN_STRETCH:
        # a map with few bright features (Ch85 before: 0.92) was stretched much harder than the others (1.0-1.7):
        # the background noise and the charging halos looked too contrasty. Widen to MIN_STRETCH around the middle.
        c = (lo + hi) / 2
        lo, hi = c - MIN_STRETCH / 2, c + MIN_STRETCH / 2
    f.write_text(f"{lo} {hi}")
    print(f"  contrast stretch: {lo:.3f} .. {hi:.3f} -> 0 .. 1")
    return float(lo), float(hi)


def valid_window(px, py, W, H, a):
    """Largest rectangle (output px) that is covered by pictures everywhere - trims the ragged outer border."""
    s = a.scale
    sw, sh = int(round(W * s)), int(round(H * s))
    fx, fy = (px - px.min()) * s, (py - py.min()) * s
    c, r = np.arange(len(px)) % a.cols, np.arange(len(px)) // a.cols
    w = (int(np.ceil(fx[c == 0].max())), int(np.ceil(fy[r == 0].max())),
         int(np.floor((fx[c == a.cols - 1] + sw).min())), int(np.floor((fy[r == a.rows - 1] + sh).min())))
    return w if w[2] > w[0] + 16 and w[3] > w[1] + 16 else None


def canvas_markers(paths, px, py, assigned, W, H, pitch_px, nm, a):
    """Stitch a small, UNCROPPED overview canvas and look for the markers in it: a marker that is only half visible
    in each single picture (or cut by the border of the map) is whole / better visible in the stitched canvas.
    Returns ({(mr, mc): (X, Y, score)} in the picture frame (full-resolution px), canvas scale)."""
    tmpl = a.tmpl_img
    if tmpl is None or not assigned:
        return {}, 1.0
    px0, py0 = px.min(), py.min()
    sc = max(0.02, min(1.0, 96.0 / max(tmpl.shape), 6000.0 / max(px.max() - px0 + W, py.max() - py0 + H)))
    sw, sh = max(8, int(round(W * sc))), max(8, int(round(H * sc)))
    cw, ch = int(np.ceil((px.max() - px0) * sc)) + sw + 2, int(np.ceil((py.max() - py0) * sc)) + sh + 2
    fe = np.minimum.outer(ramp(sh), ramp(sw))
    fe = (fe / fe.max()).astype(np.float32)
    acc, wsum = np.zeros((ch, cw), np.float32), np.zeros((ch, cw), np.float32)
    print(f"Stitching a {cw} x {ch} px overview for the marker search ...")
    for i, path in enumerate(paths):
        img = cv2.resize(load_geo(path), (sw, sh), interpolation=cv2.INTER_AREA)
        img = (img - img.mean()) / (img.std() + 1e-6)          # similar brightness in every picture
        fx, fy = (px[i] - px0) * sc, (py[i] - py0) * sc
        ix, iy = int(fx), int(fy)
        M = np.float32([[1, 0, fx - ix], [0, 1, fy - iy]])
        wp = cv2.warpAffine(cv2.merge([img * fe, fe]), M, (sw + 1, sh + 1), flags=cv2.INTER_LINEAR)
        acc[iy:iy + sh + 1, ix:ix + sw + 1] += wp[..., 0]
        wsum[iy:iy + sh + 1, ix:ix + sw + 1] += wp[..., 1]
    valid = (wsum > 1e-3).astype(np.float32)
    canvas = np.where(valid > 0, acc / np.maximum(wsum, 1e-3), 0).astype(np.float32)
    t_small = cv2.resize(tmpl, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    b = argparse.Namespace(marker_blur=max(0.7, a.marker_blur * sc), marker_bg=a.marker_bg * sc)
    sp, tp = prep_match(canvas, b), prep_match(np.asarray(t_small), b)
    if getattr(tmpl, "mask", None) is not None:
        tp = MarkerTemplate(tp, cv2.resize(tmpl.mask, (tp.shape[1], tp.shape[0]), interpolation=cv2.INTER_AREA) > 0.5)
    ox = np.mean([px[i] + cx - mc * pitch_px for i, cx, cy, mr, mc, s_ in assigned])
    oy = np.mean([py[i] + cy - mr * pitch_px for i, cx, cy, mr, mc, s_ in assigned])
    to_frame = lambda u, v: ((u + 0.5) / sc - 0.5 + px0, (v + 0.5) / sc - 0.5 + py0)
    ok = lambda mr, mc: 0 <= mr < a.marker_rows and 0 <= mc < a.marker_cols
    found = {}
    for u, v, score in detect_markers(sp, tp, a.mosaic_thr, 0.6 * max(tp.shape), max_n=100000):
        X, Y = to_frame(u, v)
        mc, mr = int(round((X - ox) / pitch_px)), int(round((Y - oy) / pitch_px))
        if ok(mr, mc) and np.hypot(X - ox - mc * pitch_px, Y - oy - mr * pitch_px) <= 0.1 * pitch_px \
                and ((mr, mc) not in found or score > found[(mr, mc)][2]):
            found[(mr, mc)] = (X, Y, score)
    mx, my = 0.3 * tmpl.shape[1], 0.3 * tmpl.shape[0]
    expected = {(mr, mc) for mr in range(a.marker_rows) for mc in range(a.marker_cols)
                if px0 - mx <= ox + mc * pitch_px <= px0 + cw / sc + mx and py0 - my <= oy + mr * pitch_px <= py0 + ch / sc + my}
    # local search at the predicted position of the markers not found yet; the uncovered area outside the map is ignored
    th_, tw_ = tp.shape
    tol = max(3, int(a.guided_tol_um / a.pixel_um * sc))
    pad = tol + max(th_, tw_) + 2
    padded = cv2.copyMakeBorder(sp, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    vpad = cv2.copyMakeBorder(valid, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    for mr, mc in sorted(expected - set(found)):
        u, v = (ox + mc * pitch_px - px0 + 0.5) * sc - 0.5, (oy + mr * pitch_px - py0 + 0.5) * sc - 0.5
        xa, ya = int(round(u - tol - (tw_ - 1) / 2)) + pad, int(round(v - tol - (th_ - 1) / 2)) + pad
        if xa < 0 or ya < 0:
            continue
        win = padded[ya:ya + 2 * tol + th_ + 1, xa:xa + 2 * tol + tw_ + 1]
        if win.shape[0] < th_ + 2 or win.shape[1] < tw_ + 2:
            continue
        hit = best_masked(win, vpad[ya:ya + win.shape[0], xa:xa + win.shape[1]], tp, 0.8 * a.guided_thr)
        if hit is not None:
            X, Y = to_frame(xa - pad + hit[0] + (tw_ - 1) / 2, ya - pad + hit[1] + (th_ - 1) / 2)
            found[(mr, mc)] = (X, Y, hit[2])
    return found, sc


def refine_markers_in_tiles(paths, new, tmpl_p, px, py, W, H, a, sc_c):
    """The overview gives a robust but coarse position. Refine every new marker at FULL resolution in each picture that
    contains (part of) it (masked matching in a small window) -> precise anchor sightings. Returns {tile: [(cx, cy, score)]}."""
    th, tw = tmpl_p.shape
    tol = int(2.5 / sc_c) + 4
    pad = tol + max(th, tw) + 2
    per_tile = {}
    for (mr, mc), (X, Y, _) in new.items():
        for i in range(len(paths)):
            cx, cy = X - px[i], Y - py[i]
            if 0 <= cx < W and 0 <= cy < H:
                per_tile.setdefault(i, []).append((cx, cy))
    out = {}
    for i, lst in per_tile.items():
        padded = cv2.copyMakeBorder(prep_match(load_geo(paths[i]), a), pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        valid = np.zeros_like(padded)
        valid[pad:pad + H, pad:pad + W] = 1
        for cx, cy in lst:
            x0, y0 = int(round(cx - tol - (tw - 1) / 2)) + pad, int(round(cy - tol - (th - 1) / 2)) + pad
            win = padded[y0:y0 + 2 * tol + th + 1, x0:x0 + 2 * tol + tw + 1]
            if x0 < 0 or y0 < 0 or win.shape[0] < th + 2 or win.shape[1] < tw + 2:
                continue
            hit = best_masked(win, valid[y0:y0 + win.shape[0], x0:x0 + win.shape[1]], tmpl_p, 0.7 * a.guided_thr)
            if hit is not None:
                out.setdefault(i, []).append((x0 - pad + hit[0] + (tw - 1) / 2, y0 - pad + hit[1] + (th - 1) / 2, hit[2]))
    return out


def load_canvas_markers(out, px, py, a, origin):
    """Markers found in the overview (markers_in_mosaic.csv) as {(mr, mc): (x, y, score, X, Y)} for drawing."""
    f = out / "markers_in_mosaic.csv"
    if not f.exists():
        return None
    res = {}
    for r in csv.DictReader(open(f)):
        mr, mc = idx_of(r["label"], a.label_order)
        X, Y = float(r["x_um"]) / a.pixel_um, float(r["y_um"]) / a.pixel_um
        res[(mr, mc)] = ((X - px.min()) * a.scale - origin[0], (Y - py.min()) * a.scale - origin[1], float(r["score"]), X, Y)
    return res


# ------------------------------------------------------------------- rendering
def ramp(n, t=0.0):
    r = np.minimum(np.arange(n) + 1, n - np.arange(n)).astype(np.float32)
    return np.maximum(r - t, 0.05)   # t = border trimmed away (scan-edge artefacts get ~no weight)


def render(paths, px, py, W, H, a, out_tif, window=None, gains=None, flat_up=None, contrast=None, loader=None):
    """Render the mosaic (or only `window` = (x0, y0, x1, y1) in output pixels at the chosen scale).
    loader(i) -> (image, valid_mask) replaces reading picture i (used for the aligned before-growth map)."""
    s = a.scale
    sw, sh = int(round(W * s)), int(round(H * s))
    fx, fy = (px - px.min()) * s, (py - py.min()) * s
    ix, iy = np.floor(fx).astype(int), np.floor(fy).astype(int)
    frx, fry = fx - ix, fy - iy
    full_w, full_h = int(np.ceil(fx.max())) + sw, int(np.ceil(fy.max())) + sh
    wx0, wy0, wx1, wy1 = window if window else (0, 0, full_w, full_h)
    wx0, wy0, wx1, wy1 = max(0, wx0), max(0, wy0), min(full_w, wx1), min(full_h, wy1)
    out_w, out_h = wx1 - wx0, wy1 - wy0
    print(f"  full mosaic would be {full_w} x {full_h} px; writing {out_w} x {out_h} px "
          f"(~{out_w * out_h / 1e9:.2f} GB) at scale {s}")
    mm = np.memmap(str(out_tif) + ".raw", dtype=np.uint8, mode="w+", shape=(out_h, out_w))
    if a.blend == "feather":
        trim = a.trim_um / a.pixel_um * s
        p_ = a.blend_power
        if p_ is None:  # power that makes the 10%..90% transition as wide as --seam-um
            L = max(a.fov_um - a.step_um, 1.0)
            w_ = min(a.seam_um, 0.8 * L)
            p_ = max(1.0, float(np.log(9) / np.log((L + w_) / (L - w_))))
        Lpx = max(1.0, (a.fov_um - a.step_um) / a.pixel_um * s)   # overlap width in output pixels (along a row)
        sy_um = getattr(a, "step_y_um", None) or a.step_um
        ov_y = H * a.pixel_um - sy_um                               # overlap between rows (<= 0: gaps between rows)
        Lpy = max(1.0, ov_y / a.pixel_um * s) if ov_y > 1.0 else Lpx
        fe = np.minimum.outer(np.minimum(ramp(sh, trim) / Lpy, 1.0), np.minimum(ramp(sw, trim) / Lpx, 1.0))
        fe = np.maximum(fe ** p_, 1e-12)                            # 1 inside the picture, falls off across the overlap
    else:
        fe = np.ones((sh, sw))
    if flat_up is not None and a.blend == "feather":
        # where two pictures overlap, the one that is not at its dark (= noisier) scan edge wins: weight falls from 1
        # (>= 95 % of the typical brightness of the shading pattern) to ~0 (<= 80 %)
        q = flat_up / float(np.median(flat_up))
        q = np.clip((q - 0.80) / 0.15, 0.02, 1.0) ** 2
        if q.shape != (sh, sw):
            q = cv2.resize(q.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
        fe = fe * q
    fe = fe.astype(np.float32)
    ones = np.ones((sh, sw), np.float32)
    xs_n = ((np.arange(sw) + 0.5) / sw - 0.5).astype(np.float32)
    ys_n = ((np.arange(sh) + 0.5) / sh - 0.5).astype(np.float32)
    strip = 1024

    def prepare(i):
        """Picture i ready to be added: (picture, weight, height, width) - independent of the strip."""
        msk = None
        sm = small_of(paths[i]) if loader is None else None
        if sm is not None and sm.shape == (sh, sw):     # overview scale: the 1/4-size copy is exactly this
            img = sm if flat_up is None else sm / cv2.resize(flat_up, (sw, sh), interpolation=cv2.INTER_AREA)
        elif loader is None:
            img = load_gray(paths[i])
        else:   # custom source (e.g. the aligned "before" content for this tile) + validity mask
            img, msk = loader(i)
        if flat_up is not None and sm is None:
            img = img / flat_up
        if s != 1.0 and img.shape != (sh, sw):
            img = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
            if msk is not None:
                msk = cv2.resize(msk, (sw, sh), interpolation=cv2.INTER_AREA)
        if gains is not None:
            g_ = gains[i].astype(np.float32)
            img = img * g_[0] + g_[1] + g_[2] * xs_n[None, :] + g_[3] * ys_n[:, None]
        fe_i = fe if msk is None else (fe * np.clip(msk, 0, 1)).astype(np.float32)
        if PIC_AFFINE is not None and loader is None:   # skew correction (+ sub-pixel placement)
            M = affine_matrix(PIC_AFFINE, sw, sh, (frx[i], fry[i]) if a.subpixel else (0.0, 0.0))
            wp = cv2.warpAffine(cv2.merge([img, fe_i, ones]), M, (sw + 1, sh + 1), flags=cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            return wp[..., 0] / np.maximum(wp[..., 2], 0.05), np.maximum(wp[..., 1], 0), sh + 1, sw + 1
        if a.subpixel and (frx[i] > 0.01 or fry[i] > 0.01):
            M = np.float32([[1, 0, frx[i]], [0, 1, fry[i]]])
            wp = cv2.warpAffine(cv2.merge([img, fe_i, ones]), M, (sw + 1, sh + 1), flags=cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            return wp[..., 0] / np.maximum(wp[..., 2], 0.05), np.maximum(wp[..., 1], 0), sh + 1, sw + 1
        return img, fe_i, sh, sw

    # the pictures of a strip are prepared in parallel (reading, brightness model, aligned before content ...: OpenCV /
    # numpy release Python's lock), the next strip's already while this one is added up; a picture reaching into the
    # next strip is kept for it instead of being prepared twice. Adding up stays in the old order (identical result).
    def in_strip(y0_):
        y1_ = min(wy1, y0_ + strip)
        return [int(i) for i in np.nonzero((iy < y1_) & (iy + sh + 1 > y0_) & (ix < wx1) & (ix + sw + 1 > wx0))[0]]

    from concurrent.futures import ThreadPoolExecutor
    ready = {}
    starts = list(range(wy0, wy1, strip))
    cv_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)   # one picture per thread: OpenCV's own threads on top would only compete for the cores
    try:
        with ThreadPoolExecutor(n_workers()) as pool:
            def request(idx):
                for i in idx:
                    if i not in ready:
                        ready[i] = pool.submit(prepare, i)

            if starts:
                request(in_strip(starts[0]))
            for k, y0 in enumerate(starts):
                y1 = min(wy1, y0 + strip)
                idx = in_strip(y0)
                nxt = in_strip(starts[k + 1]) if k + 1 < len(starts) else []
                request(idx)
                request(nxt)
                acc = np.zeros((y1 - y0, out_w), np.float32)
                wsum = np.zeros_like(acc)
                for i in idx:
                    tile, wgt, th_, tw_ = ready[i].result()
                    ty0, ty1 = max(y0, iy[i]), min(y1, iy[i] + th_)
                    tx0, tx1 = max(wx0, ix[i]), min(wx1, ix[i] + tw_)
                    if ty1 <= ty0 or tx1 <= tx0:
                        continue
                    t = tile[ty0 - iy[i]:ty1 - iy[i], tx0 - ix[i]:tx1 - ix[i]]
                    w = wgt[ty0 - iy[i]:ty1 - iy[i], tx0 - ix[i]:tx1 - ix[i]]
                    sl = (slice(ty0 - y0, ty1 - y0), slice(tx0 - wx0, tx1 - wx0))
                    if a.blend == "max":
                        acc[sl] = np.maximum(acc[sl], t)
                        wsum[sl] = 1
                    else:
                        acc[sl] += t * w
                        wsum[sl] += w
                keep = set(nxt)
                for i in idx:
                    if i not in keep:
                        ready.pop(i, None)          # done with this picture: free its memory
                res = np.where(wsum > 0, acc / np.maximum(wsum, 1e-30), 0)
                if contrast is not None:
                    res = np.where(wsum > 0, (res - contrast[0]) / (contrast[1] - contrast[0]), 0)
                mm[y0 - wy0:y1 - wy0] = np.clip(res * 255, 0, 255).astype(np.uint8)
                print(f"  rendered {y1 - wy0}/{out_h}", end="\r", flush=True)
    finally:
        cv2.setNumThreads(cv_threads)
    mm.flush()
    print()
    return mm, ix - wx0, iy - wy0, sw, sh, (wx0, wy0)


def write_view_cache(path, levels):
    """Viewer cache for the GUI: zoom levels >= 1 as raw 8-bit rows in `<tif>.view`, "W H offset" per level in
    `<tif>.view.txt`. `levels` = 2-D uint8 arrays (or memmaps), largest first. Returns True if the cache was written.

    The GUI keeps the old `.view` memory-mapped while it shows the map. Windows then refuses to truncate that file,
    so open(..., "wb") fails; the old file is then overwritten in place from offset 0 instead. Bytes left over at its
    end are harmless: the viewer reads every level at the offset given in `.view.txt`."""
    vpath, tpath = str(path) + ".view", Path(str(path) + ".view.txt")

    def write_levels(vf):
        lines, off = [], 0
        for lv in levels:
            lines.append(f"{lv.shape[1]} {lv.shape[0]} {off}")
            for y0 in range(0, lv.shape[0], 2048):
                vf.write(np.ascontiguousarray(lv[y0:y0 + 2048]).tobytes())
            off += lv.shape[0] * lv.shape[1]
        vf.flush()
        return lines, off

    try:
        # while the data is being replaced, the old level list must not describe it: a viewer that opens the map now
        # gets no zoom levels (and rebuilds them) instead of a mix of old and new pictures
        if tpath.exists():
            try:
                tpath.write_text("")
            except OSError:
                pass
        try:
            vf = open(vpath, "wb")
            in_place = False
        except OSError as e:
            if not os.path.exists(vpath):
                raise
            print(f"  (old viewer cache cannot be replaced, probably still open in the viewer ({e}) - overwriting it in place)",
                  flush=True)
            vf = open(vpath, "r+b")
            in_place = True
        with vf:
            vf.seek(0)
            lines, size = write_levels(vf)
            if in_place:
                try:
                    vf.truncate(size)
                except OSError:
                    pass    # still mapped: the old tail stays, unused
        # the level list last, once all data is in place
        tpath.write_text("\n".join(lines))
        return True
    except Exception as e:
        print(f"  (viewer cache not written: {e})", flush=True)
        return False


def write_info(path, um_per_px):
    """Pixel size of the map, read by the GUI for the scale bar / coordinates."""
    Path(str(path) + ".info.txt").write_text(f"um_per_px={um_per_px:.6f}\n")


def make_view_cache(tif_path):
    """Build the GUI viewer cache for an existing tiled TIFF (e.g. one made by an older version of this script).
    Reuses the zoom levels stored in the TIFF; builds them by down-sampling if there are none."""
    path = Path(tif_path)
    t0 = time.time()
    with tifffile.TiffFile(str(path)) as tf:
        series = tf.series[0]
        base_shape = series.levels[0].shape
        print(f"Building viewer cache for {path.name} ({base_shape[1]} x {base_shape[0]} px, "
              f"{len(series.levels)} stored level(s)) ...", flush=True)
        levels = []
        for k, lv in enumerate(series.levels[1:], 1):
            levels.append(np.asarray(lv.asarray(), dtype=np.uint8))
            print(f"  read zoom level {k}/{len(series.levels) - 1}", flush=True)
        if not levels:
            prev = series.levels[0].asarray()
            while max(prev.shape) // 2 >= 1024:
                prev = cv2.resize(np.ascontiguousarray(prev), ((prev.shape[1] + 1) // 2, (prev.shape[0] + 1) // 2),
                                  interpolation=cv2.INTER_AREA)
                levels.append(prev)
    if levels and levels[0].ndim != 2:
        sys.exit("Only 8-bit grey maps are supported by the viewer cache.")
    if not write_view_cache(path, levels):
        # a non-zero exit status tells the GUI that the cache is NOT there (it would otherwise rebuild it forever)
        sys.exit(f"ERROR: the viewer cache for {path.name} could not be written (see the message above). "
                 f"Close other programs that show this map, then try again.")
    print(f"  viewer cache written ({len(levels)} level(s), {time.time() - t0:.0f} s)")


def finalize_tiff(path, shape, tile=512, crop=None, um_per_px=None):
    """Convert the raw 8-bit working file into a compressed, tiled TIFF with zoom levels
    (opens in Fiji/Bio-Formats, QuPath, GIMP, napari ...), then delete the raw files."""
    path = Path(path)
    raw = Path(str(path) + ".raw")
    tmp = [raw]
    if crop:  # write only the fully covered rectangle (chunk-wise, low memory)
        cx0, cy0, cx1, cy1 = crop
        craw = Path(str(path) + ".crop.raw")
        src = np.memmap(raw, dtype=np.uint8, mode="r", shape=shape)
        dst = np.memmap(craw, dtype=np.uint8, mode="w+", shape=(cy1 - cy0, cx1 - cx0))
        for y in range(cy0, cy1, 2048):
            ye = min(cy1, y + 2048)
            dst[y - cy0:ye - cy0] = src[y:ye, cx0:cx1]
        dst.flush()
        src = dst = None
        raw, shape = craw, (cy1 - cy0, cx1 - cx0)
        tmp.append(craw)
    levels = [np.memmap(raw, dtype=np.uint8, mode="r", shape=shape)]
    prev = cur = None
    while max(levels[-1].shape) // 2 >= 1024:
        prev = levels[-1]
        ph, pw = prev.shape
        nh, nw = (ph + 1) // 2, (pw + 1) // 2
        lp = Path(f"{path}.lvl{len(levels)}.raw")
        cur = np.memmap(lp, dtype=np.uint8, mode="w+", shape=(nh, nw))
        for y0 in range(0, ph, 2048):
            y1 = min(ph, y0 + 2048)
            cur[y0 // 2:(y1 + 1) // 2] = cv2.resize(np.ascontiguousarray(prev[y0:y1]), (nw, (y1 - y0 + 1) // 2),
                                                    interpolation=cv2.INTER_AREA)
        cur.flush()
        levels.append(cur)
        tmp.append(lp)
    big = levels[0].nbytes >= 3.5e9
    with tifffile.TiffWriter(str(path), bigtiff=big) as tif:
        tif.write(levels[0], tile=(tile, tile), compression="zlib", photometric="minisblack",
                  subifds=len(levels) - 1, metadata=None, maxworkers=n_workers())
        for lv in levels[1:]:
            tif.write(lv, tile=(tile, tile), compression="zlib", photometric="minisblack",
                      subfiletype=1, metadata=None, maxworkers=n_workers())
    write_view_cache(path, levels[1:])
    if um_per_px:
        write_info(path, um_per_px)
    levels = prev = cur = lv = None   # drop every memmap reference (incl. the loop variable), else Windows keeps the .raw files locked
    gc.collect()
    for p in tmp:
        try:
            os.remove(p)
        except OSError:
            print(f"  (could not delete temporary file {p} - you can delete it manually)")
    print(f"  wrote {path} ({path.stat().st_size / 1e9:.2f} GB, compressed, tiled, {len(tmp)} zoom level(s))")


def draw_map(mm, ix, iy, sw, sh, px, py, assigned, a, out_png, origin=(0, 0), mm_found=None):
    k = max(1, int(np.ceil(max(mm.shape) / a.preview_px)))
    prev = cv2.cvtColor(np.ascontiguousarray(mm[::k, ::k]), cv2.COLOR_GRAY2BGR)
    anchored = {t[0] for t in assigned}
    for i in range(len(ix)):
        col = (255, 160, 0) if (i in anchored or not assigned) else (0, 0, 255)  # red = no marker found
        cv2.rectangle(prev, (ix[i] // k, iy[i] // k), ((ix[i] + sw) // k, (iy[i] + sh) // k), col, 1)
    pos = {}
    for i, cx, cy, mr, mc, s in assigned:
        pos.setdefault((mr, mc), []).append(((px[i] - px.min() + cx) * a.scale - origin[0],
                                             (py[i] - py.min() + cy) * a.scale - origin[1]))
    for (mr, mc), pts in pos.items():
        if mm_found and (mr, mc) in mm_found:
            continue
        x, y = np.mean(pts, axis=0) / k
        if not (0 <= x < prev.shape[1] and 0 <= y < prev.shape[0]):
            continue
        cv2.drawMarker(prev, (int(x), int(y)), (0, 0, 255), cv2.MARKER_CROSS, 8, 1)
        cv2.putText(prev, label_of(mr, mc, a.label_order), (int(x) + 4, int(y) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1, cv2.LINE_AA)
    for (mr, mc), v in (mm_found or {}).items():
        x, y = int(v[0] / k), int(v[1] / k)
        if not (0 <= x < prev.shape[1] and 0 <= y < prev.shape[0]):
            continue
        cv2.drawMarker(prev, (x, y), (0, 255, 0), cv2.MARKER_CROSS, 10, 1)
        cv2.putText(prev, label_of(mr, mc, a.label_order), (x + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_png), prev)


def roi_window(px, py, assigned, pitch_px, a):
    """Window (output px) between two marker labels, e.g. --roi AA CC, plus a margin."""
    la, lb = a.roi
    (r1, c1), (r2, c2) = idx_of(la, a.label_order), idx_of(lb, a.label_order)
    ox = np.mean([px[i] + cx - mc * pitch_px for i, cx, cy, mr, mc, s in assigned])
    oy = np.mean([py[i] + cy - mr * pitch_px for i, cx, cy, mr, mc, s in assigned])
    xs = [(ox + c * pitch_px - px.min()) * a.scale for c in (c1, c2)]
    ys = [(oy + r * pitch_px - py.min()) * a.scale for r in (r1, r2)]
    m = a.roi_margin_um / a.pixel_um * a.scale
    return int(min(xs) - m), int(min(ys) - m), int(max(xs) + m), int(max(ys) + m)


# ------------------------------------------------------------------------ main
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", default=FOLDER, help="folder with the pictures (1014 = 26 x 39)")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--rows", type=int, default=ROWS)
    ap.add_argument("--cols", type=int, default=COLS)
    ap.add_argument("--fov-um", type=float, default=None,
                    help=f"field of view of one picture; default: from the SEM metadata (else {FOV_UM:g})")
    ap.add_argument("--step-um", type=float, default=STEP_UM, help="nominal stage step between neighbouring pictures "
                    "of a row (the value in the SEM files is used if they have one)")
    ap.add_argument("--step-y-um", type=float, default=None, help="stage step between picture rows; default: from the "
                    "stage positions in the SEM files, else = --step-um")
    ap.add_argument("--pitch-um", type=float, default=PITCH_UM, help="marker lattice pitch")
    ap.add_argument("--template", default=TEMPLATE, help="image of one marker (see --pick-template)")
    ap.add_argument("--open", action="store_true", help="open the result image when done")
    ap.add_argument("--crop-template", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
                    help="cut template from picture 1 and exit")
    ap.add_argument("--pick-template", action="store_true", help="draw a box around ONE marker with the mouse")
    ap.add_argument("--pick-size", type=int, default=700, help="size of the upper-left region shown by --pick-template")
    ap.add_argument("--debug-picture", type=int, metavar="N", help="save debug_markers.png for picture N and exit")
    ap.add_argument("--marker-thr", type=float, default=0.6, help="strict template match threshold (0-1)")
    ap.add_argument("--marker-blur", type=float, default=1.0, help="noise smoothing (px) before matching, 0 = off")
    ap.add_argument("--marker-bg", type=float, default=None, help="background flattening sigma (px); default 1.5x template, 0 = off")
    ap.add_argument("--guided", choices=["off", "missing", "all"], default="missing",
                    help="second, guided marker search: only in pictures without marker / in all pictures")
    ap.add_argument("--full-template", dest="cross_only", action="store_false",
                    help="match the whole template incl. the letters (default: only the cross, letters differ per marker)")
    ap.add_argument("--no-skew-correction", dest="skew_correction", action="store_false",
                    help="place the pictures as they are (no correction of the SEM picture skew; maps before 11 Dec 2026)")
    ap.add_argument("--no-calibrate", dest="calibrate", action="store_false",
                    help="keep the SEM pixel size (default: correct it on the 200 um marker pitch)")
    ap.add_argument("--guided-thr", type=float, default=0.35, help="relaxed threshold of the guided search")
    ap.add_argument("--guided-tol-um", type=float, default=8.0, help="search radius around the predicted marker")
    ap.add_argument("--first-marker", default="AA", help="label of the marker at the upper left of picture 1")
    ap.add_argument("--label-order", choices=["rowcol", "colrow"], default="rowcol")
    ap.add_argument("--max-shift-um", type=float, default=10.0, help="max deviation from nominal per neighbour step")
    ap.add_argument("--min-resp", type=float, default=0.02, help="min phase-correlation peak")
    ap.add_argument("--no-ecc", dest="ecc", action="store_false", help="skip the sub-pixel ECC refinement")
    ap.add_argument("--anchor-weight", type=float, default=2.0)
    ap.add_argument("--no-equalize", dest="equalize", action="store_false", help="skip brightness equalisation")
    ap.add_argument("--even-brightness", action="store_true",
                    help="even brightness + contrast over the map (even_brightness.py): full-resolution shading, per-picture "
                         "offset / tilt / gain from background + noise, neighbours matched in their overlaps")
    ap.add_argument("--flatfield", action="store_true",
                    help="also remove a shading pattern common to all pictures (use if seams repeat with the tile pitch)")
    ap.add_argument("--no-contrast", dest="contrast", action="store_false", help="no automatic contrast stretch")
    ap.add_argument("--contrast-pct", type=float, nargs=2, default=[0.1, 99.9], metavar=("LOW", "HIGH"),
                    help="percentiles mapped to black / white")
    ap.add_argument("--trim-um", type=float, default=1.0, help="picture border given ~no weight in the overlay (scan-edge artefacts)")
    ap.add_argument("--no-crop", dest="crop_valid", action="store_false", help="keep the ragged outer border of the map")
    ap.add_argument("--no-edge-markers", dest="edge_markers", action="store_false", help="skip the extra search for markers on the outer ring")
    ap.add_argument("--no-canvas", dest="canvas", action="store_false", help="skip the marker search in the stitched overview")
    ap.add_argument("--mosaic-thr", type=float, default=0.4, help="threshold for the marker search in the stitched map")
    ap.add_argument("--blend", choices=["feather", "average", "max"], default="feather")
    ap.add_argument("--seam-um", type=float, default=2.0,
                    help="width of the transition between neighbouring pictures (small = sharp seam, no averaging blur)")
    ap.add_argument("--blend-power", type=float, default=None, help="expert: fixed feather power (overrides --seam-um)")
    ap.add_argument("--subpixel", dest="subpixel", action="store_true",
                    help="place pictures with sub-pixel accuracy by (cubic) resampling. Off by default since 3 Dec 2026: "
                         "the resampling smooths each picture by a different amount (up to half a pixel shift = visibly "
                         "less noise and softer lines than its neighbour); whole-pixel placement keeps the full "
                         "resolution, its position error is <= 0.5 px")
    ap.add_argument("--no-subpixel", dest="subpixel", action="store_false", help="(default) whole-pixel placement")
    ap.add_argument("--scale", type=float, default=0.25, help="output scale (1 = full resolution)")
    ap.add_argument("--preview-px", type=int, default=4000, help="max size of the overview map_preview.png")
    ap.add_argument("--roi", nargs=2, metavar=("MARKER1", "MARKER2"), help="render only the region between two markers")
    ap.add_argument("--roi-margin-um", type=float, default=40.0)
    ap.add_argument("--render-only", action="store_true", help="reuse saved positions in --out (fast re-render)")
    ap.add_argument("--make-view-cache", metavar="TIF", help="build the GUI viewer cache for an existing map and exit")
    return ap


def open_file(p):
    try:
        if hasattr(os, "startfile") and not os.environ.get("SEM_GUI"):   # the GUI shows results itself
            os.startfile(str(p))
    except Exception:
        pass
    print(f"  -> {p}")


def main(argv=None):
    global PIC_AFFINE
    a = build_parser().parse_args(argv)
    PIC_AFFINE = None
    if a.make_view_cache:
        make_view_cache(a.make_view_cache)
        return
    N = a.rows * a.cols
    paths = list_images(a.folder, N)
    first = load_gray(paths[0])
    H, W = first.shape
    if a.fov_um is None:
        meta = read_pixel_um(paths[0])
        if meta:
            a.fov_um = meta * W
            print(f"pixel size from the SEM metadata: {meta * 1000:.2f} nm -> field of view {a.fov_um:.1f} um")
        else:
            a.fov_um = FOV_UM
            print(f"WARNING: no pixel size in the picture metadata - assuming a field of view of {FOV_UM:g} um (set --fov-um)")
    a.pixel_um = a.fov_um / W
    st = stage_steps(paths, a.cols)
    if st:
        if abs(st[0] - a.step_um) > 0.5:
            print(f"stage step along a row from the SEM files: {st[0]:.1f} um (instead of {a.step_um:g})")
            a.step_um = round(st[0], 2)
        if a.step_y_um is None:
            a.step_y_um = round(st[1], 2)
    if a.step_y_um is None:   # no stage positions in the files: default map 26 x 39, else square steps
        a.step_y_um = STEP_Y_UM if (a.rows, a.cols) == (ROWS, COLS) else a.step_um
    step_px, step_y_px, pitch_px = a.step_um / a.pixel_um, a.step_y_um / a.pixel_um, a.pitch_um / a.pixel_um
    # size of the marker lattice covered by the map (AA ... ZZ: at most 26 x 26)
    _mr0, _mc0 = idx_of(a.first_marker, a.label_order)     # the map may start at another marker than AA
    a.marker_cols = min(26, _mc0 + int(round((a.cols - 1) * a.step_um / a.pitch_um)) + 1)
    a.marker_rows = min(26, _mr0 + int(round((a.rows - 1) * a.step_y_um / a.pitch_um)) + 1)
    print(f"{N} pictures ({a.rows} rows x {a.cols} columns) of {W}x{H}px, {a.pixel_um:.4f} um/px, "
          f"step {a.step_um:g} um along a row / {a.step_y_um:g} um between rows, marker pitch {pitch_px:.1f}px")
    if H * a.pixel_um < a.step_y_um + 5:
        print(f"WARNING: the picture covers only {H * a.pixel_um:.0f} um vertically but the rows are {a.step_y_um:.0f} um "
              f"apart -> no vertical overlap. Check --fov-um / --step-y-um.")

    if a.crop_template:
        x, y, w, h = a.crop_template
        cv2.imwrite(a.template, np.clip(first[y:y + h, x:x + w] * 255, 0, 255).astype(np.uint8))
        Path(a.template + ".txt").write_text(f"um_per_px={a.pixel_um:.6f}\n")   # lets other maps rescale it
        print(f"saved {a.template}")
        return
    if a.pick_template:
        R = min(a.pick_size, H, W)
        region = np.clip(first[:R, :R] * 255, 0, 255).astype(np.uint8)
        print("Draw a box tightly around ONE marker, press ENTER/SPACE to confirm (C = cancel).")
        try:
            x, y, w, h = cv2.selectROI("Select ONE marker - ENTER to confirm", region, showCrosshair=True)
            cv2.destroyAllWindows()
        except cv2.error:
            sys.exit("This OpenCV installation cannot open windows (headless build?). Fix: "
                     "pip uninstall opencv-python-headless, then pip install opencv-python. "
                     "Alternative: --crop-template X Y W H.")
        if w == 0 or h == 0:
            sys.exit("No selection made.")
        cv2.imwrite(a.template, region[y:y + h, x:x + w])
        Path(a.template + ".txt").write_text(f"um_per_px={a.pixel_um:.6f}\n")
        print(f"saved {a.template} (x={x}, y={y}, w={w}, h={h})")
        open_file(a.template)
        return

    tmpl = load_gray(a.template) if a.template and Path(a.template).exists() else None
    if a.template and tmpl is None and (a.debug_picture or a.roi):
        sys.exit("No marker template yet - run menu option 1 (pick marker) first.")
    tmpl_p = None
    if tmpl is not None:
        t_um = template_pixel_um(a.template)
        if t_um and abs(t_um / a.pixel_um - 1) > 0.02:   # template cut from a map with another pixel size
            f = t_um / a.pixel_um
            tmpl = cv2.resize(tmpl, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
            print(f"marker template rescaled x{f:.3f} ({t_um * 1000:.1f} nm/px -> {a.pixel_um * 1000:.1f} nm/px)")
    if tmpl is not None and a.cross_only:
        ct, cinfo = cross_template(tmpl)
        if cinfo is not None:
            tmpl = ct
            print(f"marker template: letters / dirt removed (only the cross is matched), {tmpl.shape[1]}x{tmpl.shape[0]} px")
    a.tmpl_img = tmpl
    if tmpl is not None:
        if a.marker_bg is None:
            a.marker_bg = 1.5 * max(tmpl.shape)
        tmpl_p = prep_match(np.asarray(tmpl), a)
        if getattr(tmpl, "mask", None) is not None:
            tmpl_p = MarkerTemplate(tmpl_p, tmpl.mask)
    if a.debug_picture:
        if tmpl_p is None:
            sys.exit("--debug-picture needs --template")
        n = a.debug_picture
        img = load_gray(paths[n - 1])
        found = detect_markers(prep_match(img, a), tmpl_p, a.marker_thr, 0.6 * max(tmpl.shape))
        vis = cv2.cvtColor(np.clip(img * 255, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        th, tw = tmpl.shape
        print(f"picture {n} ({paths[n - 1].name}): {len(found)} detection(s) with score >= {a.marker_thr}")
        for cx, cy, s in found:
            print(f"  x={cx:.1f} y={cy:.1f} score={s:.2f}")
            cv2.rectangle(vis, (int(cx - tw / 2), int(cy - th / 2)), (int(cx + tw / 2), int(cy + th / 2)), (0, 0, 255), 2)
            cv2.putText(vis, f"{s:.2f}", (int(cx - tw / 2), int(cy - th / 2) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        dbg = SCRIPT_DIR / "debug_markers.png"
        cv2.imwrite(str(dbg), vis)
        print("saved debug_markers.png (red boxes = detections, number = match score)")
        open_file(dbg)
        return
    if tmpl is None:
        print("WARNING: no --template given, stitching from image content only (drift may accumulate).")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r_idx, c_idx = np.divmod(np.arange(N), a.cols)
    nomx, nomy = c_idx * step_px, r_idx * step_y_px

    if a.render_only:
        print("Reusing saved positions (no measuring) ...")
        try:   # pixel size as calibrated by the stitching
            import json
            mi = json.loads((out / "map_info.json").read_text())
            if mi.get("picture_affine"):
                PIC_AFFINE = np.array(mi["picture_affine"], np.float64)
            if mi.get("stitch_version", 1) >= 2 and mi.get("pixel_um"):
                a.pixel_um = float(mi["pixel_um"])
                a.fov_um = a.pixel_um * W
                step_px, step_y_px, pitch_px = a.step_um / a.pixel_um, a.step_y_um / a.pixel_um, a.pitch_um / a.pixel_um
        except (OSError, ValueError):
            pass
        rows = list(csv.DictReader(open(out / "tile_positions.csv")))
        if len(rows) != N:
            sys.exit("tile_positions.csv does not match --rows/--cols")
        px = np.array([float(r["x_um"]) for r in rows]) / a.pixel_um
        py = np.array([float(r["y_um"]) for r in rows]) / a.pixel_um
        assigned = []
        for r in csv.DictReader(open(out / "marker_detections.csv")):
            mr, mc = idx_of(r["label"], a.label_order)
            assigned.append((int(r["index"]) - 1, float(r["x_px_in_tile"]), float(r["y_px_in_tile"]),
                             mr, mc, float(r["score"])))
        finish(paths, px, py, assigned, W, H, pitch_px, a, out, fresh=False)
        return

    print("Measuring neighbours and markers ...")
    pairs, dets = measure_all(paths, a, tmpl_p, step_px, step_y_px)
    print(f"  accepted {len(pairs)} neighbour matches (max {2 * N - a.rows - a.cols}), "
          f"{sum(1 for v in dets.values() if v)} / {N} pictures with a marker")

    tick("registration + marker detection")
    if tmpl_p is not None and a.skew_correction:
        A_pic, srep = estimate_picture_affine(dets, pairs, a.rows, a.cols, W, H, pitch_px)
        if A_pic is not None:
            PIC_AFFINE = A_pic
            dets = {i: [(*correct_point(A_pic, cx, cy, W, H), s) for cx, cy, s in l] for i, l in dets.items()}
            pairs = [(i, j, *(A_pic @ np.array([dx, dy], np.float64)), q) for i, j, dx, dy, q in pairs]
            shear = np.degrees(np.arctan2(A_pic[1, 0], A_pic[0, 0]) - np.arctan2(-A_pic[0, 1], A_pic[1, 1]))
            print(f"  picture skew corrected: {srep['corner_px']} px at the picture corners "
                  f"(lattice seen {srep['h_used']} x across, {srep['v_used']} x down; shear {shear:.2f} deg)")
        else:
            print(f"  picture skew: no correction ({srep})")
    mr0, mc0 = idx_of(a.first_marker, a.label_order)
    orgx0, orgy0, ok = lattice_origin(dets, nomx, nomy, pitch_px, mr0, mc0, a.cols)
    if not ok:
        print("WARNING: no marker found in the first pictures - labels are a guess; "
              "check the template / --marker-thr and the labels in map_preview.png.")

    print("Solving global positions (smooth stage model + markers that agree with it) ...")
    nm = max(a.marker_rows, a.marker_cols)
    if tmpl_p is not None:
        px, py, orgx, orgy, assigned, rep = stage_model_solve(N, nomx, nomy, pairs, dets, orgx0, orgy0, pitch_px, nm, a,
                                                              paths, tmpl_p, W, H)
        print("  " + ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in rep.items()))
        f = pixel_scale_from_markers(assigned, pitch_px)
        if f is not None and abs(f[0] - 1) > 0.002 and a.calibrate:
            # pictures that show two neighbouring markers measure the 200 um pitch in pixels: the SEM pixel size
            # is off by this factor. Correct it, so overlaps and the before/after comparison match exactly
            old_um = a.pixel_um
            a.pixel_um = a.pixel_um / f[0]
            a.fov_um = a.pixel_um * W
            step_px, step_y_px, pitch_px = a.step_um / a.pixel_um, a.step_y_um / a.pixel_um, a.pitch_um / a.pixel_um
            nomx, nomy = c_idx * step_px, r_idx * step_y_px
            orgx0, orgy0, _ = lattice_origin(dets, nomx, nomy, pitch_px, mr0, mc0, a.cols)
            print(f"  pixel size calibrated on the marker pitch ({f[1]} pictures with two markers): "
                  f"{old_um * 1000:.2f} -> {a.pixel_um * 1000:.2f} nm ({(f[0] - 1) * 100:+.2f} %)")
            seen = {}
            for t in assigned:
                seen.setdefault(t[0], []).append((t[1], t[2], t[5]))
            dets2 = {i: seen.get(i, []) + list(dets.get(i, [])) for i in range(N)}
            px, py, orgx, orgy, assigned, rep = stage_model_solve(N, nomx, nomy, pairs, dets2, orgx0, orgy0, pitch_px, nm, a)
            print("  " + ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in rep.items()))
    else:
        px, py, orgx, orgy, assigned = global_solve(N, nomx, nomy, pairs, dets, orgx0, orgy0, pitch_px, nm, a)
    marker_csv = out / "markers_in_mosaic.csv"
    marker_csv.unlink(missing_ok=True)
    if tmpl_p is not None and assigned:
        # every marker of the lattice inside the map, at its position from the solved lattice origin (the labels in
        # the map view): exact once the pictures are placed right, also for markers cut by a picture border
        ref = (px[0], py[0])
        anch = {(t[3], t[4]) for t in assigned}
        x0, x1, y0, y1 = px.min(), px.max() + W, py.min(), py.max() + H
        with open(marker_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["label", "x_um", "y_um", "score"])
            n_lab = 0
            for mr in range(nm):
                for mc in range(nm):
                    X, Y = orgx + mc * pitch_px, orgy + mr * pitch_px
                    if x0 <= X <= x1 and y0 <= Y <= y1:
                        w.writerow([label_of(mr, mc, a.label_order), f"{(X - ref[0]) * a.pixel_um:.2f}",
                                    f"{(Y - ref[1]) * a.pixel_um:.2f}", "1.000" if (mr, mc) in anch else "0.500"])
                        n_lab += 1
        print(f"  {n_lab} markers inside the map ({len(anch)} of them seen directly, the rest from the lattice)")
    px, py = px - px[0], py - py[0]
    tick("positions + extra marker searches")

    anchored = {t[0] for t in assigned}
    print(f"  {len(anchored)} / {N} pictures anchored by a labelled marker ({len(assigned)} marker sightings)")
    missing = [i + 1 for i in range(N) if i not in anchored]
    if missing and tmpl_p is not None:
        print(f"  pictures without marker ({len(missing)}): {missing[:40]}{' ...' if len(missing) > 40 else ''}")
    drift = np.hypot(px - nomx, py - nomy) * a.pixel_um
    print(f"  deviation from nominal stage grid: mean {drift.mean():.1f} um, max {drift.max():.1f} um")

    with open(out / "tile_positions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "file", "row", "col", "x_um", "y_um", "marker_anchored"])
        for i in range(N):
            w.writerow([i + 1, paths[i].name, r_idx[i], c_idx[i],
                        f"{px[i] * a.pixel_um:.3f}", f"{py[i] * a.pixel_um:.3f}", int(i in anchored)])
    with open(out / "marker_detections.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "file", "label", "x_px_in_tile", "y_px_in_tile", "score"])
        for i, cx, cy, mr, mc, s in assigned:
            w.writerow([i + 1, paths[i].name, label_of(mr, mc, a.label_order),
                        f"{cx:.2f}", f"{cy:.2f}", f"{s:.3f}"])
    finish(paths, px, py, assigned, W, H, pitch_px, a, out, fresh=True)


def edge_report(assigned, mm_found, a):
    """How many of the markers on the outer ring (first/last marker row and column) were recognised."""
    R, C = a.marker_rows, a.marker_cols
    # markers SEEN in a picture (the map overlay lists every lattice marker, seen or not)
    got = {(t[3], t[4]) for t in assigned} | {k for k, v in (mm_found or {}).items() if (v[2] if isinstance(v, (tuple, list)) and len(v) > 2 else 1.0) >= 0.99}
    sides = {f"row {chr(65)}": [(0, c) for c in range(C)], f"row {chr(65 + R - 1)}": [(R - 1, c) for c in range(C)],
             f"column {chr(65)}": [(r, 0) for r in range(R)], f"column {chr(65 + C - 1)}": [(r, C - 1) for r in range(R)]}
    ring = {k for v in sides.values() for k in v}
    miss = sorted(ring - got)
    print(f"  edge markers seen in a picture: {len(ring & got)} / {len(ring)}  ("
          + ", ".join(f"{n} {len(set(v) & got)}/{len(v)}" for n, v in sides.items()) + ")"
          + (f"; missing: {', '.join(label_of(r, c, a.label_order) for r, c in miss[:40])}" if miss else ""))


def write_map_info(out, paths, px, py, assigned, W, H, pitch_px, a, crop):
    """Everything another tool (gnr_compare.py) needs to put this map into chip coordinates:
    chip_um = (tile position + pixel in tile) * pixel_um - origin_um, origin = position of marker AA.
    Mosaic pixel of a frame pixel P: (P - p_min) * scale - crop."""
    import json
    origin = None
    if assigned:
        origin = [float(np.mean([px[i] + cx - mc * pitch_px for i, cx, cy, mr, mc, s in assigned]) * a.pixel_um),
                  float(np.mean([py[i] + cy - mr * pitch_px for i, cx, cy, mr, mc, s in assigned]) * a.pixel_um)]
    info = {
        "folder": str(Path(a.folder).resolve()), "files": [p.name for p in paths], "rows": a.rows, "cols": a.cols,
        "pixel_um": a.pixel_um, "width": W, "height": H, "step_um": a.step_um, "step_y_um": a.step_y_um,
        "marker_rows": a.marker_rows, "marker_cols": a.marker_cols, "pitch_um": a.pitch_um,
        "label_order": a.label_order, "origin_um": origin,
        "picture_affine": None if PIC_AFFINE is None else [[float(x) for x in r_] for r_ in PIC_AFFINE], "stitch_version": STITCH_VERSION, "n_anchored": len({t[0] for t in assigned}),
        "flatfield": bool(a.flatfield), "equalize": bool(a.equalize), "contrast": bool(a.contrast),
        "mosaic": {"scale": a.scale, "p_min": [float(px.min()), float(py.min())],
                   "crop": [int(crop[0]), int(crop[1])] if crop else [0, 0]},
    }
    (out / "map_info.json").write_text(json.dumps(info, indent=1))


def finish(paths, px, py, assigned, W, H, pitch_px, a, out, fresh):
    """Render the full mosaic (+ overview map) or, with --roi, only a full-resolution region."""
    flat_up = None
    fresh_bc, fresh_ct = fresh, fresh
    if getattr(a, "even_brightness", False) or (out / "even_brightness.json").exists():
        # even brightness (even_brightness.py): full-resolution shading pattern + per-picture gains matched in the
        # overlaps. Solved when the map is stitched, or when it was made with an older version.
        a.flatfield, a.equalize = True, True
        try:
            import even_brightness
            if fresh or not even_brightness.is_current(out):
                print("Even brightness and contrast ...", flush=True)
                even_brightness.apply_pics(out, paths, a.rows, a.cols, a.pixel_um, px, py)
                fresh_ct = True                  # contrast stretch measured again for the new brightness
            fresh_bc = False                     # use the shading pattern / gains just written
        except Exception as e:  # noqa: BLE001
            print(f"  even brightness not done ({e}) - using the brightness model from the overlaps")
    if a.flatfield:
        ff = out / "flatfield.npy"
        if ff.exists() and not fresh_bc:
            S = np.load(ff)
        else:
            print("Estimating common shading pattern ...")
            S = compute_flatfield(paths, a)
            np.save(ff, S)
        flat_up = cv2.resize(S, (W, H), interpolation=cv2.INTER_LINEAR)
    gains = get_gains(paths, px, py, W, H, a, out, flat_up, fresh_bc) if a.equalize else None
    contrast = get_contrast(paths, gains, flat_up, a, out, fresh_ct) if a.contrast else None
    tick("brightness / contrast")

    if a.roi:
        if not assigned:
            sys.exit("--roi needs marker detections (use --template)")
        window = roi_window(px, py, assigned, pitch_px, a)
        name = f"roi_{a.roi[0].upper()}_{a.roi[1].upper()}"
        print(f"Rendering region {a.roi[0].upper()}..{a.roi[1].upper()} ...")
        mm, ix, iy, sw, sh, origin = render(paths, px, py, W, H, a, out / f"{name}.tif", window, gains, flat_up, contrast)
        draw_map(mm, ix, iy, sw, sh, px, py, assigned, a, out / f"{name}_map.png", origin)
        if max(mm.shape) <= 16000:
            cv2.imwrite(str(out / f"{name}.png"), np.ascontiguousarray(mm))
        shape = mm.shape
        del mm
        gc.collect()
        finalize_tiff(out / f"{name}.tif", shape, um_per_px=a.pixel_um / a.scale)
        print(f"Done. See {out / (name + '.tif')} (and .png / _map.png)")
        return
    crop = valid_window(px, py, W, H, a) if a.crop_valid else None
    print("Rendering mosaic ...")
    mm, ix, iy, sw, sh, origin = render(paths, px, py, W, H, a, out / "mosaic.tif", None, gains, flat_up, contrast)
    tick("rendering")
    (out / "mosaic_window.txt").write_text(f"{crop[0]} {crop[1]}" if crop else "0 0")
    mm_found = load_canvas_markers(out, px, py, a, origin)
    if mm_found:
        print(f"  markers recognised in the stitched overview: {len(mm_found)} (list: markers_in_mosaic.csv)")
    edge_report(assigned, mm_found, a)
    draw_map(mm, ix, iy, sw, sh, px, py, assigned, a, out / "map_preview.png", origin, mm_found)
    shape = mm.shape
    del mm
    gc.collect()
    finalize_tiff(out / "mosaic.tif", shape, crop=crop, um_per_px=a.pixel_um / a.scale)
    write_map_info(out, paths, px, py, assigned, W, H, pitch_px, a, crop)
    tick("writing TIFF")
    try:   # marker positions in final map pixels for the GUI overlay
        cx0, cy0 = (crop[0], crop[1]) if crop else (0, 0)
        mp = {}
        for i, cx, cy, mr, mc, s_ in assigned:
            mp.setdefault((mr, mc), []).append(((px[i] - px.min() + cx) * a.scale - origin[0],
                                                (py[i] - py.min() + cy) * a.scale - origin[1]))
        rows_ = {k: (*np.mean(v, axis=0), 0) for k, v in mp.items()}
        for k, v in (mm_found or {}).items():
            rows_[k] = (v[0], v[1], 1)
        with open(out / "view_markers.csv", "w", newline="") as f:
            w_ = csv.writer(f)
            w_.writerow(["label", "x", "y", "from_overview"])
            for (mr, mc), (x, y, o) in sorted(rows_.items()):
                w_.writerow([label_of(mr, mc, a.label_order), f"{x - cx0:.1f}", f"{y - cy0:.1f}", o])
    except Exception as e:
        print(f"  (marker overlay file not written: {e})")
    if a.open:
        open_file(out / "map_preview.png")
    print(f"Done. See {out}/mosaic.tif, map_preview.png (overview incl. border; green = markers found in the stitched overview, "
          f"red outline = picture without marker), tile_positions.csv, marker_detections.csv, markers_in_mosaic.csv")


def ask(prompt, default="", on_eof=""):
    try:
        s = input(f"{prompt} [{default}]: ").strip().strip('"')
    except EOFError:
        return on_eof or default
    return s or default


def run(args):
    try:
        main(args)
    except SystemExit as e:
        if e.code not in (None, 0):
            print(f"\n  !! {e.code}")


def _images():
    try:
        return sorted((p for p in Path(FOLDER).iterdir() if p.suffix.lower() in IMG_EXT), key=order_key)
    except OSError:
        return []


def _resolutions(W, H):
    """(scale, name, speed) choices with the approximate size of the map for these pictures."""
    out = []
    for sc, name, speed in ((0.25, "Overview", "fast"), (0.5, "Medium", "moderate"), (1.0, "Full resolution", "slow, large file")):
        um = FOV_UM / W
        w = ((COLS - 1) * STEP_UM + FOV_UM) / um * sc
        h = ((ROWS - 1) * STEP_Y_UM + FOV_UM * H / W) / um * sc
        out.append((sc, name, speed, int(w), int(h), w * h / 1e9))
    return out


def _choose_resolution(W, H, default):
    print("\n  Resolution of the map:")
    res = _resolutions(W, H)
    for n, (sc, name, speed, w, h, gb) in enumerate(res, 1):
        print(f"    {n}  {name:<16} {w:>6} x {h:<6} px  (~{gb:.1f} GB before compression)  - {speed}")
    ch = ask("  Choose 1-3", str(default))
    return str(res[int(ch) - 1][0]) if ch in ("1", "2", "3") else str(res[default - 1][0])


def _pick_and_check(base):
    """Pick the marker with the mouse, then show what is detected in picture 1 and let the user confirm."""
    while True:
        print("\n  A picture window will open: drag a box tightly around ONE marker and press ENTER.")
        print("  (Choose a part that is the same in all markers, e.g. the cross - not a letter.)")
        run(base + ["--pick-template"])
        if not Path(TEMPLATE).exists():
            return False
        print("\n  Checking the marker detection on picture 1 ...")
        run(base + ["--debug-picture", "1"])
        ok = ask("  Do the red boxes in debug_markers.png sit on real markers? (y = yes, n = pick again)", "y")
        if ok.lower().startswith("y"):
            return True


def menu():
    global FOLDER
    print("\n" + "=" * 64 + "\n   SEM MAP STITCHING\n" + "=" * 64)
    imgs = _images()
    while len(imgs) != ROWS * COLS:
        print(f"\n  Pictures folder: {FOLDER}\n  !! found {len(imgs)} pictures, expected {ROWS * COLS} ({ROWS} x {COLS}).")
        new = ask("  Type the correct folder path (or press Enter to continue anyway)", "")
        if not new:
            break
        FOLDER = new
        imgs = _images()
    W = H = 2048
    if imgs:
        img = cv2.imread(str(imgs[0]), cv2.IMREAD_UNCHANGED)
        if img is not None:
            H, W = img.shape[:2]
    base = lambda: ["--folder", FOLDER, "--out", OUT, "--rows", str(ROWS), "--cols", str(COLS)]
    while True:
        have_t = Path(TEMPLATE).exists()
        res_dir = Path(OUT)
        have_r = (res_dir / "tile_positions.csv").exists() and (res_dir / "mosaic.tif").exists()
        rec = "1" if not have_r else "4"
        mark = lambda k: "   <-- recommended next step" if k == rec else ""
        print("\n" + "-" * 64)
        print(f"  Pictures : {len(imgs)} found ({W} x {H} px each)  {'OK' if len(imgs) == ROWS * COLS else 'CHECK FOLDER'}")
        print(f"  Marker   : {'selected' if have_t else 'not selected yet'}")
        print(f"  Map      : {'already stitched (' + str(res_dir) + ')' if have_r else 'not made yet'}")
        print("-" * 64)
        print(f"  1  START  - make the whole map (guides you through everything){mark('1')}")
        print("  2  Choose the marker again")
        print("  3  Check marker detection on a picture")
        print(f"  4  Zoom / re-render at another resolution or a region (fast){mark('4')}")
        print("  5  Open the results folder")
        print("  6  Quit")
        print("  (just press ENTER to take the recommended step)")
        ch = ask("\n  Your choice", rec, on_eof="6")
        if ch == "1":
            if have_r and not ask("  A map already exists and will be replaced. Continue? (y/n)", "y").lower().startswith("y"):
                continue
            if have_t:
                if not ask("  Use the existing marker selection? (y = yes, n = choose again)", "y").lower().startswith("y"):
                    if not _pick_and_check(base()):
                        continue
            elif not _pick_and_check(base()):
                continue
            sc = _choose_resolution(W, H, 2)
            print("\n  Stitching ... this can take a while; progress is shown below.\n")
            run(base() + ["--scale", sc, "--open"])
            print(f"\n  Finished. Results are in: {OUT}\n  Next: option 4 to zoom into a region at full resolution.")
        elif ch == "2":
            _pick_and_check(base())
        elif ch == "3":
            if not have_t:
                print("\n  Please choose the marker first (option 2).")
                continue
            run(base() + ["--debug-picture", ask("  Picture number (1 - %d)" % (ROWS * COLS), "1")])
            print("  No red boxes or wrong ones? Choose option 2 to pick the marker again.")
        elif ch == "4":
            if not have_r:
                print("\n  No map yet - choose 1 (START) first.")
                continue
            sc = _choose_resolution(W, H, 3)
            roi = ask("  Region between two markers, e.g. AA CC (press Enter for the whole map)", "")
            run(base() + ["--render-only", "--scale", sc, "--open"] + (["--roi"] + roi.upper().split()[:2] if roi else []))
        elif ch == "5":
            open_file(res_dir)
        elif ch.lower() in ("6", "q"):
            break
        else:
            print("\n  Please type a number from 1 to 6.")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        menu()
    else:
        main()
