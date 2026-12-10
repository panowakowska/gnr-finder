#!/usr/bin/env python3
"""
GNR Finder - even brightness and contrast over the whole map.
  v1 (2 Dec 2026)  per-picture brightness / contrast from each picture's own background + noise, 64 x 64 shading.
  v2 (3 Dec 2026)  shading at FULL resolution (the dark band at the right edge of every picture is only ~60-100 px
                   wide), neighbouring pictures matched in their overlaps (rows and, on 26 x 39 maps, columns),
                   in the overlap the picture that is not at its dark, noisy edge is preferred (stitch_sem.py),
                   on by default for new maps ("Even brightness and contrast" in GNR Finder).

Why
  The SEM pictures of a map differ a lot: the brightness was changed during the acquisition (chip 50 before map: the
  substrate jumps from ~0.3 to ~0.55 of full scale at picture row 15, with unchanged noise = a brightness offset),
  contrast and noise drift slowly over the rows (a gain drift), and every picture has the same scan shading
  (left edge ~+10 %, right edge ~-25 %, falling off within the last ~100 pixels). The brightness model that
  stitch_sem.py solves from the overlaps alone stays at "no change" on 26 x 26 maps (no overlap between picture rows).

What it does (all linear and smooth - no information is lost, the resolution is untouched)
  1. Shading pattern common to all pictures (flatfield.npy, full picture size): column profile x row profile, each
     the median over all pictures at full resolution, times a smooth 2-D remainder. Every picture is divided by it.
  2. Per picture: a plane fitted to its background (robust: lines, particles, flake edges and charging spots are left
     out) -> brightness offset + slow tilt across the picture, set to the map's common background level.
  3. Per picture: gain = (common noise) / (noise of this picture), 0.5 ... 2 -> the same contrast everywhere.
  4. Neighbours matched: in every overlap (4 pieces along it) the two pictures must show the same brightness; small
     offset + tilt corrections are solved for all pictures together (least squares, outliers down-weighted), held
     near step 2 where there is no overlap.
  Stored in the slots stitch_sem.py / gnr_compare.py / gnr_ml.py already use: flatfield.npy and tile_gains.csv
  (gain, offset, grad_x, grad_y). The original SEM pictures are never changed. Every line keeps its contrast relative
  to the noise (what the search and the ML check measure).
  Not done, on purpose: local histogram equalisation (CLAHE) or removing the background on a small scale (they change
  line contrast differently in bright and dark parts, amplify noise and flatten the flake / substrate contrast).

Usage (MAPDIR = the picture folder or its _gnr_finder_map)
  python even_brightness.py check   MAPDIR [--review RESULTS\\compare]   numbers + preview, changes nothing
  python even_brightness.py apply   MAPDIR    keeps the previous setup once in _previous_brightness\\, writes the new
                                              one; then re-render the map and search again
  python even_brightness.py restore MAPDIR    back to the setup before the first apply (then re-render)
  --folder PICTURES   read the pictures from another place (the map keeps its own folder entry)
"""
import argparse
import csv
import json
import math
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stitch_sem as ss  # noqa: E402

VERSION = 2
K = 8                  # pictures are measured at 1/8 size for planes and overlaps; shading + noise at full resolution
MARK = "even_brightness.json"
PREV = "_previous_brightness"
CACHE = "even_brightness_cache.npz"


# ------------------------------------------------------------------------------------------ the pictures of a map
class Pics:
    """Pictures of one map: paths, grid, pixel size, positions (frame px, as stitch_sem.py places them)."""

    def __init__(self, paths, rows, cols, pixel_um, px, py, out):
        self.paths, self.rows, self.cols, self.pixel_um = list(paths), int(rows), int(cols), float(pixel_um)
        self.P = np.stack([np.asarray(px, float), np.asarray(py, float)], 1)
        self.out = Path(out)

    @classmethod
    def of_map(cls, mapdir, folder=None):
        mapdir = Path(mapdir)
        mi = _read_info(mapdir)
        base = Path(folder) if folder else Path(mi["folder"])
        rows = list(csv.DictReader(open(mapdir / "tile_positions.csv")))
        P = np.array([[float(r["x_um"]), float(r["y_um"])] for r in rows]) / mi["pixel_um"]
        return cls([base / f for f in mi["files"]], mi["rows"], mi["cols"], mi["pixel_um"], P[:, 0], P[:, 1], mapdir)


def _read_info(mapdir):
    # plain read: the stored Windows paths stay exactly as they are
    with open(Path(mapdir) / "map_info.json", encoding="utf-8") as fh:
        return json.JSONDecoder().decode(fh.read())


def _write_info_flags(mapdir):
    """flatfield + equalize on in map_info.json, nothing else changed."""
    f = Path(mapdir) / "map_info.json"
    if not f.exists():
        return
    mi = _read_info(mapdir)
    mi["flatfield"], mi["equalize"] = True, True
    f.write_text(json.JSONEncoder(indent=1).encode(mi))


def _noise(img):
    """Pixel noise: spread of neighbouring-pixel differences along the scan lines (central 96 % of them, so lines,
    edges and particles do not count). Not the median-based estimate: the SEM pictures hold 8-bit steps, on which a
    median moves in coarse jumps (picture-to-picture noise differences of 30 % were missed)."""
    H, W = img.shape
    c = img[H // 8:7 * H // 8, W // 8:7 * W // 8]
    d = np.diff(c, axis=1).ravel()
    lo, hi = np.percentile(d, [2, 98])
    d = d[(d > lo) & (d < hi)]
    return float(np.std(d) / 0.8806 / math.sqrt(2))


def read_all(pics, verbose=True):
    """Per picture: 1/8-size copy, noise, column and row profile at full resolution (cached; resumes when cut off)."""
    cf, part = pics.out / CACHE, pics.out / ("part_" + CACHE)
    N = len(pics.paths)
    if cf.exists():
        z = np.load(cf)
        if "noise2" in z and len(z["noise2"]) == N:
            return z["thumbs"], z["noise2"], z["colp"], z["rowp"]
    th, no, cp, rp = [], [], [], []
    if part.exists():
        z = np.load(part)
        if "noise2" in z:
            th, no, cp, rp = list(z["thumbs"]), list(z["noise2"]), list(z["colp"]), list(z["rowp"])
    t0 = time.time()

    def measure(p):
        im = ss.load_gray(p)
        H, W = im.shape
        return (cv2.resize(im, (W // K, H // K), interpolation=cv2.INTER_AREA), _noise(im),
                np.median(im[::2], axis=0), np.median(im[:, ::2], axis=1))

    # pictures are measured in parallel (reading, medians and percentiles release Python's lock), in blocks of 50 so
    # that the partial cache is saved exactly as before
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(ss.n_workers()) as ex:
        for b0 in range(len(no) - len(no) % 50, N, 50):
            todo = list(range(max(b0, len(no)), min(N, b0 + 50)))
            for r in ex.map(measure, [pics.paths[n] for n in todo]):
                th.append(r[0]); no.append(r[1]); cp.append(r[2]); rp.append(r[3])
            n = todo[-1] if todo else b0
            if (n + 1) % 50 == 0:
                np.savez(part, thumbs=np.array(th, np.float32), noise2=np.array(no, np.float32),
                         colp=np.array(cp, np.float32), rowp=np.array(rp, np.float32))
                if verbose:
                    print(f"  even brightness: read {n + 1}/{N} pictures ({time.time() - t0:.0f} s)", flush=True)
    th, no, cp, rp = (np.array(x, np.float32) for x in (th, no, cp, rp))
    np.savez_compressed(cf, thumbs=th, noise2=no, colp=cp, rowp=rp)
    if part.exists():
        part.unlink()
    return th, no, cp, rp


# ------------------------------------------------------------------------------------------ the model
GAIN_MAX = 1.3   # largest per-picture contrast factor (was 2.0 until 10 Dec 2026)


def usable(th, colp, rowp):
    """Pictures the brightness model can learn from: not mostly black (their profile medians are > 0)."""
    ok = (np.median(colp, axis=1) > 0) & (np.median(rowp, axis=1) > 0) & \
         (np.median(th.reshape(len(th), -1), axis=1) > 0)
    ok &= np.isfinite(th.reshape(len(th), -1)).all(axis=1)
    return ok if ok.sum() >= max(1, len(ok) // 2) else np.ones(len(ok), bool)


def shading(th, colp, rowp):
    """Shading pattern common to all pictures, at full picture size (H x W), mean 1."""
    def prof(p, s):
        q = p / np.median(p, axis=1, keepdims=True)
        m = np.median(q, axis=0)
        m = cv2.GaussianBlur(m.reshape(1, -1).astype(np.float32), (0, 0), s).ravel()
        return m / m.mean()
    Px, Py = prof(colp, 1.5), prof(rowp, 3.0)
    H, W = len(Py), len(Px)
    h, w = th.shape[1:]
    sep_t = cv2.resize(np.outer(Py, Px).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    q = th / sep_t[None] / np.median(th.reshape(len(th), -1), axis=1)[:, None, None]
    R = cv2.GaussianBlur(np.median(q, axis=0).astype(np.float32), (0, 0), 3.0)
    R = cv2.resize(R / R.mean(), (W, H), interpolation=cv2.INTER_LINEAR)
    S = np.outer(Py, Px).astype(np.float32) * R
    return (S / S.mean()).astype(np.float32)


def _grid(h, w):
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    return (xs + 0.5) / w - 0.5, (ys + 0.5) / h - 0.5      # the -0.5 .. 0.5 coordinates of the gains model


def plane(u):
    """Robust plane b0 + bx*x + by*y through the background of a (shading-corrected) 1/8 picture."""
    h, w = u.shape
    X, Y = _grid(h, w)
    v = cv2.medianBlur(u.astype(np.float32), 5)            # thin lines and noise out
    A = np.stack([np.ones(h * w), X.ravel(), Y.ravel()], 1)
    z = v.ravel().astype(np.float64)
    keep = np.ones(z.size, bool)
    for _ in range(6):
        c, *_ = np.linalg.lstsq(A[keep], z[keep], rcond=None)
        r = z - A @ c
        s = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-6
        keep = np.abs(r) < 2.0 * s                         # particles, flake edges, charging spots out
    return c                                               # b0, bx, by


def apply_to(t, S_t, g):
    """A (1/8 or full) picture with the shading pattern and the picture's gains applied (as gnr_compare.Map does)."""
    h, w = t.shape
    X, Y = _grid(h, w)
    return (t / S_t) * g[0] + g[1] + g[2] * X + g[3] * Y


def overlaps(pics, h, w, min_px=3):
    """Neighbouring pairs (right and below) with their overlap in 1/8-size pixels: (i, j, dx, dy, x0, x1, y0, y1)."""
    P = pics.P / K
    out = []
    for i in range(len(P)):
        r, c = divmod(i, pics.cols)
        for j in ([i + 1] if c + 1 < pics.cols else []) + ([i + pics.cols] if r + 1 < pics.rows else []):
            if j >= len(P):
                continue
            dx, dy = int(round(P[j, 0] - P[i, 0])), int(round(P[j, 1] - P[i, 1]))
            x0, x1, y0, y1 = max(0, dx), min(w, w + dx), max(0, dy), min(h, h + dy)
            if x1 - x0 >= min_px and y1 - y0 >= min_px:
                out.append((i, j, dx, dy, x0, x1, y0, y1))
    return out


def match_neighbours(pics, C, noise, nseg=4, prior=0.5, verbose=True):
    """Offset + tilt corrections [do, dgx, dgy] per picture so that neighbours agree in their overlaps."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import lsqr
    N, h, w = C.shape
    ov = overlaps(pics, h, w)
    rows, cols, vals, rhs = [], [], [], []
    eq = 0
    sig = float(np.median(noise))
    for i, j, dx, dy, x0, x1, y0, y1 in ov:
        a = C[i][y0:y1, x0:x1]
        b = C[j][y0 - dy:y1 - dy, x0 - dx:x1 - dx]
        along_x = (x1 - x0) >= (y1 - y0)
        L = (x1 - x0) if along_x else (y1 - y0)
        for k in range(nseg):
            s0, s1 = k * L // nseg, (k + 1) * L // nseg
            if s1 - s0 < 2:
                continue
            sa = a[:, s0:s1] if along_x else a[s0:s1]
            sb = b[:, s0:s1] if along_x else b[s0:s1]
            if along_x:
                xi = (x0 + (s0 + s1) / 2) / w - 0.5
                yi = ((y0 + y1) / 2) / h - 0.5
            else:
                xi = ((x0 + x1) / 2) / w - 0.5
                yi = (y0 + (s0 + s1) / 2) / h - 0.5
            xj, yj = xi - dx / w, yi - dy / h
            d = float(np.median(sb) - np.median(sa))           # what i must gain relative to j here
            for col, v in ((3 * i, 1.0), (3 * i + 1, xi), (3 * i + 2, yi), (3 * j, -1.0), (3 * j + 1, -xj), (3 * j + 2, -yj)):
                rows.append(eq); cols.append(col); vals.append(v)
            rhs.append(d)
            eq += 1
    if eq == 0:
        if verbose:
            print("  even brightness: no overlaps between the pictures - each picture set on its own", flush=True)
        return np.zeros((N, 3)), 0
    n_obs = eq
    # prior: corrections stay small where nothing ties a picture to its neighbours
    for i in range(N):
        for k, wgt in enumerate((prior, prior * 2, prior * 2)):
            rows.append(eq); cols.append(3 * i + k); vals.append(wgt); rhs.append(0.0)
            eq += 1
    rows, cols, vals, rhs = np.array(rows), np.array(cols), np.array(vals), np.array(rhs)
    wts = np.ones(eq)
    for _ in range(3):                                          # robust: overlaps that disagree lose weight
        A = coo_matrix((vals * wts[rows], (rows, cols)), shape=(eq, 3 * N)).tocsr()
        x = lsqr(A, rhs * wts, atol=1e-10, btol=1e-10, iter_lim=20000)[0]
        r = A @ x / np.maximum(wts, 1e-9) - rhs
        s = 1.4826 * np.median(np.abs(r[:n_obs])) + 0.1 * sig
        wts[:n_obs] = 1.0 / np.sqrt(1.0 + (r[:n_obs] / (3 * s)) ** 2)
    return x.reshape(N, 3), len(ov)


def solve(pics, th, no, colp, rowp, verbose=True):
    """flatfield (H x W) and per-picture [gain, offset, grad_x, grad_y]."""
    # pictures that are mostly black (beam off, dropout: e.g. Ch85 after 603/629, 50-70 % zeros) have a median of 0;
    # dividing by it made the shading pattern NaN and with it every offset - the whole map came out black
    ok = usable(th, colp, rowp)
    if verbose and not ok.all():
        bad = [int(k) + 1 for k in np.flatnonzero(~ok)]
        print(f"  even brightness: {len(bad)} mostly black picture(s) left out of the brightness model: "
              f"{', '.join(map(str, bad[:20]))}{' ...' if len(bad) > 20 else ''}", flush=True)
    S = shading(th[ok], colp[ok], rowp[ok])
    h, w = th.shape[1:]
    S_t = cv2.resize(S, (w, h), interpolation=cv2.INTER_AREA)
    P = np.array([plane(t / S_t) for t in th])
    # each picture its own contrast factor (v1 smoothed it over 3 x 3 pictures: a single noisier picture stood out)
    # (capped at GAIN_MAX: Ch85 before has pictures with 3-6x less noise than the rest; boosting them 2x made the map
    # look harsh and patchy - "too much contrast")
    gain = np.clip(np.median(no[ok]) / np.maximum(no, 1e-6), 1.0 / GAIN_MAX, GAIN_MAX)
    T = float(np.median(P[ok, 0]))
    G = np.stack([gain, T - gain * P[:, 0], -gain * P[:, 1], -gain * P[:, 2]], 1)
    C = np.array([apply_to(t, S_t, G[i]) for i, t in enumerate(th)])
    corr, n_ov = match_neighbours(pics, C, no * gain, verbose=verbose)
    G[:, 1:] += corr
    if verbose:
        print(f"  even brightness: gain {gain.min():.2f} ... {gain.max():.2f}, {n_ov} overlaps matched", flush=True)
    return S, G, T


# ------------------------------------------------------------------------------------------ check
def _levels(imgs):
    """Background level of each picture, measured independently of the plane fit: 30th percentile of its centre."""
    h, w = imgs.shape[1:]
    return np.array([np.percentile(t[h // 4:3 * h // 4, w // 4:3 * w // 4], 30) for t in imgs])


def seams(pics, imgs, noise):
    """Brightness step between neighbouring pictures in their overlap, in units of the pixel noise."""
    h, w = imgs.shape[1:]
    st = [abs(float(np.median(imgs[i][y0:y1, x0:x1]) - np.median(imgs[j][y0 - dy:y1 - dy, x0 - dx:x1 - dx])))
          for i, j, dx, dy, x0, x1, y0, y1 in overlaps(pics, h, w)]
    return np.array(st) / float(np.median(noise))


def edge_band(imgs, noise, band=2):
    """Right / left edge band (last `band` 1/8-pixels = 16 px) minus the picture centre, in units of the noise."""
    h, w = imgs.shape[1:]
    c = np.median(imgs[:, :, w // 2 - 2:w // 2 + 2], axis=(1, 2))
    r = np.median(imgs[:, :, -band:], axis=(1, 2))
    l = np.median(imgs[:, :, :band], axis=(1, 2))
    return float(np.median(r - c) / np.median(noise)), float(np.median(l - c) / np.median(noise))


def current(pics, th):
    """The pictures as the map uses them now (its flatfield.npy / tile_gains.csv)."""
    out = pics.out
    try:
        mi = _read_info(out)
    except OSError:
        mi = {}
    h, w = th.shape[1:]
    G = None
    if mi.get("equalize", True) and (out / "tile_gains.csv").exists():
        r = list(csv.DictReader(open(out / "tile_gains.csv")))
        if len(r) == len(th):
            G = np.array([[float(x["gain"]), float(x["offset"]), float(x["grad_x"]), float(x["grad_y"])] for x in r])
    S_t = np.ones((h, w), np.float32)
    if mi.get("flatfield") and (out / "flatfield.npy").exists():
        S_t = cv2.resize(np.load(out / "flatfield.npy"), (w, h), interpolation=cv2.INTER_AREA)
    imgs = np.array([apply_to(t, S_t, G[i]) if G is not None else t / S_t for i, t in enumerate(th)])
    return imgs, (G[:, 0] if G is not None else np.ones(len(th)))


def check(mapdir, review=None, folder=None):
    pics = Pics.of_map(mapdir, folder)
    print(f"Checking {pics.out} ...", flush=True)
    th, no, cp, rp = read_all(pics)
    S, G, T = solve(pics, th, no, cp, rp)
    h, w = th.shape[1:]
    S_t = cv2.resize(S, (w, h), interpolation=cv2.INTER_AREA)
    cur, cur_gain = current(pics, th)
    new = np.array([apply_to(t, S_t, G[i]) for i, t in enumerate(th)])
    out = {"version": VERSION}
    for tag, imgs, nn in (("now", cur, no * cur_gain), ("even", new, no * G[:, 0])):
        L = _levels(imgs)
        st = seams(pics, imgs, nn)
        er, el = edge_band(imgs, nn)
        out[tag] = {"background_spread_x_noise": float(np.std(L) / np.median(nn)),
                    "noise_spread_%": float(100 * np.std(nn) / np.median(nn)),
                    "seam_step_median_x_noise": float(np.median(st)) if st.size else None,
                    "seam_step_95pct_x_noise": float(np.percentile(st, 95)) if st.size else None,
                    "right_edge_band_x_noise": er, "left_edge_band_x_noise": el}
        o = out[tag]
        sm = (f"seams median {o['seam_step_median_x_noise']:.2f} / 95 % {o['seam_step_95pct_x_noise']:.2f} x noise"
              if st.size else "no overlaps (no seams to measure)")
        print(f"  {tag:5s}: background spread {o['background_spread_x_noise']:.1f} x noise, {sm}, noise spread "
              f"{o['noise_spread_%']:.0f} %, edge band right {er:+.1f} / left {el:+.1f} x noise", flush=True)
    out["gain_range"] = [float(G[:, 0].min()), float(G[:, 0].max())]
    if review:
        out["gnrs"] = gnr_check(pics, S, G, Path(review))
    out["preview"] = str(preview(pics, cur, new))
    (pics.out / "even_brightness_check.json").write_text(json.dumps(out, indent=1))
    print(f"  details: {pics.out / 'even_brightness_check.json'}; preview: {out['preview']}")
    return out


def preview(pics, cur, new, r0=None, c0=0, nr=6, nc=8):
    P = pics.P / K
    r0 = max(0, pics.rows // 2 - nr // 2) if r0 is None else r0
    idx = [r * pics.cols + c for r in range(r0, min(r0 + nr, pics.rows)) for c in range(c0, min(c0 + nc, pics.cols))]
    h, w = cur.shape[1:]
    o = P[idx].min(0)
    Wc, Hc = int(round(P[idx, 0].max() - o[0])) + w + 1, int(round(P[idx, 1].max() - o[1])) + h + 1
    out = []
    for imgs in (cur, new):
        canvas = np.zeros((Hc, Wc), np.float32)
        for i in idx:
            x, y = int(round(P[i, 0] - o[0])), int(round(P[i, 1] - o[1]))
            canvas[y:y + h, x:x + w] = imgs[i]
        v = canvas[canvas > 0]
        lo, hi = np.percentile(v, [0.5, 99.5])        # the same display stretch for the whole block
        out.append(np.clip((canvas - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8))
    f = pics.out / "even_brightness_preview.png"
    cv2.imwrite(str(f), np.hstack([out[0], np.full((Hc, 12), 255, np.uint8), out[1]]))
    return f


def gnr_check(pics, S, G, review):
    """Your confirmed GNRs measured in the picture as it is now and with even brightness (and CLAHE, for comparison):
    line contrast / noise and line width must not change."""
    import gnr_ml
    rows = list(csv.DictReader(open(review / "candidates.csv")))
    labs = gnr_ml.review_labels(review, rows)
    gnrs = [r for r, l in zip(rows, labs) if l == 1 and not (r.get("manual") or "").strip()]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    res = []
    for r in gnrs:
        i = int(r["after_picture"]) - 1
        raw = ss.load_gray(pics.paths[i])
        H, W = raw.shape
        ev = apply_to(raw, cv2.resize(S, (W, H), interpolation=cv2.INTER_LINEAR), G[i])
        cl = clahe.apply((np.clip(raw, 0, 1) * 65535).astype(np.uint16)).astype(np.float32) / 65535
        m = {}
        for tag, im in (("raw", raw), ("even", ev), ("clahe", cl)):
            f = gnr_ml.candidate_features(r, gnr_ml.ArrayImg((im * 255).astype(np.float32) + 1e-3), None, pics.pixel_um,
                                          float(r["x_in_picture"]), float(r["y_in_picture"]), None)
            m[tag] = {"contrast_z": f["contrast_z"], "width_um": f["width_um"]}
        res.append({"id": r["id"], "marker": r["near_marker"], **m})
        print(f"  GNR #{r['id']:>5} {r['near_marker']}: contrast/noise raw {m['raw']['contrast_z']:5.2f}, even "
              f"{m['even']['contrast_z']:5.2f}, CLAHE {m['clahe']['contrast_z']:5.2f}   width raw {m['raw']['width_um']:.2f}, "
              f"even {m['even']['width_um']:.2f}, CLAHE {m['clahe']['width_um']:.2f} um", flush=True)
    return res


# ------------------------------------------------------------------------------------------ apply / restore
def write(pics, S, G, T):
    out = pics.out
    prev = out / PREV
    if not prev.exists():                                  # the setup before the first apply is kept (never overwritten)
        prev.mkdir()
        for f in ("tile_gains.csv", "flatfield.npy", "contrast.txt", "map_info.json"):
            if (out / f).exists():
                shutil.copy2(out / f, prev / f)
    np.save(out / "flatfield.npy", S)
    with open(out / "tile_gains.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["index", "gain", "offset", "grad_x", "grad_y"])
        for i, g in enumerate(G):
            w.writerow([i + 1] + [f"{v:.6f}" for v in g])
    if (out / "contrast.txt").exists():
        try:
            (out / "contrast.txt").unlink()                # the contrast stretch is measured again when rendering
        except OSError:
            pass                                           # (stitch_sem.py measures it again anyway after an apply)
    _write_info_flags(out)
    (out / MARK).write_text(json.dumps({"version": VERSION, "date": time.strftime("%Y-%m-%d %H:%M"), "background": T,
                                        "gain_range": [float(G[:, 0].min()), float(G[:, 0].max())]}, indent=1))


def apply(mapdir, folder=None):
    pics = Pics.of_map(mapdir, folder)
    th, no, cp, rp = read_all(pics)
    S, G, T = solve(pics, th, no, cp, rp)
    write(pics, S, G, T)
    print(f"Even brightness (v{VERSION}) written for {pics.out}. Re-render the map, then search again.")


def apply_pics(out, paths, rows, cols, pixel_um, px, py):
    """Used by stitch_sem.py while stitching (map_info.json may not exist yet)."""
    pics = Pics(paths, rows, cols, pixel_um, px, py, out)
    th, no, cp, rp = read_all(pics)
    S, G, T = solve(pics, th, no, cp, rp)
    write(pics, S, G, T)
    return S, G


def is_current(out):
    f = Path(out) / MARK
    if not f.exists():
        return False
    try:
        if int(json.loads(f.read_text()).get("version", 1)) < VERSION:
            return False
        # a model with NaN (made before mostly black pictures were left out) drew the whole map black: solve again
        g = Path(out) / "tile_gains.csv"
        if g.exists() and "nan" in g.read_text().lower():
            return False
        return True
    except (ValueError, OSError):
        return False


def restore(mapdir):
    mapdir = Path(mapdir)
    prev = mapdir / PREV
    if not prev.exists():
        sys.exit(f"No previous setup in {prev}")
    for f in ("tile_gains.csv", "flatfield.npy", "contrast.txt", "map_info.json"):
        if (prev / f).exists():
            shutil.copy2(prev / f, mapdir / f)
        elif f in ("flatfield.npy", "tile_gains.csv") and (mapdir / f).exists():
            (mapdir / f).unlink()                          # did not exist before
    if (mapdir / MARK).exists():
        (mapdir / MARK).unlink()
    print(f"Previous brightness setup restored for {mapdir}. Re-render the map "
          f"(and switch off \"Even brightness\" in GNR Finder, or it is applied again).")


def _gui_template():
    """The marker template GNR Finder uses (its settings file), else marker_template.png next to the program folder."""
    f = HERE / "sem_gui" / "target" / "release" / "sem_gui_settings.txt"
    try:
        for line in f.read_text().splitlines():
            if line.startswith("template=") and Path(line[9:].strip()).exists():
                return line[9:].strip()
    except OSError:
        pass
    return str(HERE.parent / "marker_template.png")


def _gui_maps():
    f = HERE / "sem_gui" / "target" / "release" / "sem_gui_settings.txt"
    out = []
    try:
        for line in f.read_text().splitlines():
            for k in ("before=", "after="):
                if line.startswith(k) and line[len(k):].strip():
                    out.append(line[len(k):].strip())
    except OSError:
        pass
    if not out:
        sys.exit("No maps set in GNR Finder - drop the picture folders onto the .bat file.")
    return out


def redraw(mapdir):
    """Draw a stitched map again (positions kept) with even brightness, with the settings stored in the map, then the
    GUI zoom cache; then the aligned before map of every results folder next to the maps that uses this map."""
    mapdir = Path(mapdir)
    mi = _read_info(mapdir)
    step = mi["step_um"][0] if isinstance(mi["step_um"], list) else mi["step_um"]
    args = ["--folder", mi["folder"], "--out", str(mapdir), "--rows", str(mi["rows"]), "--cols", str(mi["cols"]),
            "--step-um", str(step), "--template", _gui_template(), "--scale", str(mi["mosaic"]["scale"]),
            "--seam-um", "2", "--render-only", "--even-brightness"]
    if mi.get("step_y_um"):
        args += ["--step-y-um", str(mi["step_y_um"])]
    if mi["mosaic"].get("crop") == [0, 0]:
        args += ["--no-crop"]
    print(f"\n=== Drawing {mapdir.parent.name} again (even brightness v{VERSION}) ...", flush=True)
    ss.main(args)
    print("Zoom cache for GNR Finder ...", flush=True)
    ss.main(["--make-view-cache", str(mapdir / "mosaic.tif")])


def redraw_comparisons(mapdirs):
    """Aligned before map of each results folder (next to the maps) whose comparison uses one of `mapdirs`."""
    import gnr_compare
    done = set(str(Path(m).resolve()).lower() for m in mapdirs)
    roots = {Path(m).resolve().parent.parent for m in mapdirs}
    for root in roots:
        for ci in root.glob("*/compare/compare_info.json"):
            try:
                info = json.loads(ci.read_text())
            except (OSError, ValueError):
                continue
            b, a = info.get("before", ""), info.get("after", "")
            if str(Path(b).resolve()).lower() not in done and str(Path(a).resolve()).lower() not in done:
                continue
            if not Path(b).exists() or not Path(a).exists() or not (ci.parent / "alignment.csv").exists():
                continue
            print(f"\n=== Aligned before map of {ci.parent} ...", flush=True)
            gnr_compare.main(["--before", b, "--after", a, "--out", str(ci.parent), "--render-only"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["check", "apply", "restore", "redraw"])
    ap.add_argument("mapdir", nargs="*", help="map folder(s); redraw without any: the before + after maps set in GNR Finder")
    ap.add_argument("--review", help="results folder (compare) with your G decisions, to measure your GNRs")
    ap.add_argument("--folder", help="read the pictures from this folder instead of the one in map_info.json")
    a = ap.parse_args(argv)
    if not a.mapdir:
        if a.cmd != "redraw":
            ap.error("give the map folder")
        a.mapdir = _gui_maps()
        print("Maps set in GNR Finder: " + ", ".join(a.mapdir), flush=True)
    dirs = []
    for m in a.mapdir:
        d = Path(m.strip().strip('"'))
        if not (d / "map_info.json").exists() and (d / "_gnr_finder_map" / "map_info.json").exists():
            d = d / "_gnr_finder_map"                     # the picture folder was given
        if not (d / "map_info.json").exists():
            sys.exit(f"{d}: no stitched map here (map_info.json) - stitch the map in GNR Finder first.")
        dirs.append(d)
    for d in dirs:
        {"check": lambda: check(d, a.review, a.folder), "apply": lambda: apply(d, a.folder),
         "restore": lambda: restore(d), "redraw": lambda: redraw(d)}[a.cmd]()
    if a.cmd == "redraw":
        redraw_comparisons(dirs)
        print("\nDone. Open the results folder in GNR Finder again (or restart it) to see the new maps.")


if __name__ == "__main__":
    main()
