#!/usr/bin/env python3
"""
GNR Finder - machine-learning check of the candidates: "is this line a GNR or not?"

The search in gnr_compare.py finds every NEW thin bright line inside hBN flakes. Many of them are not GNRs
(folds, cracks, bubble borders, partly re-imaged old lines ...). This script learns from YOUR decisions
(G / X in the review panel -> review.csv) what a real GNR looks like, and gives every candidate a probability.

What it looks at (per candidate, measured in the after mosaic and in the pixel-aligned before map):
  - contrast and width of the line (cross profile), how continuous it is along its length, how straight
  - whether it continues beyond its ends (scratches / folds run on, GNRs end)
  - whether the two sides of the line differ (flake border, thick/thin step)
  - whether the before map shows the same line, or a parallel one close by (allowing ~1.5 um misalignment)
  - texture of the surroundings, and the numbers the search already gives (score, length, pair ...)
Learned from YOUR GNRs as well (since 30 Nov 2026):
  - where a GNR ends: from the line ends dragged in the GUI (corrected GNRs) the program learns at what strength a
    GNR stops: following the line outwards from its middle, the end is where the line signal stays below a learned
    fraction of its middle strength for a learned distance. Every candidate gets fitted ends (fit_* columns) and is
    measured on the fitted stretch. Used only if it finds the corrected ends better than the search does (tested on
    lines it did not learn from).
Training data that comes with the program
  The folder training_sets/ next to this script holds training sets that are always learned from (the distribution
  ships the reviews of whoever trained the model). A colleague's own training therefore adds to that knowledge and
  never starts from zero. To combine everybody's reviews: collect the ml_training_set.json of each results folder
  (results folder/compare/) into training_sets/, train, and make a new distribution.
Shared learning (several users)
  With a shared folder (GUI setting, or --shared / environment variable GNR_SHARED_DIR) every user's reviewed lines
  are written there as a training set (training_sets/*.json: measurements, decisions, corrected ends - no pictures).
  Training uses ALL training sets in the folder and saves the model there (gnr_model.json); everybody's GNR Finder
  then uses the newest model. The pictures never leave the computer they are on: each computer measures its own
  lines.
  - how a GNR looks: the average cross-section of your confirmed GNRs (width, peak shape, fall-off to the sides);
    how well a candidate matches it is measured (tmpl_corr, tmpl_rms).
The model is a regularised logistic regression on these ~20 numbers: with only a few dozen GNRs a small,
transparent model is much safer than a neural network, and it needs nothing but numpy + opencv + tifffile.

"No mistakes" policy
  The model never deletes a candidate. It (1) re-orders the list so the likely GNRs come first, and (2) sets a
  "safe threshold": the probability below which none of your confirmed GNRs fell in leave-one-out testing,
  lowered by a safety margin. Candidates below it are marked "unlikely" (ml_class = 0) but stay in the list.

Safety (since 30 Nov 2026)
  - Every trained model is kept in model_history/ next to this script (with history.csv: date, numbers, used or not).
  - A new model is NOT used if it is clearly worse than the current one: leave-one-out AUC below 0.75; or, on the
    reviewed lines the current model never learned from (e.g. a new chip), an AUC more than 0.05 below the current
    model's on the same lines, or a much smaller "unlikely" share there (since 9 Dec 2026 - before, the new model's
    AUC on all chips was compared with the old model's on its own, easier lines); a training set the current model
    learned from is missing, or far fewer reviewed lines.
    It is still saved in model_history/ ("refused") so it can be looked at; --force uses it anyway.
  - Lines reviewed differently in two training sets are listed; each training set is checked against a model
    trained on all the others (reviews that disagree strongly are listed).
  - review.csv is copied to RESULTS/review_backups/ at every training.
  - python gnr_ml.py restore --list / restore N / restore original   go back to an earlier model.
  - A training set that should not be learned from: move it into training_sets/_excluded/.

Usage (results folder = the folder with candidates.csv and review.csv)
  python gnr_ml.py train  RESULTS [RESULTS2 ...]   learn from the reviewed candidates of one or more chips
  python gnr_ml.py score  RESULTS                  add ml_prob / ml_class to candidates.csv and sort by it
  python gnr_ml.py report RESULTS                  leave-one-out test: how well does it separate GNRs?
  python gnr_ml.py restore [--list | N | FILE | original] [--results RESULTS]   use an earlier model again

  The model is saved next to this script as gnr_model.json. After "train", gnr_compare.py scores every new
  search automatically. Review more candidates (G / X) and train again: the model improves with every chip.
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
import tifffile

HERE = Path(__file__).resolve().parent
MODEL = HERE / "gnr_model.json"
ORIGINAL = HERE / "gnr_model_original.json"      # the model the distribution came with
HIST = HERE / "model_history"
HIST_KEEP = 60
MIN_AUC = 0.75             # a new model below this leave-one-out AUC is never used (without --force)
MAX_AUC_DROP = 0.05        # ... nor one that is this much worse than the current model
MAX_REJECT_DROP = 0.25     # ... nor one that marks a much smaller share of the not-GNRs "unlikely"
TRAINING_SET_VERSION = 1


def shared_dir(arg=None):
    """The shared learning folder (argument, else environment variable GNR_SHARED_DIR), or None."""
    import os
    d = arg or os.environ.get("GNR_SHARED_DIR", "")
    d = d.strip().strip('"')
    if not d:
        return None
    p = Path(d)
    try:
        p.mkdir(parents=True, exist_ok=True)
        (p / "training_sets").mkdir(exist_ok=True)
        return p
    except OSError as e:
        print(f"  shared folder {p} not reachable ({e}) - learning only from this computer", flush=True)
        return None


def model_path(shared=None, for_reading=True):
    """The model to use: the newer of the shared model and the one next to this script."""
    cands = [MODEL]
    if shared is not None:
        cands.append(Path(shared) / "gnr_model.json")
    ok = [c for c in cands if c.exists()]
    if not ok:
        return MODEL
    return max(ok, key=lambda c: c.stat().st_mtime)
FEATURE_VERSION = 5


# ------------------------------------------------------------------------------------------ tiled TIFF windows
class TiledTiff:
    """Read small windows of a huge tiled TIFF (mosaic.tif, before_aligned.tif) without loading it."""

    def __init__(self, path, cache_tiles=512):
        self.tf = tifffile.TiffFile(str(path))
        self.page = self.tf.pages[0]
        self.H, self.W = self.page.shape[:2]
        self.tiled = self.page.is_tiled
        if self.tiled:
            self.th, self.tw = self.page.tilelength, self.page.tilewidth
            self.ntx = (self.W + self.tw - 1) // self.tw
        else:
            self.full = self.page.asarray()
        self.cache, self.cache_max = {}, cache_tiles

    def _tile(self, ty, tx):
        k = (ty, tx)
        t = self.cache.get(k)
        if t is None:
            idx = ty * self.ntx + tx
            off, n = self.page.dataoffsets[idx], self.page.databytecounts[idx]
            if n == 0:
                t = np.zeros((self.th, self.tw), np.uint8)
            else:
                fh = self.tf.filehandle
                fh.seek(off)
                t = self.page.decode(fh.read(n), idx)[0]
                t = np.asarray(t).reshape(t.shape[-3], t.shape[-2]) if t.ndim > 2 else t
            if len(self.cache) >= self.cache_max:
                self.cache.pop(next(iter(self.cache)))
            self.cache[k] = t
        return t

    def window(self, x0, y0, x1, y1):
        """Pixels [y0:y1, x0:x1] as float32; outside the image = NaN."""
        out = np.full((y1 - y0, x1 - x0), np.nan, np.float32)
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, self.W), min(y1, self.H)
        if cx1 <= cx0 or cy1 <= cy0:
            return out
        if not self.tiled:
            out[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0] = self.full[cy0:cy1, cx0:cx1]
            return out
        for ty in range(cy0 // self.th, (cy1 - 1) // self.th + 1):
            for tx in range(cx0 // self.tw, (cx1 - 1) // self.tw + 1):
                t = self._tile(ty, tx)
                gy0, gx0 = ty * self.th, tx * self.tw
                sy0, sx0 = max(cy0, gy0), max(cx0, gx0)
                sy1, sx1 = min(cy1, gy0 + self.th), min(cx1, gx0 + self.tw)
                out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = t[sy0 - gy0:sy1 - gy0, sx0 - gx0:sx1 - gx0]
        return out


class ArrayImg:
    """An image already in memory (one original SEM picture), with the TiledTiff window() interface."""

    def __init__(self, a):
        self.a = a
        self.H, self.W = a.shape

    def window(self, x0, y0, x1, y1):
        out = np.full((y1 - y0, x1 - x0), np.nan, np.float32)
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, self.W), min(y1, self.H)
        if cx1 > cx0 and cy1 > cy0:
            out[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0] = self.a[cy0:cy1, cx0:cx1]
        return out


def strip(img_reader, cx, cy, ang_deg, half_len, half_w):
    """Line-aligned strip: rows = across the line (-half_w..half_w), columns = along it (-half_len..half_len).
    Pixel units; zero (non-imaged) pixels become NaN."""
    r = int(math.ceil(math.hypot(half_len, half_w))) + 3
    x0, y0 = int(math.floor(cx)) - r, int(math.floor(cy)) - r
    win = img_reader.window(x0, y0, x0 + 2 * r + 1, y0 + 2 * r + 1)
    win[win == 0] = np.nan          # black = no picture in the mosaic
    a = math.radians(ang_deg)
    ux, uy = math.cos(a), math.sin(a)          # along the line
    vx, vy = -uy, ux                           # across
    u = np.arange(-half_len, half_len + 1, dtype=np.float32)
    v = np.arange(-half_w, half_w + 1, dtype=np.float32)
    U, V = np.meshgrid(u, v)
    mx = (cx - x0) + U * ux + V * vx
    my = (cy - y0) + U * uy + V * vy
    valid = np.isfinite(win).astype(np.float32)
    w0 = np.nan_to_num(win, nan=0.0)
    s = cv2.remap(w0, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderValue=0)
    m = cv2.remap(valid, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderValue=0)
    s[m < 0.99] = np.nan
    return s


# ------------------------------------------------------------------------------------------ features
FEATURES = [
    "log_after_sigma", "log_score", "length_um", "before_strength", "before_coverage", "has_pair",
    "contrast_z", "width_um", "continuity", "ridge_cv", "wiggle_um", "run_on", "side_step",
    "side_texture", "brightness", "before_ridge", "before_near_ridge", "before_profile_corr", "diff_contrast_z",
    "end_sharpness", "recentre_um",
    # hBN flake: GNRs start at a flake edge and grow inwards, along crystal directions (30 / 60 deg)
    # (the angle to the flake borders modulo 30 deg is measured too but not used: the detected flake outlines are
    #  too ragged to give the crystal directions - tested on chip 50, no gain)
    "end_near_edge_um", "far_end_depth_um", "mean_depth_um",
    # how much the cross-section looks like your confirmed GNRs (template of their average cross-section)
    "tmpl_corr", "tmpl_rms",
]
# raw measurements kept per candidate (not model inputs themselves): cross-section on a fixed um grid
XP_V = [round(-1.5 + 0.05 * k, 2) for k in range(61)]           # -1.5 ... +1.5 um across the line
RAW = [f"xp{k}" for k in range(len(XP_V))]
# Measurements that depend on your decisions about OTHER lines (not cached in ml_features.csv, computed when training
# and scoring). gnr_aligned: a confirmed GNR (G, or added by hand) lies within ALIGN_R_UM, at a multiple of 30 deg
# (+- ALIGN_TOL_DEG) - GNRs in one flake follow its crystal directions. Tested 9 Dec 2026 (cross-validated, chip 50 +
# Ch84): Ch84 AUC 0.76 -> 0.87, chip 50 unchanged (0.97); on Ch84 7 of 20 GNRs have such a partner, 2 of 537 others.
CONTEXT = ["gnr_aligned"]
MODEL_FEATURES = FEATURES + CONTEXT
ALIGN_R_UM = 20.0
ALIGN_TOL_DEG = 3.0


def aligned_flags(xy, ang, is_gnr):
    """1 for every line that has ANOTHER confirmed GNR within ALIGN_R_UM (centre to centre) at 0/30/60/90 deg."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    ang = np.asarray(ang, float)
    g = np.nonzero(np.asarray(is_gnr, bool))[0]
    out = np.zeros(len(ang))
    if len(g) == 0:
        return out
    for n in range(len(ang)):
        d = np.hypot(xy[g, 0] - xy[n, 0], xy[g, 1] - xy[n, 1])
        da = np.abs((ang[g] - ang[n] + 15.0) % 30.0 - 15.0)
        if np.any((d < ALIGN_R_UM) & (d > 0.5) & (da < ALIGN_TOL_DEG) & (g != n)):
            out[n] = 1.0
    return out
FIT = ["fit_dx_um", "fit_dy_um", "fit_angle_deg", "fit_length_um"]


def _nanmed(x, axis=None):
    with np.errstate(all="ignore"):
        return np.nanmedian(x, axis=axis)


def _noise(S):
    """Pixel noise: MAD of neighbouring-pixel differences along the line (structure-free direction)."""
    d = np.diff(S, axis=1).ravel()
    d = d[np.isfinite(d)]
    if d.size < 20:
        return np.nan
    return max(1.4826 * float(np.median(np.abs(d - np.median(d)))) / math.sqrt(2), 0.3)


def _ridge(S, c, core_w, s0, s1):
    """Per column: centre (max within +-core_w rows) minus mean of the two side bands (rows s0..s1 away)."""
    cen = np.nanmax(S[c - core_w:c + core_w + 1], axis=0)
    left = np.nanmean(S[c - s1:c - s0 + 1], axis=0)
    right = np.nanmean(S[c + s0:c + s1 + 1], axis=0)
    return cen - 0.5 * (left + right), left, right


def refine(A, cx, cy, ang, hl, pix):
    """The search reports the centre and direction of a line only roughly (+-1 um, a few degrees). Find the
    offset across (+-1.5 um) and the angle (+-4 deg) where the line is strongest, so every measurement is centred."""
    hw = int(round(2.5 / pix))
    sh = int(round(1.5 / pix))
    cw = max(1, int(round(0.25 / pix)))
    s0, s1 = int(round(0.7 / pix)), int(round(1.6 / pix))
    best = (-1e9, 0.0, 0)
    for da in (-4, -3, -2, -1, 0, 1, 2, 3, 4):
        S = strip(A, cx, cy, ang + da, hl, hw)
        prof = _nanmed(S, axis=1)
        if not np.isfinite(prof).any():
            continue
        for d in range(-sh, sh + 1):
            c = hw + d
            if c - s1 < 0 or c + s1 >= len(prof):
                continue
            v = np.nanmax(prof[c - cw:c + cw + 1]) - 0.5 * (np.nanmean(prof[c - s1:c - s0 + 1])
                                                         + np.nanmean(prof[c + s0:c + s1 + 1]))
            if np.isfinite(v) and v > best[0]:
                best = (v, da, d)
    _, da, d = best
    a = math.radians(ang + da)
    return cx - d * math.sin(a), cy + d * math.cos(a), ang + da, abs(d) * pix, abs(da)


def flake_maps(mask, pix):
    """Signed distance to the flake border (px, + inside) and the border orientation field of one picture."""
    m = mask.astype(np.uint8)
    sd = cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    sm = cv2.GaussianBlur(m.astype(np.float32), (0, 0), max(1.0, 0.3 / pix))
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
    return sd.astype(np.float32), gx, gy


def flake_features(flake, cx, cy, ang, L_px, pix):
    """Where the line lies in its flake, and its angle to the flake borders modulo 30 deg."""
    sd, gx, gy = flake
    H, W = sd.shape
    a = math.radians(ang)
    ux, uy = math.cos(a), math.sin(a)
    t = np.linspace(-0.5, 0.5, 41) * L_px
    xs = np.clip(np.round(cx + t * ux).astype(int), 0, W - 1)
    ys = np.clip(np.round(cy + t * uy).astype(int), 0, H - 1)
    d = sd[ys, xs] * pix                                   # um, + inside the flake
    e0, e1 = float(d[0]), float(d[-1])
    f = {"end_near_edge_um": min(abs(e0), abs(e1)), "far_end_depth_um": max(e0, e1), "mean_depth_um": float(d.mean())}
    # flake borders within 40 um: their direction, folded onto the 30 deg lattice of hBN edges
    r = int(40 / pix)
    x0, x1, y0, y1 = max(int(cx) - r, 0), min(int(cx) + r + 1, W), max(int(cy) - r, 0), min(int(cy) + r + 1, H)
    wx, wy = gx[y0:y1, x0:x1], gy[y0:y1, x0:x1]
    mag = np.hypot(wx, wy)
    sel = mag > 0.2 * (mag.max() if mag.size else 0)
    if sel.sum() >= 30:
        th = np.arctan2(wy[sel], wx[sel]) + np.pi / 2          # border direction
        w = mag[sel]
        C, S = float((w * np.cos(12 * th)).sum()), float((w * np.sin(12 * th)).sum())
        R = math.hypot(C, S) / float(w.sum())
        th0 = math.degrees(math.atan2(S, C) / 12)
        f["angle_to_edges_deg"] = abs((ang - th0 + 15) % 30 - 15)
        f["edge_lattice"] = R
    else:
        f["angle_to_edges_deg"] = 7.5      # no flake border nearby: neutral
        f["edge_lattice"] = 0.0
    return f


def candidate_features(row, A, B, pix, cx=None, cy=None, flake=None):
    L_um = float(row["length_um"])
    hl_core = 0.5 * L_um / pix
    ext = 3.0 / pix
    hw = int(round(4.0 / pix))
    if cx is None:
        cx, cy = float(row["mosaic_x"]), float(row["mosaic_y"])
    # line corrected by hand in the GUI (end marks dragged): centre moved by adj_dx/dy um
    cx += float(row.get("adj_dx_um") or 0) / pix
    cy += float(row.get("adj_dy_um") or 0) / pix
    ang = float(row["angle_deg"])
    cx, cy, ang, moved_um, turned_deg = refine(A, cx, cy, ang, hl_core * 0.8, pix)
    SA = strip(A, cx, cy, ang, hl_core + ext, hw)
    SB = strip(B, cx, cy, ang, hl_core + ext, hw) if B is not None else None
    # light smoothing along the line (0.4 um) - the line is straight, noise is not
    k = max(3, int(round(0.4 / pix)) | 1)
    SAs = cv2.blur(np.nan_to_num(SA, nan=np.nanmean(SA) if np.isfinite(SA).any() else 0), (k, 1))
    SAs[~np.isfinite(SA)] = np.nan
    c = hw
    ncol = SA.shape[1]
    core = np.zeros(ncol, bool)
    i0, i1 = int(round(ext)), ncol - int(round(ext))
    core[i0:i1] = True
    ends = np.zeros(ncol, bool)
    e = int(round(0.5 / pix))
    ends[:max(i0 - e, 0)] = True
    ends[min(i1 + e, ncol):] = True

    core_w = max(1, int(round(0.25 / pix)))
    s0, s1 = int(round(0.7 / pix)), int(round(1.6 / pix))
    noise = _noise(SA[:, core]) if core.any() else np.nan
    f = {}
    f["log_after_sigma"] = math.log1p(max(float(row.get("after_sigma") or 0), 0))
    f["log_score"] = math.log1p(max(float(row.get("score") or 0), 0))
    f["length_um"] = L_um
    bs = row.get("before_strength", "")
    f["before_strength"] = float(bs) if bs not in ("", None) else 0.3
    f["before_coverage"] = float(row.get("before_coverage") or 0)
    f["has_pair"] = 1.0 if (row.get("pair_with") or "").strip() else 0.0

    rA, lA, rgA = _ridge(SAs, c, core_w, s0, s1)
    rc = rA[core]
    rc_f = rc[np.isfinite(rc)]
    contrast = float(np.median(rc_f)) if rc_f.size else 0.0
    nz = noise if noise == noise else 1.0
    f["contrast_z"] = contrast / nz
    f["continuity"] = float(np.mean(rc_f > 2.0 * nz)) if rc_f.size else 0.0
    f["ridge_cv"] = float(np.std(rc_f) / (abs(np.mean(rc_f)) + nz)) if rc_f.size else 1.0
    ro = rA[ends]
    ro = ro[np.isfinite(ro)]
    f["run_on"] = float(np.median(ro) / (abs(contrast) + nz)) if ro.size else 0.0
    # end sharpness: drop of the ridge within 1 um after each end, relative to contrast
    m = int(round(1.0 / pix))
    seg_in = np.concatenate([rA[i0:i0 + m], rA[max(i1 - m, 0):i1]])
    seg_out = np.concatenate([rA[max(i0 - m, 0):i0], rA[i1:i1 + m]])
    seg_in, seg_out = seg_in[np.isfinite(seg_in)], seg_out[np.isfinite(seg_out)]
    f["end_sharpness"] = float((np.mean(seg_in) - np.mean(seg_out)) / (abs(contrast) + nz)) \
        if seg_in.size and seg_out.size else 0.0

    f["recentre_um"] = moved_um

    prof = _nanmed(SAs[:, core], axis=1)
    if np.isfinite(prof).sum() > 2 * s1:
        base = 0.5 * (np.nanmean(prof[c - s1:c - s0 + 1]) + np.nanmean(prof[c + s0:c + s1 + 1]))
        p = prof - base
        pk = np.nanmax(p[c - core_w:c + core_w + 1])
        above = np.where(p >= 0.5 * pk)[0] if pk > 0 else np.array([c])
        # contiguous run around the centre
        lo = hi = c
        while lo - 1 >= 0 and (lo - 1) in above:
            lo -= 1
        while hi + 1 < len(p) and (hi + 1) in above:
            hi += 1
        f["width_um"] = (hi - lo + 1) * pix
    else:
        f["width_um"] = 0.0
    # straightness: position of the maximum across the line, per column, after removing a linear trend
    band = SAs[c - int(round(0.8 / pix)):c + int(round(0.8 / pix)) + 1][:, core]
    okc = np.isfinite(band).all(axis=0)
    if okc.sum() > 10:
        pos = np.argmax(band[:, okc], axis=0).astype(float)
        x = np.arange(pos.size)
        pos -= np.polyval(np.polyfit(x, pos, 1), x)
        f["wiggle_um"] = float(np.std(pos)) * pix
    else:
        f["wiggle_um"] = 1.0
    st = (lA - rgA)[core]
    st = st[np.isfinite(st)]
    f["side_step"] = float(abs(np.median(st)) / (abs(contrast) + nz)) if st.size else 0.0
    sides = np.concatenate([SAs[:c - s0][:, core].ravel(), SAs[c + s0 + 1:][:, core].ravel()])
    sides = sides[np.isfinite(sides)]
    f["side_texture"] = float(np.std(sides) / nz) if sides.size else 0.0
    f["brightness"] = float(np.mean(sides) / 255.0) if sides.size else 0.0

    # before map at the same place
    if SB is not None and np.isfinite(SB[:, core]).mean() > 0.5:
        SBs = cv2.blur(np.nan_to_num(SB, nan=np.nanmean(SB)), (k, 1))
        SBs[~np.isfinite(SB)] = np.nan
        nb = _noise(SB[:, core])
        nb = nb if nb == nb else nz
        rB, _, _ = _ridge(SBs, c, core_w, s0, s1)
        rb = rB[core]
        rb = rb[np.isfinite(rb)]
        f["before_ridge"] = float(np.median(rb) / (abs(contrast) + nz)) if rb.size else 0.0
        # strongest parallel ridge within +-1.5 um across (misalignment / shifted old line)
        best = -1e9
        sh = int(round(2.0 / pix))
        for d in range(-sh, sh + 1):
            cc = c + d
            if cc - s1 < 0 or cc + s1 >= SBs.shape[0]:
                continue
            r_, _, _ = _ridge(SBs, cc, core_w, s0, s1)
            r_ = r_[core]
            r_ = r_[np.isfinite(r_)]
            if r_.size:
                best = max(best, float(np.median(r_)))
        f["before_near_ridge"] = best / (abs(contrast) + nz) if best > -1e9 else 0.0
        pb = _nanmed(SBs[:, core], axis=1)
        okp = np.isfinite(prof) & np.isfinite(pb)
        f["before_profile_corr"] = float(np.corrcoef(prof[okp], pb[okp])[0, 1]) \
            if okp.sum() > 5 and np.std(prof[okp]) > 0 and np.std(pb[okp]) > 0 else 0.0
        # after minus (gain-matched) before
        a_c, b_c = SAs[:, core], SBs[:, core]
        okk = np.isfinite(a_c) & np.isfinite(b_c)
        if okk.sum() > 50:
            g = np.std(a_c[okk]) / max(np.std(b_c[okk]), 1e-3)
            D = a_c - g * (b_c - np.nanmean(b_c)) - np.nanmean(a_c)
            rD, _, _ = _ridge(D, c, core_w, s0, s1)
            rD = rD[np.isfinite(rD)]
            f["diff_contrast_z"] = float(np.median(rD) / nz) if rD.size else 0.0
        else:
            f["diff_contrast_z"] = f["contrast_z"]
    else:
        f["before_ridge"] = 0.0
        f["before_near_ridge"] = 0.0
        f["before_profile_corr"] = 0.0
        f["diff_contrast_z"] = f["contrast_z"]
    if flake is not None:
        f.update(flake_features(flake, cx, cy, ang, 2 * hl_core, pix))
    else:
        f.update({"end_near_edge_um": 0.0, "far_end_depth_um": 0.0, "mean_depth_um": 0.0,
                  "angle_to_edges_deg": 7.5, "edge_lattice": 0.0})
    # cross-section of the line on a fixed um grid, normalised (sides = 0, peak = 1): compared with the average
    # cross-section of your confirmed GNRs (tmpl_corr / tmpl_rms, computed later)
    xp = np.full(len(XP_V), np.nan)
    if np.isfinite(prof).sum() > 2 * s1:
        vv_px = (np.arange(len(prof)) - c) * pix
        ok = np.isfinite(prof)
        xi = np.interp(XP_V, vv_px[ok], prof[ok])
        va = np.abs(np.array(XP_V))
        base = float(np.mean(xi[(va >= 0.7) & (va <= 1.5)]))
        peak = float(np.max(xi[va <= 0.3]))
        if peak - base > 1e-6:
            xp = (xi - base) / (peak - base)
    for kk, vv in f.items():
        if not np.isfinite(vv):
            f[kk] = 0.0
    f["tmpl_corr"], f["tmpl_rms"] = 0.0, 1.0          # filled in by template_features()
    for k, v in zip(RAW, xp):
        f[k] = float(v)
    return f


def template_features(f, tmpl):
    """How well the cross-section of a line matches the GNR template (average cross-section of confirmed GNRs)."""
    xp = np.array([f.get(k, np.nan) for k in RAW], float)
    t = np.asarray(tmpl, float)
    ok = np.isfinite(xp) & np.isfinite(t)
    if ok.sum() < 20 or np.std(xp[ok]) < 1e-6 or np.std(t[ok]) < 1e-6:
        return 0.0, 1.0
    core = ok & (np.abs(np.array(XP_V)) <= 1.0)
    return float(np.corrcoef(xp[ok], t[ok])[0, 1]), float(np.sqrt(np.mean((xp[core] - t[core]) ** 2)))


def gnr_template(feats, labels, exclude=None):
    """Average normalised cross-section of the confirmed GNRs (optionally without one of them)."""
    P = [np.array([f[k] for k in RAW], float) for n, (f, l) in enumerate(zip(feats, labels))
         if l == 1 and f is not None and n != exclude]
    P = [x for x in P if np.isfinite(x).sum() > 40]
    if not P:
        return None
    return np.nanmedian(np.array(P), axis=0)


# ----------------------------------------------------------------------------------------------- learned ends
END_EXT_UM = 4.0         # how far beyond the found ends a line is followed
END_GRID = [(th, sm, gap) for th in (0.35, 0.45, 0.55, 0.65) for sm in (0.5, 1.0) for gap in (1.0, 2.0)]


def _box(x, n):
    """Moving mean (NaN-aware) over n samples."""
    n = max(1, int(n))
    v = np.nan_to_num(x, nan=0.0)
    w = np.isfinite(x).astype(float)
    k = np.ones(n)
    num, den = np.convolve(v, k, "same"), np.convolve(w, k, "same")
    with np.errstate(all="ignore"):
        return np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)


def line_scan(AI, BI, sd, cx, cy, ang, L_px, pix, ext_um=END_EXT_UM):
    """The line followed along its direction, beyond its found ends: per position (t, um from the centre) the line
    strength relative to its middle (rel), in noise units (z), and the depth in the flake."""
    cx, cy, ang, _, _ = refine(AI, cx, cy, ang, 0.4 * L_px, pix)
    hl = L_px / 2 + ext_um / pix
    hw = int(round(4.0 / pix))
    S = strip(AI, cx, cy, ang, hl, hw)
    k = max(3, int(round(0.4 / pix)) | 1)
    Ss = cv2.blur(np.nan_to_num(S, nan=np.nanmean(S) if np.isfinite(S).any() else 0), (k, 1))
    Ss[~np.isfinite(S)] = np.nan
    core_w = max(1, int(round(0.25 / pix)))
    s0, s1 = int(round(0.7 / pix)), int(round(1.6 / pix))
    with np.errstate(all="ignore"):
        rA, _, _ = _ridge(Ss, hw, core_w, s0, s1)
    t = (np.arange(S.shape[1]) - (S.shape[1] - 1) / 2) * pix
    mid = np.abs(t) <= 0.35 * L_px * pix
    nz = _noise(S[:, mid]) if mid.any() else np.nan
    nz = nz if nz == nz else 1.0
    mr = rA[mid]
    mr = mr[np.isfinite(mr)]
    level = max(float(np.median(mr)) if mr.size else nz, nz)
    u = (math.cos(math.radians(ang)), math.sin(math.radians(ang)))
    if sd is not None:
        H, W = sd.shape
        xs = np.clip(np.round(cx + t / pix * u[0]).astype(int), 0, W - 1)
        ys = np.clip(np.round(cy + t / pix * u[1]).astype(int), 0, H - 1)
        depth = sd[ys, xs] * pix
    else:
        depth = np.full_like(t, 5.0)
    return {"cx": cx, "cy": cy, "ang": ang, "t": t, "rel": rA / level, "z": rA / nz,
            "depth": depth, "half": L_px * pix / 2, "pix": pix}


def end_rule(t, rel, pix, th, sm_um, gap_um):
    """Ends of a line (t0, t1 in um): from the middle outwards, the line ends where its smoothed strength stays below
    th x its middle strength for gap_um."""
    t = np.asarray(t, float)
    r = np.nan_to_num(_box(np.asarray(rel, float), max(1, int(round(sm_um / pix)))), nan=0.0)
    c = int(np.argmin(np.abs(t)))
    g = max(1, int(round(gap_um / pix)))
    ends = []
    for step in (-1, 1):
        j, last = c, c
        while 0 <= j < len(t):
            if r[j] >= th:
                last = j
            elif abs(j - last) >= g:
                break
            j += step
        ends.append(float(t[last] + step * pix / 2))
    return ends[0], ends[1]


def predict_ends(sc, em):
    """Fitted ends (t0, t1 in um along the scanned line) with the learned end rule em, or None."""
    seg = end_rule(sc["t"], sc["rel"], sc["pix"], em["th"], em["sm_um"], em["gap_um"])
    if seg[1] - seg[0] < 1.0:
        return None
    return seg


def fit_geometry(row, sc, seg, pix):
    """Fitted line as an offset of its centre from the found one (um), angle and length."""
    t0, t1 = seg
    a = math.radians(sc["ang"])
    tm = (t0 + t1) / 2 / pix
    nx, ny = sc["cx"] + tm * math.cos(a), sc["cy"] + tm * math.sin(a)
    dx = (nx - float(row["x_in_picture"])) * pix
    dy = (ny - float(row["y_in_picture"])) * pix
    return dx, dy, sc["ang"] % 180.0, t1 - t0


def corrected_ends(row, adj, sc, pix):
    """The ends you dragged in the GUI (chip um) projected onto the scanned line: (t0, t1) in um."""
    ax, ay, aa, al = adj
    cen = (float(row["x_in_picture"]) + (ax - float(row["chip_x_um"])) / pix,
           float(row["y_in_picture"]) + (ay - float(row["chip_y_um"])) / pix)
    ua = (math.cos(math.radians(aa)), math.sin(math.radians(aa)))
    u = (math.cos(math.radians(sc["ang"])), math.sin(math.radians(sc["ang"])))
    ends = []
    for sgn in (-1, 1):
        px = cen[0] + sgn * ua[0] * al / 2 / pix - sc["cx"]
        py = cen[1] + sgn * ua[1] * al / 2 / pix - sc["cy"]
        ends.append((px * u[0] + py * u[1]) * pix)
    return min(ends), max(ends)


def _exists(p):
    try:
        return p.exists()
    except OSError:
        return False


def _locate(p, res):
    """A path saved in compare_info.json; if the folders were moved, look for its tail next to the results."""
    q = Path(p)
    if _exists(q):
        return q
    parts = [x for x in str(p).replace("\\", "/").split("/") if x]
    for base in [res, *res.parents]:
        for n in range(min(len(parts) - 1, 5), 1, -1):     # longest tail first, at least folder + file
            c = base.joinpath(*parts[-n:])
            if _exists(c):
                return c
    return q


def results_paths(res):
    res = Path(res).resolve()
    info = json.loads((res / "compare_info.json").read_text())
    after_mosaic = _locate(info["after_mosaic"], res)
    info["after"] = str(_locate(info["after"], res))
    if not _exists(after_mosaic):
        after_mosaic = Path(info["after"]) / "mosaic.tif"
    pix = None
    it = after_mosaic.with_name("mosaic.tif.info.txt")
    if it.exists():
        for ln in it.read_text().splitlines():
            if ln.startswith("um_per_px="):
                pix = float(ln.split("=")[1])
    if pix is None:
        mi = json.loads((Path(info["after"]) / "map_info.json").read_text())
        pix = float(mi.get("pixel_um") or mi.get("pix") or 0.135) / float(info.get("scale", 1.0))
    return after_mosaic, res / "before_aligned.tif", pix


_W = {}


def _orig_init(res, before, after, params, ends=None):
    """Worker: the two maps (original 16-bit pictures, brightness-corrected by GNR Finder) + the alignment."""
    import argparse
    sys.path.insert(0, str(HERE))
    import gnr_compare as gc
    A = gc.Map(Path(after), "after map")
    B = gc.Map(Path(before), "before map")
    A.cache = gc.LRU(4, A._load)
    B.cache = gc.LRU(12, B._load)
    A.fcache = gc.LRU(2, (lambda m: (lambda i: gc.flake_mask(m.load(i), m.pix, texture=True)))(A))
    B.fcache = gc.LRU(12, (lambda m: (lambda j: gc.flake_mask(m.load(j), m.pix, texture=True)))(B))
    pairs_of, corr_of = gc.load_alignment(A, B, Path(res), argparse.Namespace(**params))
    _W.update(gc=gc, A=A, B=B, pairs_of=pairs_of, corr_of=corr_of, ends=ends)


FLAKES_FROM_BEFORE = True     # flakes of the after AND the before pictures (False: after picture only, as before 9 Dec 2026)


def search_flakes(gc, A, B, i, js, corr, b_w=None):
    """hBN flakes of after picture i: those seen in the after picture itself AND those of the before pictures placed
    onto it (the search, gnr_compare.detect_tile, takes the flakes from the before map: before growth the flakes are
    clean and clearly visible). Until 9 Dec 2026 only the after picture was used: on chips whose after pictures show
    the flakes dark on a dark, noisy background (Ch84) flakes were missed, and a real GNR got "34 um outside the
    flake" (GNR 1191 of Ch84). Tested 9 Dec 2026: the union keeps chip 50 as good as before (cross-validated AUC
    0.970 vs 0.972) and lets a model trained on chip 50 keep every Ch84 GNR above the safe threshold (1 of 20 lost
    before); the before flakes alone were worse on chip 50 (0.950)."""
    flake = A.flakes(i).copy()
    H, W = flake.shape
    for j in js:
        if corr.get(j) is None:          # left out by the alignment: not used by the search either
            continue
        M = gc.placement(A, i, B, j, corr[j])
        flake |= cv2.warpAffine(B.flakes(j).astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST) > 0
    return flake


def _orig_job(job):
    """All candidates of one after picture: measured in the picture itself and in the before pictures placed
    onto it (the same pixels the search used), plus the flake outline of that picture."""
    i, rows = job
    gc, A, B = _W["gc"], _W["A"], _W["B"]
    try:
        a = A.load(i) * 255.0
        b, w = gc.compose_before(A, i, B, _W["pairs_of"][i], _W["corr_of"][i], (A.H, A.W))
        b = (b * 255.0).astype(np.float32)
        b[w < 0.5] = np.nan
        a[a == 0] = 1e-3          # 0 means "no picture" for the strip sampler
        b[b == 0] = 1e-3
        fl = flake_maps(search_flakes(gc, A, B, i, _W["pairs_of"][i], _W["corr_of"][i], w) if FLAKES_FROM_BEFORE
                        else A.flakes(i), A.pix)
        AI, BI = ArrayImg(a.astype(np.float32)), ArrayImg(b)
        em = _W.get("ends")
        out = []
        for r in rows:
            fit = None
            if r.get("_scan"):                       # training: only the scan of the line (for the end model)
                sc = line_scan(AI, BI, fl[0], float(r["x_in_picture"]), float(r["y_in_picture"]),
                               float(r["angle_deg"]), float(r["length_um"]) / A.pix, A.pix,
                               ext_um=max(END_EXT_UM, float(r.get("_ext") or 0)))
                out.append({"_scan": sc})
                continue
            if em is not None and not r.get("adj_dx_um") and not (r.get("manual") or "").strip():
                # fitted ends (learned from the ends you corrected); the line is measured on the fitted stretch
                sc = line_scan(AI, BI, fl[0], float(r["x_in_picture"]), float(r["y_in_picture"]),
                               float(r["angle_deg"]), float(r["length_um"]) / A.pix, A.pix)
                seg = predict_ends(sc, em)
                if seg is not None:
                    fit = fit_geometry(r, sc, seg, A.pix)
                    r = dict(r, adj_dx_um=fit[0], adj_dy_um=fit[1], angle_deg=f"{fit[2]:.1f}", length_um=f"{fit[3]:.2f}")
            f = candidate_features(r, AI, BI, A.pix, float(r["x_in_picture"]), float(r["y_in_picture"]), fl)
            if fit is not None:
                f.update(dict(zip(FIT, fit)))
            out.append(f)
        return out
    except Exception as e:  # noqa: BLE001
        return [None] * len(rows) if not isinstance(e, KeyboardInterrupt) else None


def _original_maps(res):
    """(before_out, after_out, params) when the original pictures can be read, else None."""
    info = json.loads((res / "compare_info.json").read_text())
    before, after = _locate(info["before"], res), _locate(info["after"], res)
    try:
        for d in (before, after):
            mi = json.loads((d / "map_info.json").read_text())
            if not _exists(Path(mi["folder"]) / mi["files"][0]):
                return None
    except (OSError, KeyError, ValueError):
        return None
    return str(before), str(after), info.get("params", {})


def _workers():
    import os
    n = os.cpu_count() or 2
    try:
        import ctypes  # free memory (Windows): ~0.6 GB per worker
        class MS(ctypes.Structure):
            _fields_ = [("l", ctypes.c_ulong), ("m", ctypes.c_ulong), ("t", ctypes.c_ulonglong), ("a", ctypes.c_ulonglong),
                        ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong),
                        ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]
        st = MS()
        st.l = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        n = min(n, int(st.a / 0.6e9))
    except Exception:  # noqa: BLE001
        pass
    return max(1, min(n - 1, 6))


def _ends_id(ends):
    """Cache key of how the lines were measured: the end model, and where the flake outlines come from."""
    return ("" if not ends else str(ends.get("id", ""))) + ("|fl_ab" if FLAKES_FROM_BEFORE else "")


def extract(res, rows=None, verbose=True, ends=None, scan_only=False, use_cache=True):
    """Features of every candidate in RESULTS/candidates.csv (cached in ml_features.csv). With an end model (ends),
    lines not corrected by hand get fitted ends first and are measured on the fitted stretch (fit_* in the result).
    scan_only: only follow the lines (for learning the ends), nothing cached."""
    res = Path(res)
    cand_csv = res / "candidates.csv"
    rows = rows if rows is not None else list(csv.DictReader(open(cand_csv, newline="")))
    if scan_only:
        rows = [dict(r, _scan="1") for r in rows]
    cache_f = res / "ml_features.csv"
    cache = {}
    eid = _ends_id(ends)
    need = FEATURES + RAW
    if cache_f.exists() and not scan_only and use_cache:
        for r in csv.DictReader(open(cache_f, newline="")):
            if r.get("version") == str(FEATURE_VERSION) and (r.get("ends_id") or "") == eid:
                try:
                    f = {k: float(r[k]) for k in need if r.get(k) not in (None, "")}
                    f.update({k: float(r[k]) for k in FIT if r.get(k) not in (None, "")})
                    cache[_key(r)] = f
                except ValueError:
                    pass
    out = [None if scan_only else (cache.get(_key(r)) if all(k in cache.get(_key(r), {}) for k in need) else None)
           for r in rows]
    todo = [n for n, f in enumerate(out) if f is None]
    t0 = time.time()
    orig = _original_maps(res) if todo else None
    if todo and orig:
        # measure in the original SEM pictures, one after picture per job, in parallel
        by_pic = {}
        for n in todo:
            by_pic.setdefault(int(rows[n]["after_picture"]) - 1, []).append(n)
        jobs = [(i, [rows[n] for n in ns]) for i, ns in sorted(by_pic.items())]
        nw = min(_workers(), len(jobs))
        if verbose:
            print(f"  measuring {len(todo)} candidates in {len(jobs)} original pictures ({nw} processes) ...", flush=True)
        done = 0
        if nw > 1:
            import multiprocessing as mp
            with mp.get_context("spawn").Pool(nw, initializer=_orig_init, initargs=(str(res),) + orig + (ends,)) as pool:
                results = pool.imap(_orig_job, jobs, chunksize=2)
                for (i, _), (_, ns), fs in zip(jobs, [(i, by_pic[i]) for i, _ in jobs], results):
                    for n, fv in zip(ns, fs):
                        out[n] = fv
                    done += 1
                    if done % 50 == 0:
                        if not scan_only and use_cache:
                            _save_cache(cache_f, rows, out, eid)
                        if verbose:
                            print(f"  features: {done}/{len(jobs)} pictures ({time.time() - t0:.0f} s)", flush=True)
        else:
            _orig_init(str(res), *orig, ends)
            for (i, rs) in jobs:
                for n, fv in zip(by_pic[i], _orig_job((i, rs))):
                    out[n] = fv
                done += 1
                if done % 50 == 0 and not scan_only and use_cache:
                    _save_cache(cache_f, rows, out, eid)
                    if verbose:
                        print(f"  features: {done}/{len(jobs)} pictures ({time.time() - t0:.0f} s)", flush=True)
    if scan_only:
        return rows, out
    rest = [n for n, f in enumerate(out) if f is None]
    if rest:
        # fallback: the stitched 8-bit map (original pictures not reachable, or a picture failed)
        if verbose and orig:
            print(f"  {len(rest)} candidates measured in the stitched map instead", flush=True)
        am, bm, pix = results_paths(res)
        A = TiledTiff(am)
        B = TiledTiff(bm) if bm.exists() else None
        for n in rest:
            out[n] = candidate_features(rows[n], A, B, pix)
    new = len(todo)
    if use_cache:
        _save_cache(cache_f, rows, out, eid)
    if verbose and new:
        print(f"  {new} candidates measured in {time.time() - t0:.0f} s", flush=True)
    return rows, out


def _save_cache(cache_f, rows, out, eid=""):
    """Write every measured candidate (None = not measured yet) to ml_features.csv."""
    tmp = cache_f.with_suffix(".tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["version", "ends_id", "chip_x_um", "chip_y_um", "angle_deg", "length_um_key"] + FEATURES + RAW + FIT)
        for r, f in zip(rows, out):
            if f is not None:
                w.writerow([FEATURE_VERSION, eid, r["chip_x_um"], r["chip_y_um"], r["angle_deg"], r["length_um"]]
                           + [f"{f.get(k, 0.0):.5g}" for k in FEATURES] + [f"{f.get(k, float('nan')):.4g}" for k in RAW]
                           + [f"{f[k]:.4g}" if k in f else "" for k in FIT])
    tmp.replace(cache_f)


def _key(r):
    L = r["length_um_key"] if "length_um_key" in r else r["length_um"]
    return (r["chip_x_um"], r["chip_y_um"], r["angle_deg"], L)


# ------------------------------------------------------------------------------------------ labels (review.csv)
def review_labels(res, rows):
    """Same matching as the GUI: a decision belongs to a line if its chip position lies on that line."""
    f = Path(res) / "review.csv"
    if not f.exists():
        return [None] * len(rows)
    rev = []
    for r in csv.DictReader(open(f, newline="")):
        try:
            rev.append((float(r["chip_x_um"]), float(r["chip_y_um"]), {"GNR": 1, "no": 0}.get(r["status"])))
        except (KeyError, ValueError):
            pass
    labels = []
    for c in rows:
        cx, cy, L = float(c["chip_x_um"]), float(c["chip_y_um"]), float(c["length_um"])
        a = math.radians(float(c["angle_deg"]))
        ux, uy = math.cos(a), math.sin(a)
        lab = None
        for x, y, s in rev:
            dx, dy = x - cx, y - cy
            if (abs(dx) < 1 and abs(dy) < 1) or (abs(-dx * uy + dy * ux) < 1 and abs(dx * ux + dy * uy) < 0.5 * L + 0.5):
                lab = s
                break
        labels.append(lab)
    return labels


# ------------------------------------------------------------------------------------------ model
# Physically clear directions (your rules): a measurement may push a line only this way (+ = towards GNR), never
# the other way. The model is free in the size of these weights (also 0), and free in all other measurements.
# Tested 9 Dec 2026 on chip 50 + Ch84 (cross-validated, regularisation 10): AUC 0.920 vs 0.910 without (Ch84 lines
# 0.828 vs 0.815, chip 50 0.985 vs 0.978), 'unlikely' share 50 % vs 45 %, no GNR below the safe threshold either way.
# Without it the model had learned e.g. "continuous / template-like lines are LESS likely GNRs".
SIGNS = {"gnr_aligned": +1,               # lines up with a confirmed GNR nearby (crystal directions)
         "end_near_edge_um": -1,        # GNRs start at a flake edge
         "tmpl_corr": +1, "tmpl_rms": -1,  # cross-section like your GNRs
         "before_strength": -1, "before_ridge": -1, "before_near_ridge": -1, "before_profile_corr": -1,  # old lines
         "continuity": +1, "wiggle_um": -1, "run_on": -1}     # straight, continuous, ends (folds / cracks run on)


def fit_logreg(X, y, lam=1.0, pos_weight=None, iters=50, signs=None):
    """fit_logreg_free with the SIGNS rule (for the GNR model's measurements): a weight with the wrong sign is set
    to 0 and the rest is fitted again, until every weight agrees with its rule. Intercept is the last weight."""
    if signs is None:
        signs = np.array([SIGNS.get(k, 0) for k in MODEL_FEATURES]) if X.shape[1] == len(MODEL_FEATURES) else np.zeros(X.shape[1])
    act = np.ones(X.shape[1], bool)
    while True:
        w = fit_logreg_free(X[:, act], y, lam, pos_weight, iters)
        full = np.zeros(X.shape[1] + 1)
        full[np.r_[act, True]] = w
        bad = act & (signs * full[:-1] < 0)
        if not bad.any():
            return full
        act &= ~bad


def fit_logreg_free(X, y, lam=1.0, pos_weight=None, iters=50):
    """L2-regularised logistic regression (Newton / IRLS), class-balanced. X already standardised."""
    n, d = X.shape
    Xb = np.hstack([X, np.ones((n, 1))])
    if pos_weight is None:
        pos_weight = (len(y) - y.sum()) / max(y.sum(), 1)
    sw = np.where(y == 1, pos_weight, 1.0)
    w = np.zeros(d + 1)
    R = lam * np.eye(d + 1)
    R[-1, -1] = 1e-6
    for _ in range(iters):
        z = np.clip(Xb @ w, -30, 30)
        p = 1 / (1 + np.exp(-z))
        g = Xb.T @ (sw * (p - y)) + R @ w
        H = (Xb * (sw * p * (1 - p))[:, None]).T @ Xb + R
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w


def predict(w, X):
    Xb = np.hstack([X, np.ones((X.shape[0], 1))])
    return 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))


def standardise(F, mu=None, sd=None):
    if mu is None:
        mu = np.median(F, axis=0)
        sd = 1.4826 * np.median(np.abs(F - mu), axis=0)
        sd = np.where(sd < 1e-6, np.std(F, axis=0) + 1e-6, sd)
    Z = np.clip((F - mu) / sd, -8, 8)
    return Z, mu, sd


def review_adjust(res, rows):
    """Lines corrected by hand in the GUI (review.csv adj_* columns): a copy of the candidate with the corrected
    centre, angle and length (None = not corrected). Matched to the candidates like the decisions."""
    f = Path(res) / "review.csv"
    out = [None] * len(rows)
    if not f.exists():
        return out
    adj = []
    for r in csv.DictReader(open(f, newline="")):
        try:
            if r.get("adj_length_um"):
                adj.append((float(r["chip_x_um"]), float(r["chip_y_um"]), float(r["adj_x_um"]), float(r["adj_y_um"]),
                            float(r["adj_angle_deg"]), float(r["adj_length_um"])))
        except (KeyError, ValueError, TypeError):
            pass
    if not adj:
        return out
    for n, c in enumerate(rows):
        cx, cy, L = float(c["chip_x_um"]), float(c["chip_y_um"]), float(c["length_um"])
        a = math.radians(float(c["angle_deg"]))
        ux, uy = math.cos(a), math.sin(a)
        for x, y, ax, ay, aa, al in adj:
            dx, dy = x - cx, y - cy
            if (abs(dx) < 1 and abs(dy) < 1) or (abs(-dx * uy + dy * ux) < 1 and abs(dx * ux + dy * uy) < 0.5 * L + 0.5):
                r2 = dict(c)
                r2["adj_dx_um"], r2["adj_dy_um"] = ax - cx, ay - cy
                r2["chip_x_um"], r2["chip_y_um"] = f"{ax:.2f}", f"{ay:.2f}"      # own cache entry
                r2["angle_deg"], r2["length_um"] = f"{aa:.1f}", f"{al:.2f}"
                out[n] = r2
                break
    return out


def end_examples(res, verbose=True):
    """Corrected GNRs of one results folder, followed along the line: [{id, t, rel, half, pix, c0, c1}]."""
    res = Path(res)
    rows = list(csv.DictReader(open(res / "candidates.csv", newline="")))
    labs = review_labels(res, rows)
    adjs = _review_adj_raw(res, rows)
    sel = [(r, a) for r, a, l in zip(rows, adjs, labs) if a is not None and l == 1]
    if not sel:
        return []
    ext = [max(abs(a[3]) / 2 + math.hypot(a[0] - float(r["chip_x_um"]), a[1] - float(r["chip_y_um"]))
               - float(r["length_um"]) / 2 + 1.0, END_EXT_UM) for r, a in sel]
    srows = [dict(r, _ext=f"{e:.1f}") for (r, _), e in zip(sel, ext)]
    _, scans = extract(res, srows, verbose=False, scan_only=True)
    out = []
    for (r, a), sc in zip(sel, scans):
        if not sc or "_scan" not in sc:
            continue
        sc = sc["_scan"]
        c0, c1 = corrected_ends(r, a, sc, sc["pix"])
        # only the stretch the predictor will see (found line +- END_EXT_UM) plus what the correction needs
        out.append({"id": r["id"], "cx": float(r["chip_x_um"]), "cy": float(r["chip_y_um"]),
                    "t": [round(float(v), 3) for v in sc["t"]],
                    "rel": [round(float(v), 3) if np.isfinite(v) else None for v in sc["rel"]],
                    "half": float(sc["half"]), "pix": float(sc["pix"]), "c0": float(c0), "c1": float(c1)})
    if verbose:
        print(f"  {len(out)} GNRs with corrected ends", flush=True)
    return out


def _end_err(e, p):
    rel = np.array([np.nan if v is None else v for v in e["rel"]], float)
    a, b = end_rule(e["t"], rel, e["pix"], *p)
    return 0.5 * (abs(a - e["c0"]) + abs(b - e["c1"]))


def learn_ends(examples, verbose=True):
    """End rule (th, sm, gap) from the corrected GNRs of all users; leave-one-out test against the search's ends."""
    if len(examples) < 4:
        if verbose:
            print(f"  ends: only {len(examples)} GNRs with corrected ends - drag the ends of at least 4 GNRs to learn them.")
        return None
    found = np.array([0.5 * (abs(-e["half"] - e["c0"]) + abs(e["half"] - e["c1"])) for e in examples])
    E = np.array([[_end_err(e, p) for p in END_GRID] for e in examples])      # error of every line with every rule
    loo = np.array([E[i, int(np.argmin(np.delete(E, i, axis=0).mean(axis=0)))] for i in range(len(examples))])
    best = END_GRID[int(np.argmin(E.mean(axis=0)))]
    em = {"th": best[0], "sm_um": best[1], "gap_um": best[2], "n": len(examples),
          "err_found_um": float(found.mean()), "err_fitted_um": float(loo.mean()),
          "median_found_um": float(np.median(found)), "median_fitted_um": float(np.median(loo)),
          "id": f"rule_{best[0]}_{best[1]}_{best[2]}"}
    em["use"] = bool(loo.mean() < found.mean())
    if verbose:
        print(f"  ends, tested on lines the rule did not learn from ({len(examples)} corrected GNRs):")
        print(f"    search ends off by {found.mean():.2f} um on average (median {np.median(found):.2f}),"
              f" learned ends by {loo.mean():.2f} um (median {np.median(loo):.2f})")
        print(f"    rule: line ends where it stays below {best[0]:.2f} x its middle strength for {best[2]:.1f} um"
              f" (smoothed over {best[1]:.1f} um)")
        print("  -> fitted ends are used" if em["use"] else
              "  -> no better than the search: ends are not changed (correct more GNR ends and train again).")
    return em


def _set_name(res):
    """Training-set file name for a results folder: user, computer and the folder (stable over time)."""
    import getpass, hashlib, platform
    try:
        user = getpass.getuser()
    except Exception:  # noqa: BLE001
        user = "user"
    host = platform.node() or "pc"
    h = hashlib.md5(str(Path(res).resolve()).lower().encode()).hexdigest()[:8]
    safe = lambda x: "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in x)
    return f"{safe(user)}@{safe(host)}__{safe(Path(res).resolve().parent.name)}_{h}.json"


def map_id(res):
    """Identity of the after map a results folder was made from (its folder name): the same line on the same map is
    the same line, whoever reviewed it."""
    try:
        info = json.loads((Path(res) / "compare_info.json").read_text())
        p = Path(str(info.get("after", "")).replace("\\", "/"))
        return (p.parent.name if p.name == "_gnr_finder_map" else p.name) or "?"
    except (OSError, ValueError):
        return "?"


def _line_key(mid, cx, cy):
    return f"{mid}|{round(float(cx))}|{round(float(cy))}"


def write_training_set(res, rows, feats, labs, ends_ex, shared, partners=None):
    """This computer's reviewed lines (measurements, decision, corrected ends) -> results folder + shared folder."""
    lines = []
    for r, f, l in zip(rows, feats, labs):
        if l is None or f is None:
            continue
        lines.append({"id": r["id"], "label": int(l), "cx": float(r["chip_x_um"]), "cy": float(r["chip_y_um"]),
                      "ang": float(r.get("angle_deg") or 0.0),
                      "f": {k: round(float(f.get(k, 0.0)), 5) for k in FEATURES},
                      "xp": [None if not np.isfinite(f.get(k, np.nan)) else round(float(f[k]), 4) for k in RAW]})
    d = {"version": TRAINING_SET_VERSION, "feature_version": FEATURE_VERSION, "name": _set_name(res), "map": map_id(res),
         "results": str(Path(res).resolve()), "date": time.strftime("%Y-%m-%d %H:%M"), "lines": lines, "ends": ends_ex,
         "partners": partners or []}
    txt = json.dumps(d)
    (Path(res) / "ml_training_set.json").write_text(txt)
    if shared is not None:
        try:
            tmp = Path(shared) / "training_sets" / (d["name"] + ".tmp")
            tmp.write_text(txt)
            tmp.replace(Path(shared) / "training_sets" / d["name"])
        except OSError as e:
            print(f"  could not write to the shared folder ({e})", flush=True)
    return d


def load_training_sets(results, shared, verbose=True):
    """All training sets: those that come with the program (training_sets\\ next to this script - the group's
    reviews, e.g. collected by whoever makes the distribution), of the local results folders and (if any) of every
    user in the shared folder."""
    sets = {}
    files = sorted((HERE / "training_sets").glob("*.json")) if (HERE / "training_sets").is_dir() else []
    files += [Path(r) / "ml_training_set.json" for r in results]
    if shared is not None:
        files += sorted((Path(shared) / "training_sets").glob("*.json"))
    for f in files:
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if d.get("version") != TRAINING_SET_VERSION or d.get("feature_version") != FEATURE_VERSION:
            continue
        sets[d["name"]] = d                       # the same set from the results folder and the shared folder: once
    if verbose:
        for d in sets.values():
            n1 = sum(1 for x in d["lines"] if x["label"] == 1)
            print(f"  training set {d['name'][:-5]}: {len(d['lines'])} reviewed lines ({n1} GNRs),"
                  f" {len(d['ends'])} corrected ends ({d['date']})", flush=True)
    return list(sets.values())


def _review_adj_raw(res, rows):
    """Corrected line (chip x, y, angle, length) per candidate, matched like the decisions; None if not corrected."""
    f = Path(res) / "review.csv"
    out = [None] * len(rows)
    if not f.exists():
        return out
    adj = []
    for r in csv.DictReader(open(f, newline="")):
        try:
            if r.get("adj_length_um"):
                adj.append((float(r["chip_x_um"]), float(r["chip_y_um"]), (float(r["adj_x_um"]), float(r["adj_y_um"]),
                            float(r["adj_angle_deg"]), float(r["adj_length_um"]))))
        except (KeyError, ValueError, TypeError):
            pass
    for n, c in enumerate(rows):
        cx, cy, L = float(c["chip_x_um"]), float(c["chip_y_um"]), float(c["length_um"])
        a = math.radians(float(c["angle_deg"]))
        ux, uy = math.cos(a), math.sin(a)
        for x, y, g in adj:
            dx, dy = x - cx, y - cy
            if (abs(dx) < 1 and abs(dy) < 1) or (abs(-dx * uy + dy * ux) < 1 and abs(dx * ux + dy * uy) < 0.5 * L + 0.5):
                out[n] = g
                break
    return out


def measure_local(res, ends, verbose=True):
    """Measure the reviewed lines of one results folder (corrected lines at their corrected place)."""
    rows = list(csv.DictReader(open(Path(res) / "candidates.csv", newline="")))
    labs = review_labels(res, rows)
    adj = review_adjust(res, rows)
    n_adj = sum(1 for a, l in zip(adj, labs) if a is not None and l is not None)
    if verbose and n_adj:
        print(f"  {n_adj} reviewed lines corrected by hand: measured at the corrected position / length", flush=True)
    # lines added by hand (gnr_manual.py) are not learned from: the model sorts the lines the SEARCH finds
    n_man = sum(1 for r, l in zip(rows, labs) if l is not None and (r.get("manual") or "").strip())
    if verbose and n_man:
        print(f"  {n_man} reviewed line(s) added by hand: not used for learning", flush=True)
    sel = [n for n, l in enumerate(labs) if l is not None and not (rows[n].get("manual") or "").strip()]
    _, feats = extract(res, [adj[n] if adj[n] is not None else rows[n] for n in sel], ends=ends)
    # ... but GNRs added by hand still count as confirmed GNRs for 'gnr_aligned' of the lines around them
    measure_local.partners = [{"cx": float(r["chip_x_um"]), "cy": float(r["chip_y_um"]), "ang": float(r.get("angle_deg") or 0)}
                              for r, l in zip([adj[n] if adj[n] is not None else rows[n] for n in range(len(rows))], labs)
                              if l == 1 and (r.get("manual") or "").strip()]
    # training lines at their corrected place (for gnr_aligned)
    return [adj[n] if adj[n] is not None else rows[n] for n in sel], feats, [labs[n] for n in sel]


def pooled(sets):
    """Features, labels and sources of all training sets; template features with the GNR template of the OTHER GNRs.
    A line that is in several training sets (same map, same place - e.g. a chip reviewed by two people, or the
    program's own training data and the results folder it came from) counts once: the newest decision wins."""
    FR, y, src, keys, setn = [], [], [], [], []
    seen = {}
    partners = {}                       # GNRs added by hand, per map: only partners for gnr_aligned
    for d in sets:
        for q in d.get("partners", []):
            partners.setdefault(d.get("map") or d["name"], {})[_line_key(d.get("map") or d["name"], q["cx"], q["cy"])] = q
    n_dup = 0
    conflicts = []
    for d in sorted(sets, key=lambda d: d.get("date", ""), reverse=True):
        for x in d["lines"]:
            if "cx" in x and d.get("map"):
                k = _line_key(d["map"], x["cx"], x["cy"])
                if k in seen:
                    n_dup += 1
                    if seen[k][1] != x["label"]:
                        conflicts.append((d["map"], x["cx"], x["cy"], seen[k], (d["name"], x["label"])))
                    continue
                seen[k] = (d["name"], x["label"])
            keys.append(_line_key(d["map"], x["cx"], x["cy"]) if "cx" in x and d.get("map") else None)
            f = dict(x["f"])
            for k, v in zip(RAW, x["xp"]):
                f[k] = np.nan if v is None else v
            f["_xy"] = (x.get("cx", 0.0), x.get("cy", 0.0))
            f["_ang"] = x.get("ang")
            FR.append(f)
            setn.append(d.get("map") or d["name"])
            y.append(x["label"])
            src.append((d["name"], x["id"]))
    if n_dup:
        print(f"  {n_dup} lines are in more than one training set (same map, same place): counted once", flush=True)
    if conflicts:
        lab = lambda v: "GNR" if v == 1 else "not GNR"
        print(f"  ! {len(conflicts)} line(s) were reviewed DIFFERENTLY in two training sets (the newer decision is used):",
              flush=True)
        for m, cx, cy, (n1, l1), (n2, l2) in conflicts[:15]:
            print(f"      {m} at x {cx:.1f} um, y {cy:.1f} um: {lab(l1)} in {n1[:-5]}, {lab(l2)} in {n2[:-5]}", flush=True)
    # gnr_aligned within each map (the same map from several training sets counts as one; sets without angles: 0)
    for mname in set(setn):
        ix = [n for n, s in enumerate(setn) if s == mname]
        ok = [n for n in ix if FR[n]["_ang"] is not None]
        pq = list(partners.get(mname, {}).values())
        fl = aligned_flags([FR[n]["_xy"] for n in ok] + [(q["cx"], q["cy"]) for q in pq],
                           [FR[n]["_ang"] for n in ok] + [q["ang"] for q in pq],
                           [y[n] == 1 for n in ok] + [True] * len(pq))[:len(ok)] if ok else []
        for n in ix:
            FR[n]["gnr_aligned"] = 0.0
        for n, v in zip(ok, fl):
            FR[n]["gnr_aligned"] = float(v)
    tmpl = gnr_template(FR, y)
    F = []
    for n, f in enumerate(FR):
        t = gnr_template(FR, y, exclude=n) if y[n] == 1 else tmpl
        f["tmpl_corr"], f["tmpl_rms"] = template_features(f, t) if t is not None else (0.0, 1.0)
        F.append([f[k] for k in MODEL_FEATURES])
    pooled.last = (keys, FR)            # line identities and raw measurements (compare_models)
    return np.array(F, float), np.array(y, float), src, tmpl


def collect(results, ends=None, shared=None, ends_ex=None):
    """Measure this computer's reviewed lines, store them as training sets, and pool all training sets."""
    for res in results:
        print(f"{res}:", flush=True)
        rows, feats, labs = measure_local(res, ends)
        n1, n0 = sum(1 for l in labs if l == 1), sum(1 for l in labs if l == 0)
        print(f"  reviewed: {n1} GNR, {n0} not GNR", flush=True)
        write_training_set(res, rows, feats, labs, (ends_ex or {}).get(str(res), []), shared,
                           getattr(measure_local, "partners", []))
    sets = load_training_sets(results, shared)
    return pooled(sets)


def loo(F, y, lam, reps=5, nfold=8):
    """Out-of-sample probability of every reviewed line: repeated 8-fold cross-validation, GNRs spread evenly
    over the folds (each line is always predicted by a model that never saw it)."""
    P = np.zeros(len(y))
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    nfold = max(2, min(nfold, len(pos)))
    for s in range(reps):
        rng = np.random.default_rng(s)
        folds = np.empty(len(y), int)
        folds[pos] = rng.permutation(len(pos)) % nfold
        folds[neg] = rng.integers(0, nfold, len(neg))
        for k in range(nfold):
            te = folds == k
            Z, mu, sd = standardise(F[~te])
            w = fit_logreg(Z, y[~te], lam)
            P[te] += predict(w, standardise(F[te], mu, sd)[0]) / reps
    return P


def safe_threshold(p, y, margin=0.5):
    """Threshold below the weakest GNR (in log-odds, minus a margin): no known GNR would be marked 'unlikely'."""
    pg = p[y == 1]
    if pg.size == 0:
        return 0.0
    lo = math.log(max(pg.min(), 1e-9) / max(1 - pg.min(), 1e-9)) - margin
    return 1 / (1 + math.exp(-lo))


def auc(p, y):
    pos, neg = p[y == 1], p[y == 0]
    if not pos.size or not neg.size:
        return float("nan")
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


def cmd_report(args, F=None, y=None, src=None, quiet=False):
    if F is None:
        F, y, src, _ = collect(args.results, shared=shared_dir(getattr(args, "shared", None)))
    if y.sum() < 3 or (y == 0).sum() < 3:
        sys.exit("Need at least 3 reviewed GNRs and 3 reviewed non-GNRs.")
    best = None
    for lam in (3.0, 10.0, 30.0):
        p = loo(F, y, lam)
        a = auc(p, y)
        thr = safe_threshold(p, y, args.margin)
        rej = float(((p < thr) & (y == 0)).sum() / max((y == 0).sum(), 1))
        if not quiet:
            print(f"  regularisation {lam:5.1f}:  AUC {a:.3f}   at the safe threshold {thr:.2g}: "
                  f"{rej * 100:4.0f} % of the non-GNRs marked unlikely, 0 GNRs lost")
        if best is None or a > best[2] + 0.005:
            best = (lam, rej, a, p, thr)
    lam, rej, a, p, thr = best
    # how far down the list would the GNRs be, by search score vs. by the model?
    if not quiet:
        order = np.argsort(-p)
        rank = np.empty(len(p), int)
        rank[order] = np.arange(1, len(p) + 1)
        print(f"\n  chosen: regularisation {lam}. Out-of-sample rank of each GNR among the {len(p)} reviewed lines:")
        print("   " + ", ".join(str(r) for r in sorted(rank[y == 1])))
        rk = np.sort(rank[y == 1])
        for q in (0.5, 0.75, 0.9, 1.0):
            n = rk[max(int(math.ceil(q * len(rk))) - 1, 0)]
            print(f"  -> {q * 100:3.0f} % of the GNRs are within the top {n} of the {len(p)} reviewed lines "
                  f"(ML order); search order: top {_search_rank(src, y, q)}")
        Z, mu, sd = standardise(F)
        w = fit_logreg(Z, y, lam)
        imp = sorted(zip(MODEL_FEATURES, w[:-1]), key=lambda t: -abs(t[1]))
        print("  most important measurements (+ = more GNR-like):")
        for k, v in imp[:8]:
            print(f"    {k:22s} {v:+.2f}")
    return lam, thr, a, rej, p


def _search_rank(src, y, q):
    """Same as above for the plain search order (ids are the search rank)."""
    ids = np.array([int(i) for _, i in src])          # search rank within each chip (ids = search order)
    order = np.argsort(ids)
    rank = np.empty(len(ids), int)
    rank[order] = np.arange(1, len(ids) + 1)
    rk = np.sort(rank[y == 1])
    return rk[max(int(math.ceil(q * len(rk))) - 1, 0)]


# ------------------------------------------------------------------------------------------ safety
def _stamp():
    return time.strftime("%Y-%m-%d_%H%M%S")


def _ends_err(m):
    e = (m or {}).get("ends") or {}
    v = e.get("err_fitted_um") if e.get("use") else e.get("err_search_um")
    return "" if v is None else f"{v:.2f}"


def archive_model(txt, tag, note=""):
    """Keep a copy of a model in model_history/ and log it in history.csv. Returns the file."""
    try:
        HIST.mkdir(exist_ok=True)
        m = json.loads(txt)
        f = HIST / f"gnr_model_{_stamp()}_{tag}.json"
        f.write_text(txt)
        log = HIST / "history.csv"
        new = not log.exists()
        with open(log, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["saved", "file", "status", "model_date", "gnrs", "not_gnrs", "loo_auc", "unlikely_share",
                            "end_error_um", "training_sets", "note"])
            w.writerow([time.strftime("%Y-%m-%d %H:%M"), f.name, tag, m.get("date", ""), m.get("n_gnr", ""),
                        m.get("n_not", ""), f"{m.get('loo_auc', float('nan')):.3f}",
                        f"{m.get('loo_reject_fraction', float('nan')):.2f}", _ends_err(m),
                        len(m.get("trained_on", [])), note])
        files = sorted(HIST.glob("gnr_model_*.json"))
        for old in files[:-HIST_KEEP]:
            try:
                old.unlink()
            except OSError:
                pass
        return f
    except (OSError, ValueError) as e:
        print(f"  could not keep a copy of the model ({e})", flush=True)
        return None


def _current_model():
    if not MODEL.exists():
        return None
    try:
        m = json.loads(MODEL.read_text())
    except (OSError, ValueError):
        return None
    if not HIST.exists() or not any(HIST.glob("gnr_model_*.json")):
        archive_model(MODEL.read_text(), "before_history", "the model in use when the history was started")
    return m


def compare_models(old, F, y, src, p, thr):
    """The current model and the new one on the SAME lines - the reviewed lines the current model did NOT learn from
    (e.g. the new chip): the current model's probability vs the new model's cross-validated one (both never saw
    these lines). Comparing the new model's cross-validated AUC on all chips with the AUC the current model had on
    its own (older, maybe easier) lines is not fair: a new, harder chip lowers it although the model got better.
    None if the current model cannot be applied (other measurements) or there are too few such lines."""
    if not old or old.get("version") != FEATURE_VERSION or not set(old.get("features", [])) <= set(MODEL_FEATURES):
        return None
    oc = [MODEL_FEATURES.index(k) for k in old["features"]]
    keys, FR = getattr(pooled, "last", (None, None))
    if keys is None or len(keys) != len(y):
        return None
    if old.get("trained_lines") is not None:
        seen = set(old["trained_lines"])
        new_line = np.array([k is not None and k not in seen for k in keys])
    else:                                          # models before 9 Dec 2026: the training sets it learned from
        names = set(old.get("trained_on", []))
        new_line = np.array([s not in names for s, _ in src])
    yu = y[new_line]
    if yu.sum() < 3 or (yu == 0).sum() < 3:
        return None
    # the current model's view of these lines: its own GNR template for the cross-section features
    Fo = F[new_line].copy()
    t = old.get("template")
    if t is not None and "tmpl_corr" in FEATURES:
        ic, ir = MODEL_FEATURES.index("tmpl_corr"), MODEL_FEATURES.index("tmpl_rms")
        for n, m in enumerate(np.nonzero(new_line)[0]):
            Fo[n, ic], Fo[n, ir] = template_features(FR[m], np.array(t, float))
    Fo = Fo[:, oc]
    po = predict(np.array(old["w"], float), standardise(Fo, np.array(old["mu"], float), np.array(old["sd"], float))[0])
    pn = p[new_line]
    othr = float(old.get("safe_threshold", 0.0))
    neg = yu == 0
    return {"lines": int(len(yu)), "gnrs": int(yu.sum()), "sets": sorted({s for (s, _), u in zip(src, new_line) if u}),
            "auc_new": auc(pn, yu), "auc_old": auc(po, yu),
            "unlikely_new": float((pn[neg] < thr).mean()), "unlikely_old": float((po[neg] < othr).mean()),
            "gnr_lost_new": int(((pn < thr) & (yu == 1)).sum()), "gnr_lost_old": int(((po < othr) & (yu == 1)).sum())}


def guard(new, old, cmp=None):
    """Reasons why the new model must not replace the current one (empty: fine). With cmp (compare_models) the two
    models are compared on the same lines, which neither of them learned from."""
    why = []
    a = new.get("loo_auc", 0.0)
    if not (a >= MIN_AUC):
        why.append(f"it separates GNRs from other lines poorly (AUC {a:.3f}, minimum {MIN_AUC})")
    if old and old.get("version") == new.get("version"):
        excl = HERE / "training_sets" / "_excluded"            # taken out on purpose
        excl = {f.name for f in excl.glob("*.json")} if excl.is_dir() else set()
        gone = sorted(set(old.get("trained_on", [])) - set(new.get("trained_on", [])) - excl)
        if gone:
            why.append("training set(s) the current model learned from are missing: " + ", ".join(g[:-5] for g in gone)
                       + " (put them back into training_sets\\ next to gnr_ml.py)")
        n_new = new.get("n_gnr", 0) + new.get("n_not", 0)
        n_old = old.get("n_gnr", 0) + old.get("n_not", 0)
        if n_new < n_old - max(5, 0.05 * n_old):
            why.append(f"it learned from far fewer reviewed lines than the current model ({n_new} vs {n_old})"
                       " - a training set or reviews are missing")
        if cmp is not None:
            an, ao = cmp["auc_new"], cmp["auc_old"]
            if an < ao - MAX_AUC_DROP:
                why.append(f"on the {cmp['lines']} reviewed lines the current model never saw it ranks the GNRs clearly "
                           f"worse than the current model (AUC {an:.3f} vs {ao:.3f})")
            # fewer 'unlikely' only counts against it if the current model keeps all these GNRs above its threshold
            if cmp["gnr_lost_old"] == 0 and cmp["unlikely_new"] < cmp["unlikely_old"] - MAX_REJECT_DROP:
                why.append(f"on the same lines it marks far fewer lines 'unlikely' ({cmp['unlikely_new'] * 100:.0f} % vs "
                           f"{cmp['unlikely_old'] * 100:.0f} %)")
        else:
            # no new lines to compare on (the same reviews again): the cross-validated numbers are comparable
            oa = old.get("loo_auc", 0.0)
            if a < oa - MAX_AUC_DROP:
                why.append(f"it is clearly worse than the current model (AUC {a:.3f} vs {oa:.3f})")
            orj, nrj = old.get("loo_reject_fraction", 0.0), new.get("loo_reject_fraction", 0.0)
            if nrj < orj - MAX_REJECT_DROP:
                why.append(f"it marks far fewer lines 'unlikely' ({nrj * 100:.0f} % vs {orj * 100:.0f} %)")
    return why


def check_sets(F, y, src, lam):
    """Check each training set against a model trained on all OTHER sets: reviews that disagree strongly."""
    names = sorted({s for s, _ in src})
    if len(names) < 2:
        return
    sv = np.array([s for s, _ in src])
    print("\nChecking each training set against everybody else's reviews:", flush=True)
    for nm in names:
        me = sv == nm
        o = ~me
        if y[o].sum() < 3 or (y[o] == 0).sum() < 3:
            print(f"  {nm[:-5]}: too few reviews in the other sets to check it", flush=True)
            continue
        Z, mu, sd = standardise(F[o])
        w = fit_logreg(Z, y[o], lam)
        thr = safe_threshold(predict(w, Z), y[o])
        p = predict(w, standardise(F[me], mu, sd)[0])
        ym = y[me]
        odd_g = int(((p < thr) & (ym == 1)).sum())
        hi = np.quantile(predict(w, Z)[y[o] == 1], 0.5)
        odd_n = int(((p > hi) & (ym == 0)).sum())
        a = auc(p, ym)
        msg = f"  {nm[:-5]}: {int(ym.sum())} GNRs, {int((ym == 0).sum())} not GNRs"
        if not math.isnan(a):
            msg += f"; AUC with the others' model {a:.2f}"
        flag = (not math.isnan(a) and a < 0.7) or odd_g > max(1, 0.3 * ym.sum())
        if odd_g:
            msg += f"; {odd_g} of its GNRs look unlike everyone else's GNRs"
        if odd_n:
            msg += f"; {odd_n} of its not-GNRs look like typical GNRs"
        print(("  ! " + msg[2:] + "  -> please check these reviews") if flag else msg, flush=True)


def backup_reviews(res):
    """Copy review.csv to RESULTS/review_backups/ (if it changed since the last copy); keep 20."""
    f = Path(res) / "review.csv"
    if not f.exists():
        return
    d = Path(res) / "review_backups"
    try:
        d.mkdir(exist_ok=True)
        old = sorted(d.glob("review_*.csv"))
        if old and old[-1].read_bytes() == f.read_bytes():
            return
        shutil.copy2(f, d / f"review_{_stamp()}.csv")
        for o in sorted(d.glob("review_*.csv"))[:-20]:
            o.unlink()
    except OSError as e:
        print(f"  could not back up review.csv ({e})", flush=True)


def _history():
    """[(file, row)] newest first."""
    rows = {}
    log = HIST / "history.csv"
    if log.exists():
        for r in csv.DictReader(open(log, newline="")):
            rows[r["file"]] = r
    files = sorted(HIST.glob("gnr_model_*.json"), reverse=True) if HIST.exists() else []
    return [(f, rows.get(f.name, {})) for f in files]


def cmd_restore(args):
    h = _history()
    cur = None
    if MODEL.exists():
        try:
            cur = json.loads(MODEL.read_text())
        except ValueError:
            pass
    if args.which in (None, "list") or args.list:
        print(f"Model in use: {MODEL}" + (f"  (trained {cur.get('date')}, {cur.get('n_gnr')} GNRs, AUC "
                                          f"{cur.get('loo_auc', 0):.3f})" if cur else "  (none)"))
        if ORIGINAL.exists():
            print("  original = the model the program came with")
        if not h:
            print("No earlier models kept yet (model_history/ is empty).")
        for n, (f, r) in enumerate(h, 1):
            print(f"  {n:2d}  {r.get('saved', f.stem[10:27]):16s}  {r.get('status', ''):15s}  "
                  f"GNRs {r.get('gnrs', '?'):>3s}  not {r.get('not_gnrs', '?'):>4s}  AUC {r.get('loo_auc', '?'):5s}  "
                  f"unlikely {r.get('unlikely_share', '?'):4s}  ends {r.get('end_error_um', '') or '-':4s} um")
        return
    w = args.which
    if w == "original":
        src = ORIGINAL
    elif w.isdigit() and 1 <= int(w) <= len(h):
        src = h[int(w) - 1][0]
    else:
        src = Path(w)
    if not src.exists():
        sys.exit(f"No such model: {w}  (python gnr_ml.py restore --list shows them)")
    txt = src.read_text()
    m = json.loads(txt)
    if m.get("version") != FEATURE_VERSION:
        sys.exit(f"{src.name} is from an older program version and cannot be used.")
    if MODEL.exists():
        archive_model(MODEL.read_text(), "replaced", f"replaced by restoring {src.name}")
    tmp = MODEL.with_suffix(".tmp")
    tmp.write_text(txt)
    tmp.replace(MODEL)
    archive_model(txt, "restored", f"restored from {src.name}")
    print(f"Restored: {src.name}  (trained {m.get('date')}, {m.get('n_gnr')} GNRs, AUC {m.get('loo_auc', 0):.3f})")
    shared = shared_dir(getattr(args, "shared", None))
    if shared is not None:
        try:
            (shared / "gnr_model.json.tmp").write_text(txt)
            (shared / "gnr_model.json.tmp").replace(shared / "gnr_model.json")
            print(f"Also put into the shared folder: {shared / 'gnr_model.json'}")
        except OSError as e:
            print(f"  could not write to the shared folder ({e})")
    for res in args.results or []:
        score(res, model_path=MODEL)


def cmd_train(args):
    shared = shared_dir(getattr(args, "shared", None))
    if shared is not None:
        print(f"Shared learning folder: {shared}", flush=True)
    for res in args.results:
        backup_reviews(res)
    old = _current_model()
    print("Learning where GNRs end (from the ends dragged in GNR Finder):", flush=True)
    ends_ex = {str(r): end_examples(r) for r in args.results}
    # corrected ends of all users: the local ones (fresh) and those of the other training sets
    examples, seen = [], set()
    for r, v in ends_ex.items():
        mid = map_id(r)
        for e in v:
            seen.add(_line_key(mid, e["cx"], e["cy"]))
            examples.append(e)
    mine = {_set_name(r) for r in args.results}
    for d in sorted(load_training_sets([], shared, verbose=False), key=lambda d: d.get("date", ""), reverse=True):
        if d["name"] in mine:
            continue
        for e in d["ends"]:
            if "cx" in e and d.get("map"):
                k = _line_key(d["map"], e["cx"], e["cy"])
                if k in seen:
                    continue
                seen.add(k)
            examples.append(e)
    em = learn_ends(examples)
    ends = em if (em and em.get("use")) else None
    print("\nMeasuring the reviewed lines:", flush=True)
    F, y, src, tmpl = collect(args.results, ends, shared, ends_ex)
    print("\nLeave-one-out test (each GNR is predicted by a model that never saw it):")
    lam, thr, a, rej, p_cv = cmd_report(args, F, y, src)
    check_sets(F, y, src, lam)
    Z, mu, sd = standardise(F)
    w = fit_logreg(Z, y, lam)
    model = {"version": FEATURE_VERSION, "features": MODEL_FEATURES, "mu": mu.tolist(), "sd": sd.tolist(),
             "w": w.tolist(), "lambda": lam, "safe_threshold": thr, "loo_auc": a, "loo_reject_fraction": rej,
             "n_gnr": int(y.sum()), "n_not": int((y == 0).sum()),
             "trained_on": sorted({s for s, _ in src}),
             "trained_lines": [k for k in getattr(pooled, "last", ([],))[0] if k is not None],
             "ends": em, "template": None if tmpl is None else [float(v) for v in tmpl], "template_v_um": XP_V,
             "date": time.strftime("%Y-%m-%d %H:%M")}
    cmp = compare_models(old, F, y, src, p_cv, thr)
    if cmp is not None:
        model["compare"] = cmp
        print(f"\nCurrent vs new model on the {cmp['lines']} reviewed lines the current model never saw "
              f"({cmp['gnrs']} GNRs; {', '.join(c[:-5] for c in cmp['sets'])}):")
        print(f"  AUC  current {cmp['auc_old']:.3f}   new (cross-validated) {cmp['auc_new']:.3f}")
        print(f"  not-GNRs marked unlikely: current {cmp['unlikely_old'] * 100:.0f} %   new {cmp['unlikely_new'] * 100:.0f} %;"
              f"  GNRs below the safe threshold: current {cmp['gnr_lost_old']}   new {cmp['gnr_lost_new']}")
    txt = json.dumps(model, indent=1)
    why = guard(model, old, cmp)
    if why and not getattr(args, "force", False):
        f = archive_model(txt, "refused", "; ".join(why))
        print("\n!! New model NOT used - kept the previous model, because " + "; and ".join(why) + ".")
        print(f"   The refused model is kept in {f}. Check the reviews listed above; to use it anyway: "
              "python gnr_ml.py train RESULTS --force")
    else:
        if why:
            print("\n!! Used although " + "; and ".join(why) + " (--force).")
        tmp = MODEL.with_suffix(".tmp")
        tmp.write_text(txt)
        tmp.replace(MODEL)
        archive_model(txt, "forced" if why else "trained")
        print(f"\nModel saved: {MODEL}  (safe threshold {thr:.2g}); a copy is in {HIST}")
    if shared is not None and not (why and not getattr(args, "force", False)):
        try:
            tmp = shared / "gnr_model.json.tmp"
            tmp.write_text(txt)
            tmp.replace(shared / "gnr_model.json")
            print(f"Model shared: {shared / 'gnr_model.json'}  (all GNR Finders using this folder now use it)")
        except OSError as e:
            print(f"  could not write the model to the shared folder ({e})")
    for res in args.results:
        score(res, shared=shared)
        # number of reviewed lines at this training (GNR Finder retrains automatically after ~30 new ones)
        try:
            n = sum(1 for _ in csv.DictReader(open(Path(res) / "review.csv", newline="")))
            (Path(res) / "ml_last_train.txt").write_text(f"{n}\n{time.strftime('%Y-%m-%d %H:%M')}\n")
        except OSError:
            pass


def score(res, model_path=None, sort=True, shared=None):
    res = Path(res)
    if shared is None:
        shared = shared_dir()
    model_path = model_path or model_path_fn(shared)
    if not model_path.exists():
        print("No GNR model yet (python gnr_ml.py train RESULTS) - candidates keep the search order.")
        return False
    m = json.loads(model_path.read_text())
    if m.get("version") != FEATURE_VERSION:
        print("GNR model is from an older version - train again.")
        return False
    cf = res / "candidates.csv"
    with open(cf, newline="") as fh:
        rd = csv.DictReader(fh)
        fields = list(rd.fieldnames)
        rows = list(rd)
    if not rows:
        return False
    print(f"ML check of {len(rows)} candidates (model of {m.get('date', '?')}, {m.get('n_gnr', '?')} GNRs) ...", flush=True)
    em = m.get("ends")
    ends = em if (em and em.get("use")) else None
    # lines corrected by hand: measured at the corrected place and length (since 2 Dec 2026, "Refresh" in the GUI);
    # lines added by hand: measured as drawn (no fitted ends)
    adj = review_adjust(res, rows)
    mrows = [a if a is not None else (dict(r, adj_dx_um="0", adj_dy_um="0") if (r.get("manual") or "").strip() else r)
             for r, a in zip(rows, adj)]
    rows_, feats = extract(res, mrows, ends=ends)
    tmpl = m.get("template")
    labs = review_labels(res, rows)
    xy = [(float(r["chip_x_um"]), float(r["chip_y_um"])) for r in mrows]
    ang = [float(r.get("angle_deg") or 0.0) for r in mrows]
    al = aligned_flags(xy, ang, [l == 1 for l in labs])
    for f, v in zip(feats, al):
        f["gnr_aligned"] = float(v)
    for f in feats:
        f["tmpl_corr"], f["tmpl_rms"] = template_features(f, tmpl) if tmpl else (0.0, 1.0)
    F = np.array([[f[k] for k in m["features"]] for f in feats], float)
    Z, _, _ = standardise(F, np.array(m["mu"]), np.array(m["sd"]))
    p = predict(np.array(m["w"]), Z)
    thr = m["safe_threshold"]
    # the same line with and without a confirmed GNR aligned nearby: GNR Finder switches between the two as you
    # press G / X, without training again
    p_al = [None] * len(rows)
    if "gnr_aligned" in m["features"]:
        j = m["features"].index("gnr_aligned")
        Fa = F.copy()
        Fa[:, j] = 0.0
        p0 = predict(np.array(m["w"]), standardise(Fa, np.array(m["mu"]), np.array(m["sd"]))[0])
        Fa[:, j] = 1.0
        p1 = predict(np.array(m["w"]), standardise(Fa, np.array(m["mu"]), np.array(m["sd"]))[0])
        p_al = list(zip(p0, p1, al))
    for r, pi, f, a, pa in zip(rows, p, feats, adj, p_al):
        r["ml_prob"] = f"{pi:.4g}"
        r["ml_class"] = "1" if pi >= thr else "0"
        if pa is not None:
            r["ml_prob_alone"], r["ml_prob_aligned"] = f"{pa[0]:.4g}", f"{pa[1]:.4g}"
            r["ml_aligned"], r["ml_thr"] = ("1" if pa[2] else "0"), f"{thr:.4g}"
        else:
            r["ml_prob_alone"] = r["ml_prob_aligned"] = r["ml_aligned"] = r["ml_thr"] = ""
        # fitted ends (learned from the corrected ends): shown in the GUI, used in the export
        # (a corrected line is not fitted: its earlier fit is kept for "Reset line")
        for k in FIT:
            if k in f:
                r[k] = f"{f[k]:.2f}"
            elif a is None:
                r[k] = ""
    for k in ("ml_prob", "ml_class") + tuple(FIT) + ("ml_prob_alone", "ml_prob_aligned", "ml_aligned", "ml_thr"):
        if k not in fields:
            fields.append(k)
    if sort:
        # The ids (and pair_with) stay; only the order in the list changes.
        rows.sort(key=lambda r: -float(r["ml_prob"]))
    bak = res / "candidates_search_order.csv"
    if not bak.exists() or bak.stat().st_mtime < cf.stat().st_mtime - 1:
        shutil.copy2(cf, bak)
    tmp = cf.with_suffix(".tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(cf)
    (res / "ml_model_used.txt").write_text(f"{model_path}\n{m.get('date', '')}\n")
    n1 = int((p >= thr).sum())
    print(f"  {n1} likely GNRs first, {len(rows) - n1} marked unlikely (prob < {thr:.2g}; still in the list).")
    return True


model_path_fn = model_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "report"):
        s = sub.add_parser(name)
        s.add_argument("results", nargs="+", help="results folder(s) with candidates.csv + review.csv")
        s.add_argument("--shared", help="shared learning folder (default: environment variable GNR_SHARED_DIR)")
        s.add_argument("--margin", type=float, default=0.5,
                       help="safety margin (log-odds) below the weakest known GNR for the 'unlikely' mark")
        if name == "train":
            s.add_argument("--force", action="store_true", help="use the new model even if it looks worse")
    s = sub.add_parser("score")
    s.add_argument("results", nargs="+")
    s.add_argument("--shared", help="shared learning folder (default: environment variable GNR_SHARED_DIR)")
    s.add_argument("--no-sort", action="store_true", help="add ml_prob / ml_class but keep the search order")
    s = sub.add_parser("restore", help="use an earlier model again")
    s.add_argument("which", nargs="?", help="list, a number from the list, a model file, or original")
    s.add_argument("--list", action="store_true")
    s.add_argument("--results", nargs="*", help="results folder(s) to re-sort with the restored model")
    s.add_argument("--shared", help="shared learning folder (default: environment variable GNR_SHARED_DIR)")
    a = ap.parse_args(argv)
    if a.cmd == "restore":
        cmd_restore(a)
    elif a.cmd == "train":
        cmd_train(a)
    elif a.cmd == "report":
        cmd_report(a)
    else:
        for r in a.results:
            score(r, sort=not a.no_sort, shared=shared_dir(a.shared))


if __name__ == "__main__":
    main()
