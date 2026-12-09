#!/usr/bin/env python3
"""
GNR Finder - GNRs added by hand, and "Refresh" (measure changed lines again).

Added by hand (2 Dec 2026)
  The search can miss a GNR. In GUI: "+ Add GNR", then drag on the map from one end of the GNR to the other.
  The line is saved in RESULTS/manual_lines.csv (map pixels of its two ends) and becomes a normal line of the list:
  picture, chip position, nearest marker + offset, length, angle, inside a flake or not, contrast, how much of it the
  before map already shows, ML probability. It is marked GNR (G) once when it is added; you can change that.
  Added lines are written into candidates.csv (column "manual" = their number, id = 100000 + number) and are put
  back after every new search, so they are never lost. They are exported like the found lines (column found_by).
  They are NOT used to train the ML check: it learns to sort the lines the search finds, and a line the search did not
  find would teach it nothing about those (it is still measured and gets an ML value, for information).

Refresh
  After dragging the ends of a line (or adding / deleting a line by hand) press "Refresh" in the GUI. For every line
  corrected by hand it measures again, at the corrected place and length:
    nearest marker + offset (cor_marker, cor_dx_um, cor_dy_um in candidates.csv), the ML probability (measured on the
    corrected line in the original 16-bit pictures), and the added lines completely.
  cor_key holds the corrected line that was measured: the GUI shows a line as "changed, not measured yet" when its
  correction differs from cor_key.

Usage
  python gnr_manual.py refresh RESULTS        (RESULTS = the results folder with candidates.csv, e.g. ...\\compare)
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

MANUAL_ID0 = 100000
MANUAL_CSV = "manual_lines.csv"
MANUAL_FIELDS = ["uid", "x0_px", "y0_px", "x1_px", "y1_px", "added", "status_written"]
COR_FIELDS = ["cor_key", "cor_marker", "cor_dx_um", "cor_dy_um"]


# ------------------------------------------------------------------------------------------ map geometry
class Geom:
    """Picture positions of the after map (no pictures are read): mosaic pixels <-> picture <-> chip um <-> marker."""

    def __init__(self, res):
        import gnr_ml
        res = Path(res).resolve()
        info = json.loads((res / "compare_info.json").read_text())
        self.after = gnr_ml._locate(info["after"], res)
        mi = json.loads((self.after / "map_info.json").read_text())
        self.info = mi
        self.pix = float(mi["pixel_um"])
        self.W, self.H = int(mi["width"]), int(mi["height"])
        self.rows, self.cols = int(mi["rows"]), int(mi["cols"])
        self.files = list(mi["files"])
        rows = list(csv.DictReader(open(self.after / "tile_positions.csv", newline="")))
        self.P = np.array([[float(r["x_um"]), float(r["y_um"])] for r in rows]) / self.pix      # frame px
        self.O = np.array(mi["origin_um"]) / self.pix
        self.mos = mi["mosaic"]
        self.pitch = float(mi.get("pitch_um", 200.0))
        self.order = mi.get("label_order", "rowcol")

    # mosaic px -> frame px (inverse of the mosaic_x formula in gnr_compare.py)
    def frame_of(self, mx, my):
        m = self.mos
        return (mx + m["crop"][0]) / m["scale"] + m["p_min"][0], (my + m["crop"][1]) / m["scale"] + m["p_min"][1]

    def mosaic_of(self, i, x, y):
        m = self.mos
        return ((self.P[i, 0] + x - m["p_min"][0]) * m["scale"] - m["crop"][0],
                (self.P[i, 1] + y - m["p_min"][1]) * m["scale"] - m["crop"][1])

    def chip_of(self, i, x, y):
        """Chip um of pixel (x, y) of picture i - as gnr_compare.py does it."""
        X, Y = (self.P[i] - self.O) * self.pix + (np.array([x, y]) + 0.5) * self.pix
        return float(X), float(Y)

    def picture_of(self, f0, f1):
        """The after picture that holds the whole line best (largest margin of both ends to its border)."""
        best, bi = -1e18, None
        for i in range(len(self.P)):
            m = min(f0[0] - self.P[i, 0], f1[0] - self.P[i, 0], self.P[i, 0] + self.W - f0[0], self.P[i, 0] + self.W - f1[0],
                    f0[1] - self.P[i, 1], f1[1] - self.P[i, 1], self.P[i, 1] + self.H - f0[1], self.P[i, 1] + self.H - f1[1])
            if m > best:
                best, bi = m, i
        return bi, best

    def marker_of(self, X, Y):
        """Nearest marker and offset from it (um) - the same rule as the search."""
        import stitch_sem as ss
        nm = max(self.rows, self.cols)
        mc, mr = int(np.clip(round(X / self.pitch), 0, nm - 1)), int(np.clip(round(Y / self.pitch), 0, nm - 1))
        return ss.label_of(mr, mc, self.order), X - mc * self.pitch, Y - mr * self.pitch


def marker_of_info(map_info, X, Y):
    """Nearest marker for chip um (X, Y), from a map_info.json dict (used by the export)."""
    import stitch_sem as ss
    pitch = float(map_info.get("pitch_um", 200.0))
    nm = max(int(map_info["rows"]), int(map_info["cols"]))
    mc, mr = int(np.clip(round(X / pitch), 0, nm - 1)), int(np.clip(round(Y / pitch), 0, nm - 1))
    return ss.label_of(mr, mc, map_info.get("label_order", "rowcol")), X - mc * pitch, Y - mr * pitch


# ------------------------------------------------------------------------------------------ files
def read_manual(res):
    f = Path(res) / MANUAL_CSV
    if not f.exists():
        return []
    out = []
    for r in csv.DictReader(open(f, newline="")):
        try:
            out.append({"uid": int(r["uid"]), "p0": (float(r["x0_px"]), float(r["y0_px"])),
                        "p1": (float(r["x1_px"]), float(r["y1_px"])), "added": r.get("added", ""),
                        "status_written": (r.get("status_written") or "") == "1"})
        except (KeyError, ValueError):
            pass
    return out


def write_manual(res, lines):
    f = Path(res) / MANUAL_CSV
    tmp = f.with_suffix(".tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(MANUAL_FIELDS)
        for m in lines:
            w.writerow([m["uid"], f"{m['p0'][0]:.1f}", f"{m['p0'][1]:.1f}", f"{m['p1'][0]:.1f}", f"{m['p1'][1]:.1f}",
                        m["added"], "1" if m["status_written"] else ""])
    tmp.replace(f)


def read_candidates(res):
    f = Path(res) / "candidates.csv"
    with open(f, newline="") as fh:
        rd = csv.DictReader(fh)
        return list(rd.fieldnames or []), list(rd)


def write_candidates(res, fields, rows):
    f = Path(res) / "candidates.csv"
    for r in rows:
        for k in r:
            if k not in fields and not k.startswith("_"):
                fields.append(k)
    tmp = f.with_suffix(".tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(f)


def is_manual(r):
    return bool((r.get("manual") or "").strip())


# ------------------------------------------------------------------------------------------ added lines
def manual_row(G, m):
    """Candidate row of a line added by hand (geometry only; the measured numbers are filled in by measure())."""
    f0, f1 = G.frame_of(*m["p0"]), G.frame_of(*m["p1"])
    i, margin = G.picture_of(f0, f1)
    x0, y0 = f0[0] - G.P[i, 0], f0[1] - G.P[i, 1]
    x1, y1 = f1[0] - G.P[i, 0], f1[1] - G.P[i, 1]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ang = math.degrees(math.atan2(y1 - y0, x1 - x0)) % 180.0
    L = math.hypot(x1 - x0, y1 - y0) * G.pix
    X, Y = G.chip_of(i, cx, cy)
    lab, dx, dy = G.marker_of(X, Y)
    mx, my = G.mosaic_of(i, cx, cy)
    return {
        "id": str(MANUAL_ID0 + m["uid"]), "score": "", "after_sigma": "", "before_strength": "", "length_um": f"{L:.2f}",
        "angle_deg": f"{ang:.1f}", "pair_with": "", "before_coverage": "", "after_picture": str(i + 1),
        "after_file": G.files[i], "x_in_picture": f"{cx:.1f}", "y_in_picture": f"{cy:.1f}", "before_pictures": "",
        "chip_x_um": f"{X:.2f}", "chip_y_um": f"{Y:.2f}", "near_marker": lab, "dx_um": f"{dx:.1f}", "dy_um": f"{dy:.1f}",
        "mosaic_x": f"{mx:.1f}", "mosaic_y": f"{my:.1f}", "aligned": "1", "in_flake": "", "checked": "",
        "manual": str(m["uid"]), "_partly_outside": margin < 0,
    }


def measure_manual(res, rows, verbose=True):
    """Measure the added lines (contrast, before map, flake ...) and fill the columns the search fills for found lines."""
    import gnr_ml
    if not rows:
        return
    # measured on the line exactly as drawn: no fitted ends (adj_dx_um = 0 tells gnr_ml so)
    mrows = [dict(r, adj_dx_um="0", adj_dy_um="0") for r in rows]
    _, feats = gnr_ml.extract(res, mrows, verbose=verbose, ends=None, use_cache=False)
    k = sigma_per_contrast(res)
    for r, f in zip(rows, feats):
        f = f or {}
        cz = max(float(f.get("contrast_z", 0.0)), 0.0)
        r["after_sigma"] = f"{k * cz:.1f}"
        br = float(f.get("before_ridge", 0.0))
        r["before_strength"] = f"{min(max(br, 0.0), 9.99):.2f}"
        # the before map covers the line if it shows a profile there (before_* are 0 where it has no picture)
        has_before = any(abs(float(f.get(k, 0.0))) > 1e-9 for k in ("before_ridge", "before_near_ridge", "before_profile_corr"))
        r["before_coverage"] = "1.00" if has_before else "0.00"
        r["checked"] = "1" if has_before else "0"
        depth = float(f.get("mean_depth_um", 0.0))
        r["in_flake"] = "1" if depth > 0 else "0"
        r["score"] = f"{k * cz * float(r['length_um']):.2f}"
    # earlier cache entries of these lines (other numbers then): drop them, the ML check measures them again
    _drop_cache(res, rows)


def sigma_per_contrast(res):
    """The search gives every line its contrast in its own unit (after_sigma, "x noise" of its line filter); the
    measurement here gives contrast_z (line contrast / pixel noise). Their ratio, from the found lines of this search
    (median), puts an added line on the same scale as the found ones."""
    try:
        fields, rows = read_candidates(res)
        by = {(r["chip_x_um"], r["chip_y_um"]): float(r["after_sigma"]) for r in rows
              if not is_manual(r) and (r.get("after_sigma") or "").strip()}
        q = []
        for r in csv.DictReader(open(Path(res) / "ml_features.csv", newline="")):
            s = by.get((r["chip_x_um"], r["chip_y_um"]))
            cz = float(r.get("contrast_z") or 0)
            if s is not None and cz > 0.5:
                q.append(s / cz)
        if len(q) >= 20:
            return float(np.median(q))
    except (OSError, KeyError, ValueError):
        pass
    return 1.0


def _drop_cache(res, rows):
    cf = Path(res) / "ml_features.csv"
    if not cf.exists():
        return
    keys = {(r["chip_x_um"], r["chip_y_um"]) for r in rows}
    with open(cf, newline="") as fh:
        rd = csv.reader(fh)
        head = next(rd, None)
        if head is None:
            return
        ix, iy = head.index("chip_x_um"), head.index("chip_y_um")
        keep = [l for l in rd if (l[ix], l[iy]) not in keys]
    tmp = cf.with_suffix(".tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(keep)
    tmp.replace(cf)


def _review_rows(res):
    f = Path(res) / "review.csv"
    if not f.exists():
        return None, []
    with open(f, newline="") as fh:
        rd = csv.reader(fh)
        head = next(rd, None)
        return head, [l for l in rd]


def _on_line(x, y, r):
    """The GUI's rule: a review position belongs to a line if it lies on it."""
    cx, cy, L = float(r["chip_x_um"]), float(r["chip_y_um"]), float(r["length_um"])
    a = math.radians(float(r["angle_deg"]))
    ux, uy = math.cos(a), math.sin(a)
    dx, dy = x - cx, y - cy
    return (abs(dx) < 1 and abs(dy) < 1) or (abs(-dx * uy + dy * ux) < 1 and abs(dx * ux + dy * uy) < 0.5 * L + 0.5)


def mark_new_as_gnr(res, new_rows):
    """A line added by hand is a GNR: write G into review.csv once (afterwards your own decision counts)."""
    head, lines = _review_rows(res)
    if head is None:
        head = ["chip_x_um", "chip_y_um", "status", "id", "near_marker", "dx_um", "dy_um", "length_um", "after_picture",
                "adj_x_um", "adj_y_um", "adj_angle_deg", "adj_length_um"]
    n = 0
    for r in new_rows:
        if any(_on_line(float(l[0]), float(l[1]), r) for l in lines if len(l) > 1):
            continue
        lines.append([r["chip_x_um"], r["chip_y_um"], "GNR", r["id"], r["near_marker"], r["dx_um"], r["dy_um"],
                      r["length_um"], r["after_picture"], "", "", "", ""])
        n += 1
    f = Path(res) / "review.csv"
    tmp = f.with_suffix(".tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(lines)
    tmp.replace(f)
    return n


def put_back_manual(res, verbose=True):
    """Add the lines from manual_lines.csv to candidates.csv (replacing earlier copies of them) and measure them.
    Called by "Refresh" and at the end of every search."""
    res = Path(res)
    man = read_manual(res)
    fields, rows = read_candidates(res)
    old = {r["manual"]: r for r in rows if is_manual(r)}
    rows = [r for r in rows if not is_manual(r)]
    if not man:
        if old:
            write_candidates(res, fields, rows)
            if verbose:
                print(f"  {len(old)} line(s) added by hand removed from the list", flush=True)
        return 0
    G = Geom(res)
    new = [manual_row(G, m) for m in man]
    for r in new:
        if r.pop("_partly_outside"):
            print(f"  ! line M{r['manual']} is longer than one picture: measured in picture {r['after_picture']} "
                  f"(the part outside it is not measured)", flush=True)
    measure_manual(res, new, verbose=verbose)
    rows.extend(new)
    if "manual" not in fields:
        fields.append("manual")
    write_candidates(res, fields, rows)
    first = [r for r, m in zip(new, man) if not m["status_written"]]
    if first:
        mark_new_as_gnr(res, first)
        for m in man:
            m["status_written"] = True
        write_manual(res, man)
    if verbose:
        for r in new:
            print(f"  M{r['manual']}: near {r['near_marker']} {float(r['dx_um']):+.1f} / {float(r['dy_um']):+.1f} um, "
                  f"{float(r['length_um']):.1f} um long, {float(r['angle_deg']):.0f} deg, picture {r['after_picture']}, "
                  f"contrast {r['after_sigma']} x noise, " + ("inside a flake" if r["in_flake"] == "1" else "NOT inside a flake")
                  + ("" if r["checked"] == "1" else ", before map has no picture there"), flush=True)
    return len(new)


# ------------------------------------------------------------------------------------------ corrected lines
def cor_key(adj):
    return f"{adj[0]:.2f};{adj[1]:.2f};{adj[2]:.1f};{adj[3]:.2f}"


def update_corrected(res, verbose=True):
    """Nearest marker + offset of every line corrected by hand, at its corrected centre (cor_* columns)."""
    import gnr_ml
    res = Path(res)
    fields, rows = read_candidates(res)
    adj = gnr_ml._review_adj_raw(res, rows)
    G = Geom(res)
    n = 0
    for r, a in zip(rows, adj):
        if a is None:
            for k in COR_FIELDS:
                r[k] = ""
            continue
        lab, dx, dy = G.marker_of(a[0], a[1])
        r["cor_key"], r["cor_marker"], r["cor_dx_um"], r["cor_dy_um"] = cor_key(a), lab, f"{dx:.1f}", f"{dy:.1f}"
        n += 1
    for k in COR_FIELDS:
        if k not in fields:
            fields.append(k)
    write_candidates(res, fields, rows)
    if verbose:
        print(f"  {n} line(s) corrected by hand: marker and offset at the corrected place", flush=True)
    return n


def refresh(res, verbose=True):
    res = Path(res)
    t0 = time.time()
    print("Refresh: measuring the changed lines again ...", flush=True)
    n_man = put_back_manual(res, verbose=verbose)
    update_corrected(res, verbose=verbose)
    try:
        import gnr_ml
        # the ML check measures corrected lines at their corrected place (only lines not measured before take time)
        gnr_ml.score(res, sort=False)
    except Exception as e:  # noqa: BLE001
        print(f"ML check skipped: {e}", flush=True)
    print(f"Done ({n_man} line(s) added by hand, {time.time() - t0:.0f} s).", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("refresh", help="add the lines drawn by hand, measure corrected lines again")
    s.add_argument("results")
    a = ap.parse_args(argv)
    if a.cmd == "refresh":
        refresh(a.results)


if __name__ == "__main__":
    main()
