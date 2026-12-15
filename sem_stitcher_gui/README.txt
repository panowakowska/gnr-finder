GNR Finder  -  stitch SEM maps, find graphene nanoribbons (GNRs)
=====================================================================================================

Start
  Desktop shortcut "GNR Finder" (the program itself: sem_gui\target\release\sem_stitch_gui.exe)
  After changing the source: double-click "Build GNR Finder.bat" (builds the program, makes the shortcut).

Files
  stitch_sem.py    stitches one map (default 26 columns x 39 rows; older maps 26 x 26) using the markers AA ... ZZ
  gnr_compare.py   aligns the after map to the before map, finds NEW thin bright lines, exports the reviewed list
  sem_gui\         source of the program (Rust)

Use
  1 Maps   choose the picture folder of the map BEFORE growth and of the map AFTER growth. The results folder is
           chosen by itself (see Results folder).
           The grid (26 x 26, 26 columns x 39 rows, ...) and the spacing of the rows are read from the stage
           positions in the SEM files; the pixel size too, then calibrated on the 200 um marker spacing.
           Default (if a file has no stage positions): 26 columns x 39 rows, rows 133.3 um apart;
           676 pictures are still taken as 26 x 26 (older maps).
           One map alone can be stitched: leave the other folder empty.
           If pictures are missing (e.g. an incomplete copy) the program names them and does not stitch.
  2 Run    "Find new GNRs": stitches the maps that have no saved stitching yet, aligns the two maps and searches.
           "Only stitch the maps": Overview or Full resolution, no GNR search. A saved map is only drawn again at the
           new resolution (not stitched again).
  Map view Before / After buttons always; Blink (B) and Space once the comparison exists (the before map is then
           aligned pixel by pixel onto the after map).

  Saved maps
           A map is stitched only once. The result is saved next to its pictures, in the sub-folder
           "_gnr_finder_map", and is reused automatically every time this picture folder is used again (also when
           it is compared with another map). Keep that sub-folder together with the pictures.
           "Stitch both again" (Single steps) throws the saved stitching away.
  Results folder
           holds the comparison (candidates, crops, your GNR / not-GNR decisions in review.csv). It is chosen by
           itself from the two maps, one folder per chip, so one chip's search can never overwrite another chip's:
           - earlier results of the same two maps are opened again (also folders made by hand before Dec 2026,
             e.g. result_even_brightness for Ch84: each knows its maps from compare\compare_info.json);
           - else a new folder result_<chip> is made: Ch84_lineinteg8 + Ch84_after_li8 -> result_ch84. If that name
             already holds other maps: "result_ch84 (2)". New folders go to Advanced > Paths > "New results folders
             are made in" (default: the folder that holds the last results folder, e.g. SEM stitch script).
           compare\maps.json records the two maps of a folder. gnr_compare.py refuses to write into a folder of
           other maps (--other-maps-ok overrides). "Open earlier results" (next to the folder name) opens any results
           folder and sets its two maps. To keep an old search before searching again, copy the "compare" sub-folder
           (e.g. to compare_old) inside the same results folder. Nothing is moved or renamed by the program.

  Review   right panel: list of new lines, best first. Click one (or Up/Down): the map zooms there and the panel shows
           a full-resolution crop  before | after | after with the line marked.
           G = GNR, X = not a GNR (saved in review.csv; kept when you search again).
           Up / Down arrows (also Left / Right, N / P, Page Up / Down) = previous / next line in the list.
           Map view: Before / After buttons, Space = switch, B = blink.
           Move: hold W A S D (Shift = 3x faster), Q / E = zoom out / in, mouse wheel = zoom at the cursor.
           M = marks at the ends of the selected line on / off ("Line mark"), to look at the line on its own.
           H = hide / show both side panels (also the << / >> buttons at the ends of the map bar).
           "Only GNRs" = list and map show only the lines marked G.
  Export   "Export list" in the right panel: GNRs only, GNRs + not GNRs, or all candidates; with "Add pictures" every
           line gets a before | after crop and its whole after picture with the line circled and the markers labelled.
           Output: gnr_list.csv (nearest marker, offset from it in um, chip position, length, picture), pictures\,
           index.html.

How the search decides
  ONLY INSIDE hBN FLAKES   GNRs grow only inside flakes; a candidate must lie inside a flake for >= 70 % of its length.
  NOT AT MARKERS           a square of +-20 um around every marker (cross + letters) is never searched.
  NOT ON FLAKE BORDERS     a bright line whose two sides differ (flake on one side, substrate on the other) is a flake
                           edge, not a GNR.
  NEW                      every line is looked up in the before map at the same place; if the before map already shows
                           >= "already-there limit" (0.25) of its strength, it existed before growth and is dropped.

Stitching (what changed on 26 Nov 2026)
  - Only the CROSS of the marker template is compared. Before, the letters "AA" of the template were compared too, so
    other markers matched badly and flake edges were taken as markers -> pictures were misplaced by 20-90 um.
  - A marker sighting is used only if it agrees with the smooth movement of the stage (rotation / scale of the stage,
    < 1 um scatter). Every picture is then searched again where its marker must be (also markers cut by the border).
  - The pixel size is calibrated on the 200 um marker spacing (chip 50 after-RIE map: SEM pixel size was 1 % too large).
  - Faster: pictures are processed in parallel and read only once for measuring, brightness and the overview map.
  Maps stitched with the old version are stitched again automatically (once).

Detection settings (left, "Detection settings"; every setting is explained in the program)
  Shortest GNR 8 um, Line contrast 6-60 x noise, Detection threshold 4.5, GNR width 0.25 um, Already-there limit 0.16 (lines where the before map has no picture are not reported).
  Tuned on the reviewed list of chip 50 (26 Nov 2026: 10 GNRs, 149 not GNRs): all GNRs were 13-26 um long; the search
  went from 20000 to 462 candidates on the whole chip and kept all 10 GNRs.
  Run notices changed settings and only repeats the search. Your G / X decisions are kept (also for lines that are not
  in the current list), matched by position on the chip.
Map view
  Small rings = candidates (at most 40 in view), stronger ring = marked GNR, rejected ones are not drawn; only the
  selected line gets two lines along its length. "GNRs" (map bar) hides the rings.

Not reported as GNR (automatic):
  - lines where the before map has no picture (cannot be checked)
  - lines of which >= 16 % is already visible at the same place in the before map
  - lines with a parallel line within +-2 um in the before map (the two maps can be shifted against each other by
    ~0.5-2 um; >= 5 x noise and >= 30 % of the after contrast) - tuned on the review of chip 50
  - borders of bright regions (thick / bubbled flake parts): the two sides of the line differ more than 1.2 x its contrast

26 x 39 maps (27 Nov 2026)
  - Maps with 39 rows of 26 pictures: rows 133.3 um apart (pictures 160 um high -> no gaps between rows any more),
    columns 200 um apart. Both steps are read from the SEM files (stage positions); --step-y-um overrides.
  - Seams are blended separately along rows and columns (different overlaps).
  - The marker lattice (AA ... ZZ) is sized from the area covered, not from the number of picture rows.
  - The picture numbering: "name.tif" is picture 1, "name-1.tif" picture 2, ... "name-1013.tif" picture 1014.
  - Backup of the previous version: backup_before_26x39_2026-11-27\

ML check (27 Nov 2026) - learns from your G / X decisions which lines are GNRs
  gnr_ml.py measures every candidate (width, contrast, continuity, straightness, both sides of the line, does it
  run on past its ends, is it in the before map ...) and a small model trained on your review.csv gives it a
  probability. Nothing is deleted: the list is only sorted (likely GNRs first, column "ML"), and lines below the
  safe limit (lower than any known GNR, minus a margin) are shown grey as "unlikely".
  Train    "Learn from my reviews" button in the right panel (or "Train GNR model.bat"). Train again after every
           20-50 new G / X; leave lines you are unsure about unmarked. Several chips: drop their results folders
           on "Train GNR model.bat".
  Search   every new search is scored automatically once a model exists (gnr_model.json next to the scripts).
  Files    results folder: candidates.csv gets ml_prob / ml_class, candidates_search_order.csv = original order,
           ml_features.csv = cached measurements.
  Measured in   the original 16-bit SEM pictures (the stitched map is 8-bit), with the before pictures placed onto
           each after picture exactly as in the search; ~1 s per picture once, then cached (ml_features.csv).
  Flake    GNRs start at a flake edge and grow inwards: distance of the line ends to the flake border is measured.
           (Angle to the flake borders modulo 30 deg was tried: the flake outlines are too ragged, no gain.)
  Review   click a column header (# / Marker / Length / ML) to sort, again to reverse. "Hide reviewed" hides G / X.
           U = unsure: skipped for now, stays in the list with "?", not used for learning or export.
  Backup of the version before the ML check: backup_before_ML_2026-11-27\

Navigation (30 Nov 2026)
  - Smooth zoom and movement: the view glides to the new zoom / position (one wheel notch = 25 %, before ~8 %);
    while full-resolution tiles load, the nearest coarser level is shown instead of the blurry overview;
    3 decoders per map in parallel; the other map (before / after) is loaded too, so Space / Blink switch sharp.
  - Arrow keys go through the list, W A S D move the map. The list only scrolls when the selected line is out of view.
  - Side panels can be hidden (H). The left panel no longer grows wider by itself.
  - "Checked only" off: offers to search again keeping the lines where the before map has no picture
    (earlier searches dropped them, so the button changed nothing).
  - Review: G / X go on to the next line ("Next after G / X", can be switched off); "n / N reviewed" counter;
    the crop pictures of the next lines are loaded in the background (no pause when going through the list).
  - Mini-map (bottom right, once zoomed in): where you are on the chip; click or drag on it to go there.
  - "Go to AB" box in the map bar: type a marker, Enter -> the map goes there.
  - Cursor position is shown as nearest marker + offset (um, as in the list), e.g. "near KM +12.3 / -45.0 um".
  - Narrow window: the map bar scrolls sideways (Shift + wheel) instead of pushing the map under the right panel.
  - Backup of the previous version: backup_before_navigation_2026-11-30\

Correcting a line (30 Nov 2026)
  Some found lines are too short / too long or slightly off. Select the line, zoom in until the two end marks
  appear beside its ends, and drag each end mark to where the GNR really ends. The line turns violet, the panel
  shows "xx um long (found yy)", the list shows the length with *. "Reset line" (panel) goes back to the found line.
  Saved in review.csv (columns adj_x_um, adj_y_um, adj_angle_deg, adj_length_um; kept when you search again).
  Learning ("Learn from my reviews"): a corrected line is measured at its corrected place and length.
  Export: gnr_list.csv and the pictures use the corrected position, direction and length (column line_corrected).
  Backup of the previous version: backup_before_line_edit_2026-11-30\

Copies for colleagues + learning (30 Nov 2026)
  "Make distribution.bat" (close GNR Finder first) makes ..\GNR Finder distribution\GNR_Finder_<date>.zip: the
  program, the scripts, your current model (gnr_model.json), your training data (training_sets\), the marker
  template and its own Python (numpy, scipy, opencv, tifffile). Colleagues unzip it and start "GNR Finder.exe" -
  nothing to install. Their guide is README.txt inside the zip (= "README colleagues.txt" here).
  Train first ("Learn from my reviews" or "Train GNR model.bat"), so the copy has your newest model.
  Learning
    - Learned ends: from the ends you drag, GNR Finder learns where GNRs stop (rule: line strength below a learned
      fraction of its middle strength for a learned distance) and fits the ends of every line ("fitted, found ...").
      Used only when it beats the search's ends on lines it did not learn from.
    - Appearance: average cross-section of the confirmed GNRs; how well a line matches it is a model input.
    - "Learn automatically" (left panel, Learning): retrains in the background after every 30 new reviews.
    - Colleagues' training always includes the training sets that come with the program, so it only adds to yours.
    - Collecting everybody's reviews: put the colleagues' ml_training_set.json files (their results folder\compare)
      into sem_stitcher_gui\training_sets\, train, and make a new distribution.
    - Optional shared learning folder (left panel, Learning) pools reviews automatically for a group drive.
  Backup of the version before: backup_before_distribution_2026-11-30\

GNRs added by hand + Refresh (2 Dec 2026)
  Add GNR  A GNR the search missed: "+ Add GNR" (right panel or map bar) or key L, then drag on the map from one end
           of the GNR to the other (zoom in first; the length is shown while you drag; Esc = cancel). The line is
           measured like a found one (picture, marker + offset, length, angle, inside a flake, contrast, before map,
           ML value), listed as M1, M2 ... with the tag "hand", and marked GNR. Drag its end marks to move its ends;
           "Delete line" removes it.
           Saved in results folder\compare\manual_lines.csv; put back into the list after every new search.
           Export: like the found lines; gnr_list.csv column found_by = "added by hand" / "search".
           Not used for learning: the ML check learns to sort the lines the SEARCH finds (it still gets an ML value).
  Refresh  After dragging the ends of a line, the line shows "changed" and its offset is an estimate (*).
           "Refresh (n changed)" measures the changed lines again: nearest marker + offset at the corrected place
           (it can be a different marker), and the ML value measured on the corrected line. A few seconds.
           The export also uses the marker nearest to the corrected line now.
  Also     sorting by Length uses the corrected / fitted length.
  Script   gnr_manual.py (python gnr_manual.py refresh RESULTS\compare does the same as the button).
  Backup of the previous version: backup_before_manual_GNR_2026-12-02\

Even brightness and contrast - TEST (2 Dec 2026)
  Problem (measured on chip 50, all 676 pictures of both maps):
    - the brightness jumps between pictures (before map: substrate 0.3 -> 0.55 of full scale from picture row 15 on,
      same noise = the SEM brightness was changed), contrast + noise drift slowly over the rows;
    - every picture has the same scan shading: left edge ~+10 %, right edge ~-25 %;
    - the brightness model solved from the overlaps (tile_gains.csv) stayed at "no change": 26 x 26 maps have no
      overlap between picture rows (before map: none at all), so nothing was corrected.
  Method (even_brightness.py): common shading pattern (flatfield.npy) + per picture a background plane (offset + slow
    tilt) set to the map's common level + a gain that makes the noise equal (smoothed over 3 x 3 pictures, 0.6 - 1.6).
    Linear and smooth only: original pictures untouched, full resolution, every line keeps its contrast / noise.
    Written into tile_gains.csv + flatfield.npy, which the stitching, the search and the ML check already use.
    Not used on purpose: CLAHE / local background removal (they change line contrast differently in bright and dark
    parts, amplify noise and flatten the flake / substrate contrast the flake mask needs). Charging halos stay.
  Result (check): after map - background spread between pictures 2.6 -> 0.4 x noise, brightness steps at the seams
    2.6 -> 0.6 x noise (median), right edge -3.1 -> -0.5 x noise; before map - spread 2.4 -> 0.2 x noise.
    Your 11 confirmed GNRs: line contrast / noise and width unchanged (within 2 %) for 10; #1007 (3.8 um, faint) has
    two almost equal ridge positions 0.13 um apart and its measurement flips with any slight tilt of the background.
  Try    drop the picture folder of a map onto "Even brightness - try.bat" (both maps of a comparison), then
         re-render the maps in GNR Finder and search again (copy the compare sub-folder first to keep the old search).
         _gnr_finder_map\even_brightness_preview.png shows a block of pictures now | even.
  Undo   "Even brightness - undo.bat" (previous tile_gains.csv / flatfield.npy / contrast.txt / map_info.json are kept
         in _gnr_finder_map\_previous_brightness\), then re-render.
  ML     the model was trained on the previous look. Most of its inputs are contrast / noise ratios (unchanged),
         but e.g. "brightness" changes: review some lines of the new search and train again before trusting the order.

Even brightness v2 (3 Dec 2026) - now ON by default for new maps
  Seen at marker UR (chip 50): a visible seam - the right edge of the left picture darker and noisier.
  Causes and fixes:
    - the dark band at the right edge of every picture is only ~60-100 px wide; v1 stored the shading as a smooth
      64 x 64 pattern and missed it. v2: column profile + row profile at FULL resolution (median of all pictures)
      x a smooth 2-D remainder. Chip 50 after map: right edge band -1.1 -> 0.0 x noise.
    - neighbouring pictures were set each on its own; v2 also matches them in their overlaps (4 pieces per overlap,
      offset + tilt per picture, least squares, held near the picture's own level where there is no overlap).
      Chip 50 after map: seam steps median 0.63 -> 0.19, worst 5 % 2.82 -> 0.86 x noise.
      26 x 39 maps also overlap between rows (~27 um), so their seams are matched in both directions.
    - single noisier pictures (chip 50 before map: picture 537 has 45 % more noise than picture 538): the noise is now
      measured so that 8-bit steps do not hide it, and each picture gets its own contrast factor (v1 smoothed it
      over 3 x 3 pictures). Noise spread between pictures 22 % -> ~2 %.
    - in an overlap the picture that is NOT at its dark scan edge is used (stitch_sem.py weights pixels by the shading
      pattern: >= 95 % of the typical brightness full weight, <= 80 % almost none).
  Resolution: all corrections only re-scale brightness (no resampling, no filtering); the map is drawn at scale 1
    (full resolution). NEW: pictures are placed on whole pixels (no resampling). Before, every picture was shifted by
    its sub-pixel fraction with cubic interpolation - that smooths a picture by a different amount each (chip 50 before
    map at UR: picture 538 shifted 0.44 / 0.63 px looked visibly less noisy and softer than its neighbour 537, shifted
    0.16 / 0.26 px). Position error now <= 0.5 px (0.07 um). --subpixel brings the old way back. Only the map view
    changes: the search and the ML check always measure in the original pictures. (The aligned before map must be
    resampled onto the after map's pixels - bilinear, as the search uses it.) Synthetic test with known 0.2 um lines: line width unchanged (3.0 / 3.0 / 3.5 / 3.5 px in the
    map vs 3.0 / 3.0 / 3.25 / 3.25 px truth, same as without the correction). 
  GNR Finder: "Even brightness and contrast (recommended)" in the stitching settings, on by default: every map
    stitched from now on (26 x 39) gets it automatically; a map made with v1 is updated when it is drawn again.
  Existing maps: "Draw maps again - even brightness.bat" (double-click = the before + after maps set in GNR Finder,
    or drop picture folders on it; close GNR Finder first) draws them again with v2 - positions kept, no new stitching -
    and the aligned before map of the results folders that use them.
  The 26 x 26 before map of chip 50 has no overlap at all (pictures 200 um wide, 200 um apart): there nothing can
    replace a picture's edge, the correction can only even out brightness and contrast.
