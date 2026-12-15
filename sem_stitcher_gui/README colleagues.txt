GNR Finder  -  stitch SEM maps, find new graphene nanoribbons (GNRs), review them, and learn from every review
==============================================================================================================

Install
  Unzip the whole folder "GNR Finder" somewhere you can write to (e.g. Documents or Desktop - not "Program Files").
  Start "GNR Finder.exe". Nothing else to install: the folder has its own Python.
  Tip: right-click "GNR Finder.exe" > Send to > Desktop (create shortcut).

What it does
  1 Maps      Choose the picture folder of the map BEFORE growth and the map AFTER growth (SEM pictures with the
              AA ... ZZ markers; 26 x 39 or 26 x 26 pictures). The results go by themselves to one folder per
              chip in Documents\GNR Finder results (e.g. result_ch84); the same two maps open their results again.
  2 Run       "Find new GNRs": stitches both maps (only once - the stitched map is saved next to the pictures in
              "_gnr_finder_map" and reused), aligns them, and finds thin bright lines that are NEW after growth,
              inside hBN flakes. Lines already there before growth are dropped automatically.
              "Only stitch the maps" makes just the maps.
  Review      Right panel: the list of new lines, likely GNRs first (column ML). Click a line or use the arrow keys:
              the map goes there.  G = GNR,  X = not a GNR,  U = unsure (skipped, not used for learning).
              Before / After / Blink (B, Space) compare the two maps at the same place.
              Wrong length or place? Zoom in and drag the two end marks of the line to its real ends, then press
              "Refresh" (it measures the line again: marker, offset, ML value).
              A GNR the program missed? "+ Add GNR" (or L), then drag on the map from one end of it to the other.
              It is measured, listed as M1, M2 ... and marked as GNR ("Delete line" removes it).
  Export      "Export list": GNRs (and optionally the others) as a table with marker + offset, with pictures.

Keys
  Up / Down  previous / next line      G  GNR      X  not a GNR      U  unsure
  Space  before / after      B  blink      W A S D  move the map (Shift: faster)      Q / E  zoom out / in
  M  line marks on / off      H  hide / show the side panels      mouse wheel  zoom      drag  move the map
  L  add a GNR by hand (drag on the map)      Esc  cancel adding
  "Keys ?" (right panel) shows these in the program.

Machine learning - it gets better with every review
  - Every candidate gets a probability "ML" from a small model that learned from G / X decisions: likely GNRs come
    first. Nothing is ever deleted; lines the model finds very unlikely are only shown grey.
  - It also learns where GNRs really end (from the ends dragged on the map) and what a GNR looks like (its
    cross-section). New lines get fitted ends automatically ("fitted, found ..." in the panel).
  - The model and the reviews it was trained on come with the program (gnr_model.json, training_sets\).
  - Your own reviews add to it: "Learn automatically" (left panel, Learning) retrains in the background after every
    30 new decisions or corrected ends - always together with the reviews that came with the program, so the model
    only gets better. "Learn from my reviews" (right panel) trains right away.
  - Help the whole group: send your ml_training_set.json (in your results folder, sub-folder "compare") to the
    person who makes GNR Finder copies. They add it to training_sets\, train, and send out a new copy - then
    everyone's GNR Finder has learned from everybody's reviews.
  - Optional shared learning folder (left panel, Learning): a folder everyone can write to; reviews are pooled
    there automatically and everyone uses the newest model. Only measurements are stored - no pictures.
  - Good habits: mark only lines you are sure about (G / X), use U when unsure, and correct the ends of GNRs whose
    length is wrong - that teaches the end finder.

Files in this folder
  GNR Finder.exe        the program
  stitch_sem.py, gnr_compare.py, gnr_ml.py   stitching, GNR search, machine learning (run by the program)
  gnr_model.json        the model (retrained on your computer as you review)
  training_sets\        the reviews the model learned from (always included when it retrains)
  marker_template.png   the AA ... ZZ marker cross used for stitching
  shared_folder.txt     optional shared learning folder (empty = not used)
  python\               the bundled Python (numpy, scipy, opencv, tifffile)
  sem_gui_settings.txt  your settings (created at the first start)

Problems
  "Log" (top right) shows what the scripts did. A failed step names the reason in the left panel.
  Pictures must stay in their folder while the program works with them (the stitched map refers to them).
