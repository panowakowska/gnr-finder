//! Fast tiled map viewer with up to two pixel-aligned layers (after map / aligned before map).
//! Zoom levels >= 1 come from the memory-mapped `.view` cache written by the Python scripts, level 0 (full
//! resolution) is decoded tile-by-tile from the TIFF in a worker thread.
use eframe::egui::*;
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread;
use std::time::Instant;
use tiff::decoder::{Decoder, DecodingResult};

type Key = (usize, usize, u32, u32); // layer, level, tile x, tile y

struct Shared {
    m: Mutex<Q>,
    cv: Condvar,
}
#[derive(Default)]
struct Q {
    queue: Vec<(u32, u32)>,
    current: Vec<(u32, u32)>, // tiles being decoded right now (one per worker)
    quit: bool,
}
struct TileMsg {
    key: (u32, u32),
    w: u32,
    h: u32,
    data: Vec<u8>,
}

#[derive(Clone, Copy)]
struct Level {
    w: u32,
    h: u32,
    tw: u32,
    th: u32,
    off: usize,
}

pub struct Marker {
    pub label: String,
    pub x: f32,
    pub y: f32,
    pub overview: bool,
}

/// A candidate line drawn on the map (mosaic pixels).
pub struct CandMark {
    pub x: f32,
    pub y: f32,
    pub angle_deg: f32,
    pub len_px: f32,
    pub status: i8, // 0 = not reviewed, 1 = GNR, -1 = not a GNR, 2 = unsure
    pub verified: bool,
    pub adjusted: bool, // line corrected by hand (end marks dragged)
}

struct Source {
    path: PathBuf,
    levels: Vec<Level>,
    mmap: Option<Mmap>,
    shared: Arc<Shared>,
    rx: mpsc::Receiver<TileMsg>,
}
impl Drop for Source {
    fn drop(&mut self) {
        self.shared.m.lock().unwrap().quit = true;
        self.shared.cv.notify_all();
    }
}

pub struct Viewer {
    layers: Vec<Source>,
    pub active: usize,
    tex: HashMap<Key, (TextureHandle, u64)>,
    center: Vec2,
    zoom: f32,
    need_fit: bool,
    // smooth navigation: the view glides to these targets
    target_zoom: f32,
    anchor: Option<(Vec2, Vec2)>, // zoom around this point: (screen offset from view centre, map point)
    fly_center: Option<Vec2>,
    want_fit: bool,
    pan_dir: Vec2, // held WASD keys (set by the app every frame)
    pan_vel: Vec2,
    zoom_dir: f32, // held Q / E keys
    view_size: Vec2,
    mini: HashMap<usize, TextureHandle>, // overview picture per layer for the mini-map
    frame: u64,
    pub markers: Vec<Marker>,
    pub show_markers: bool,
    pub cands: Vec<CandMark>,
    pub show_cands: bool,
    pub show_sel_mark: bool, // marking of the selected line (M hides it to look at the line alone)
    /// dragging an end mark of the selected line: (index in cands, end -1 / +1, grab offset on screen)
    drag_end: Option<(usize, f32, Vec2)>,
    /// a finished correction: (index in cands, end -1, end +1) in map pixels; taken by the app
    pub edit_done: Option<(usize, Vec2, Vec2)>,
    /// "Add GNR": dragging on the map draws a line instead of moving the map
    pub draw_mode: bool,
    /// the line being drawn: start and current end (map px)
    draw_line: Option<(Vec2, Vec2)>,
    /// a line was drawn (map px of its two ends): the app adds it
    pub draw_done: Option<(Vec2, Vec2)>,
    pub selected: Option<usize>,
    pub clicked_cand: Option<usize>,
    pub um_per_px: Option<f32>,
    pub path: Option<PathBuf>,
    pub error: Option<String>,
    pub info: String,
    pub building_cache: bool,
    note: String,
}

fn open_decoder(path: &Path) -> Result<Decoder<BufReader<File>>, String> {
    let f = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    Decoder::new(BufReader::new(f)).map_err(|e| format!("cannot read TIFF: {e}"))
}

/// Decode every full-resolution tile and check sizes (used by --selftest).
pub fn selftest(path: &Path) -> Result<String, String> {
    let mut d = open_decoder(path)?;
    let (w, h) = d.dimensions().map_err(|e| e.to_string())?;
    let (tw, th) = d.chunk_dimensions();
    let across = (w + tw - 1) / tw;
    let down = (h + th - 1) / th;
    let t = std::time::Instant::now();
    for i in 0..across * down {
        let (cw, ch) = d.chunk_data_dimensions(i);
        match d.read_chunk(i).map_err(|e| e.to_string())? {
            DecodingResult::U8(v) => {
                if v.len() != (cw * ch) as usize {
                    return Err(format!("tile {i}: {} bytes, expected {}", v.len(), cw * ch));
                }
            }
            _ => return Err("not 8-bit".into()),
        }
    }
    Ok(format!("{w}x{h}, tiles {tw}x{th}, {} tiles ok in {:.2}s", across * down, t.elapsed().as_secs_f32()))
}

fn open_source(ctx: &Context, path: &Path) -> Result<Source, String> {
    let mut d = open_decoder(path)?;
    let (w, h) = d.dimensions().map_err(|e| e.to_string())?;
    let (tw, th) = d.chunk_dimensions();
    if tw > 4096 || th > 4096 {
        return Err("This TIFF is not tiled - create it with the stitching script (Run).".into());
    }
    let mut levels = vec![Level { w, h, tw, th, off: 0 }];
    let mut mmap = None;
    let name = path.file_name().unwrap().to_string_lossy().to_string();
    let vt = path.with_file_name(format!("{name}.view.txt"));
    let vb = path.with_file_name(format!("{name}.view"));
    if let (Ok(txt), Ok(f)) = (std::fs::read_to_string(&vt), File::open(&vb)) {
        for l in txt.lines() {
            let v: Vec<usize> = l.split_whitespace().filter_map(|s| s.parse().ok()).collect();
            if v.len() == 3 {
                levels.push(Level { w: v[0] as u32, h: v[1] as u32, tw: 512, th: 512, off: v[2] });
            }
        }
        mmap = unsafe { Mmap::map(&f).ok() };
        // a zoom cache from an earlier rendering of this map (other resolution) would show the wrong picture when
        // zoomed out: its first level must be the half-size version of THIS file, otherwise it is rebuilt
        let fits = levels.get(1).map_or(true, |l1| (l1.w as i64 - ((w as i64 + 1) / 2)).abs() <= 2 && (l1.h as i64 - ((h as i64 + 1) / 2)).abs() <= 2);
        if mmap.is_none() || !fits {
            levels.truncate(1);
            mmap = None;
        }
    }
    let shared = Arc::new(Shared { m: Mutex::new(Q::default()), cv: Condvar::new() });
    let (tx, rx) = mpsc::channel();
    let across = (w + tw - 1) / tw;
    // several decoders in parallel: full-resolution tiles appear much faster when zooming in or moving
    for _ in 0..3 {
        let (sh, p, c, tx) = (shared.clone(), path.to_path_buf(), ctx.clone(), tx.clone());
        thread::spawn(move || {
            let Ok(mut dec) = open_decoder(&p) else { return };
            loop {
                let key = {
                    let mut g = sh.m.lock().unwrap();
                    loop {
                        if g.quit {
                            return;
                        }
                        if let Some(k) = g.queue.pop() {
                            g.current.push(k);
                            break k;
                        }
                        g = sh.cv.wait(g).unwrap();
                    }
                };
                let idx = key.1 * across + key.0;
                let (cw, ch) = dec.chunk_data_dimensions(idx);
                let res = dec.read_chunk(idx);
                sh.m.lock().unwrap().current.retain(|k| *k != key);
                if let Ok(DecodingResult::U8(v)) = res {
                    if v.len() == (cw * ch) as usize {
                        if tx.send(TileMsg { key, w: cw, h: ch, data: v }).is_err() {
                            return;
                        }
                        c.request_repaint();
                    }
                }
            }
        });
    }
    Ok(Source { path: path.to_path_buf(), levels, mmap, shared, rx })
}

impl Viewer {
    pub fn new() -> Self {
        Self {
            layers: vec![],
            active: 0,
            tex: HashMap::new(),
            center: Vec2::ZERO,
            zoom: 1.0,
            need_fit: true,
            target_zoom: 1.0,
            anchor: None,
            fly_center: None,
            want_fit: false,
            pan_dir: Vec2::ZERO,
            pan_vel: Vec2::ZERO,
            zoom_dir: 0.0,
            view_size: vec2(1000.0, 800.0),
            mini: HashMap::new(),
            frame: 0,
            markers: vec![],
            show_markers: false,
            cands: vec![],
            show_cands: true,
            show_sel_mark: true,
            drag_end: None,
            edit_done: None,
            draw_mode: false,
            draw_line: None,
            draw_done: None,
            selected: None,
            clicked_cand: None,
            um_per_px: None,
            path: None,
            error: None,
            info: String::new(),
            building_cache: false,
            note: String::new(),
        }
    }
    #[allow(dead_code)]
    pub fn loaded(&self) -> bool {
        !self.layers.is_empty()
    }
    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }
    /// Map size in pixels (full resolution).
    pub fn size(&self) -> Option<[u32; 2]> {
        self.layers.first().map(|s| [s.levels[0].w, s.levels[0].h])
    }
    /// Layers that are big but have no zoom-level cache (zoomed-out viewing would decode every full-res tile).
    pub fn needs_cache(&self) -> Vec<PathBuf> {
        self.layers.iter().filter(|s| s.levels.len() == 1 && s.levels[0].w.max(s.levels[0].h) > 2048).map(|s| s.path.clone()).collect()
    }

    /// Load the main map (layer 0); removes any second layer.
    pub fn load(&mut self, ctx: &Context, path: &Path) {
        self.layers.clear();
        self.tex.clear();
        self.mini.clear();
        self.error = None;
        self.markers.clear();
        self.um_per_px = None;
        self.note.clear();
        self.active = 0;
        self.path = Some(path.to_path_buf());
        match open_source(ctx, path) {
            Ok(s) => {
                let l0 = s.levels[0];
                self.info = format!("{} x {} px", l0.w, l0.h);
                self.layers.push(s);
                self.need_fit = true;
                if path.file_name().map_or(false, |n| n.to_string_lossy().eq_ignore_ascii_case("mosaic.tif")) {
                    self.load_markers(&path.with_file_name("view_markers.csv"));
                }
                let info = path.with_file_name(format!("{}.info.txt", path.file_name().unwrap().to_string_lossy()));
                if let Ok(t) = std::fs::read_to_string(info) {
                    self.um_per_px = t.lines().find_map(|l| l.strip_prefix("um_per_px=")).and_then(|v| v.trim().parse().ok());
                }
            }
            Err(e) => self.error = Some(e),
        }
    }
    /// Add a second, pixel-aligned layer (same size as layer 0). Returns false if it does not fit.
    pub fn load_alt(&mut self, ctx: &Context, path: &Path) -> bool {
        self.layers.truncate(1);
        self.tex.retain(|k, _| k.0 == 0);
        self.mini.retain(|k, _| *k == 0);
        let Some(size) = self.size() else { return false };
        match open_source(ctx, path) {
            Ok(s) if [s.levels[0].w, s.levels[0].h] == size => {
                self.layers.push(s);
                true
            }
            _ => false,
        }
    }

    fn load_markers(&mut self, p: &Path) {
        if let Ok(txt) = std::fs::read_to_string(p) {
            for l in txt.lines().skip(1) {
                let f: Vec<&str> = l.split(',').collect();
                if f.len() >= 4 {
                    if let (Ok(x), Ok(y)) = (f[1].parse(), f[2].parse()) {
                        self.markers.push(Marker { label: f[0].into(), x, y, overview: f[3].trim() == "1" });
                    }
                }
            }
        }
    }

    /// Release the map files (so the scripts can overwrite them) and show `note` instead.
    pub fn close(&mut self, note: &str) {
        self.layers.clear();
        self.tex.clear();
        self.mini.clear();
        self.markers.clear();
        self.error = None;
        self.info.clear();
        self.note = note.into();
    }

    /// Whole map in view (glides there).
    pub fn fit(&mut self) {
        self.want_fit = true;
    }
    /// One map pixel = one screen pixel (zooms around the view centre).
    pub fn actual_size(&mut self) {
        self.anchor = None;
        self.target_zoom = 1.0;
    }
    /// Keys held this frame: pan direction (WASD, -1..1 per axis, larger = faster) and zoom (+1 in, -1 out).
    pub fn set_keys(&mut self, pan: Vec2, zoom: f32) {
        self.pan_dir = pan;
        self.zoom_dir = zoom;
    }

    /// Go to a map point and show about `span_um` across the view.
    pub fn goto(&mut self, x: f32, y: f32, span_um: f32) {
        let z = self.um_per_px.map_or(1.0, |u| self.view_size.x * u / span_um);
        self.target_zoom = z.min(32.0);
        self.zoom = self.zoom.min(self.target_zoom); // focus() only zooms in
        self.focus(x, y, self.target_zoom);
    }
    /// Map position of a marker label (AA ... ZZ, any case).
    pub fn marker_pos(&self, label: &str) -> Option<Vec2> {
        let l = label.trim();
        self.markers.iter().find(|m| m.label.eq_ignore_ascii_case(l)).map(|m| vec2(m.x, m.y))
    }
    /// Nearest marker to a map point: label and offset (um, x right / y down, as in the candidate list).
    fn nearest_marker(&self, p: Vec2) -> Option<(&str, f32, f32)> {
        let u = self.um_per_px?;
        let m = self.markers.iter().min_by(|a, b| {
            let da = (vec2(a.x, a.y) - p).length_sq();
            let db = (vec2(b.x, b.y) - p).length_sq();
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        })?;
        Some((m.label.as_str(), (p.x - m.x) * u, (p.y - m.y) * u))
    }

    /// Centre the view on a map point, zooming in to at least `min_zoom`. Glides there when the point is near;
    /// far away it jumps (a long glide at high zoom would only show a blur).
    pub fn focus(&mut self, x: f32, y: f32, min_zoom: f32) {
        self.need_fit = false;
        self.want_fit = false;
        self.anchor = None;
        let target = vec2(x, y);
        self.target_zoom = self.target_zoom.max(min_zoom).min(32.0);
        let dist_screen = (target - self.center).length() * self.zoom;
        if dist_screen > 1.5 * self.view_size.length() {
            self.center = target;
            self.zoom = self.target_zoom;
            self.fly_center = None;
        } else {
            self.fly_center = Some(target);
        }
    }

    pub fn ui(&mut self, ui: &mut Ui) {
        self.clicked_cand = None;
        let rect = ui.available_rect_before_wrap();
        // the map takes the mouse everywhere except a narrow strip at its left / right edge: there the borders of the
        // side panels can be grabbed to resize them (the map used to take that half of their grab zone)
        ui.allocate_rect(rect, Sense::hover());
        let resp = ui.interact(rect.shrink2(vec2(10.0, 0.0)), ui.id().with("map_area"), Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, crate::theme::MAP_BG);
        if let Some(e) = &self.error {
            painter.text(rect.center(), Align2::CENTER_CENTER, e, FontId::proportional(15.0), crate::theme::ERR);
            return;
        }
        if self.layers.is_empty() {
            // empty state: the logo icon (faint) and a short hint
            let c = rect.center() - vec2(0.0, 30.0);
            let tex = ui.ctx().memory_mut(|m| m.data.get_temp::<TextureHandle>(Id::new("app_icon_big")));
            let tex = tex.or_else(|| {
                let img = image::load_from_memory(include_bytes!("../assets/app_icon_256.png")).ok()?.to_rgba8();
                let ci = ColorImage::from_rgba_unmultiplied([img.width() as usize, img.height() as usize], img.as_raw());
                let t = ui.ctx().load_texture("app_icon_big", ci, TextureOptions::LINEAR);
                ui.ctx().memory_mut(|m| m.data.insert_temp(Id::new("app_icon_big"), t.clone()));
                Some(t)
            });
            if let Some(t) = tex {
                let r = Rect::from_center_size(c, vec2(96.0, 96.0));
                painter.image(t.id(), r, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
            }
            let (t1, t2) = if self.note.is_empty() {
                ("No map yet", "Choose the before / after picture folders on the left and press \"Find new GNRs\".")
            } else {
                ("Working ...", self.note.as_str())
            };
            painter.text(c + vec2(0.0, 58.0), Align2::CENTER_TOP, t1, FontId::new(17.0, FontFamily::Name("semibold".into())), crate::theme::TEXT);
            painter.text(c + vec2(0.0, 84.0), Align2::CENTER_TOP, t2, FontId::proportional(13.5), crate::theme::MUTED);
            return;
        }
        let li = self.active.min(self.layers.len() - 1);
        self.frame += 1;
        let l0 = self.layers[0].levels[0];
        let (mw, mh) = (l0.w as f32, l0.h as f32);
        self.view_size = rect.size();
        let fit_zoom = (rect.width() / mw).min(rect.height() / mh) * 0.98;
        if self.need_fit {
            self.zoom = fit_zoom;
            self.target_zoom = fit_zoom;
            self.center = vec2(mw / 2.0, mh / 2.0);
            self.need_fit = false;
            self.want_fit = false;
            self.anchor = None;
            self.fly_center = None;
        }
        if self.want_fit {
            self.want_fit = false;
            self.anchor = None;
            self.target_zoom = fit_zoom;
            self.fly_center = Some(vec2(mw / 2.0, mh / 2.0));
        }
        let min_zoom = (rect.width() / mw).min(rect.height() / mh) * 0.3;
        let max_zoom = 32.0;
        let dt = ui.input(|i| i.stable_dt).clamp(0.001, 0.05);
        let ease = 1.0 - (-dt * 16.0).exp(); // ~90 % of the way in 0.15 s
        // ---- interaction
        if self.draw_mode {
            // "Add GNR": press at one end of the GNR, drag to the other end, release
            let to_map = |p: Pos2, c: Vec2, z: f32| c + (p - rect.center()) / z;
            if resp.drag_started() {
                if let Some(p) = ui.input(|i| i.pointer.press_origin()).or(resp.interact_pointer_pos()) {
                    let m = to_map(p, self.center, self.zoom);
                    self.draw_line = Some((m, m));
                }
            }
            if resp.dragged() {
                if let (Some(p), Some(l)) = (resp.interact_pointer_pos(), self.draw_line.as_mut()) {
                    l.1 = to_map(p, self.center, self.zoom);
                }
                ui.ctx().request_repaint();
            }
            if resp.drag_stopped() {
                if let Some((a, b)) = self.draw_line.take() {
                    if (b - a).length() * self.zoom >= 6.0 {
                        self.draw_done = Some((a, b));
                    }
                }
            }
            if resp.hovered() {
                ui.ctx().set_cursor_icon(CursorIcon::Crosshair);
            }
        } else if resp.dragged() {
            self.center -= resp.drag_delta() / self.zoom;
            self.fly_center = None;
            self.anchor = None;
            self.target_zoom = self.zoom;
        }
        if resp.double_clicked() {
            self.fit();
        }
        if resp.hovered() {
            // the raw wheel steps (egui's own smoothing is replaced by the glide below); pinch-zoom on touchpads
            let (raw, pinch, shift, ctrl) = ui.input(|i| (i.raw_scroll_delta, i.zoom_delta(), i.modifiers.shift, i.modifiers.command));
            let notch = if shift { raw.x } else { raw.y };
            let mut f = (notch * 0.0045).exp(); // one wheel notch (50 points) = 25 % zoom
            if !ctrl {
                f *= pinch; // with Ctrl the wheel is already in `raw`
            }
            if (f - 1.0).abs() > 1e-4 {
                if let Some(m) = ui.input(|i| i.pointer.hover_pos()) {
                    let off = m - rect.center();
                    let map_pt = self.center + off / self.zoom;
                    self.target_zoom = (self.target_zoom * f).clamp(min_zoom, max_zoom);
                    self.anchor = Some((off, map_pt));
                    self.fly_center = None;
                }
            }
        }
        // keys held: Q / E zoom around the view centre, WASD glide
        if self.zoom_dir != 0.0 {
            self.anchor = None;
            self.target_zoom = (self.target_zoom * (self.zoom_dir * dt * 2.2).exp()).clamp(min_zoom, max_zoom);
            self.zoom = self.target_zoom;
        }
        let want_vel = self.pan_dir * rect.width().min(rect.height()) * 0.9; // screen px / s
        self.pan_vel += (want_vel - self.pan_vel) * (1.0 - (-dt * 12.0).exp());
        if self.pan_vel.length() < 1.0 && self.pan_dir == Vec2::ZERO {
            self.pan_vel = Vec2::ZERO;
        }
        if self.pan_vel != Vec2::ZERO {
            self.center += self.pan_vel * dt / self.zoom;
            self.fly_center = None;
            self.anchor = None;
        }
        // ---- glide towards the targets
        self.target_zoom = self.target_zoom.clamp(min_zoom, max_zoom);
        let mut moving = self.pan_vel != Vec2::ZERO || self.zoom_dir != 0.0;
        if (self.target_zoom / self.zoom - 1.0).abs() > 1e-3 {
            self.zoom = (self.zoom.ln() + (self.target_zoom.ln() - self.zoom.ln()) * ease).exp();
            moving = true;
        } else {
            self.zoom = self.target_zoom;
        }
        if let Some((off, p)) = self.anchor {
            self.center = p - off / self.zoom;
            if self.zoom == self.target_zoom {
                self.anchor = None;
            }
        }
        if let Some(c) = self.fly_center {
            self.center += (c - self.center) * ease;
            if (c - self.center).length() * self.zoom < 0.3 {
                self.center = c;
                self.fly_center = None;
            } else {
                moving = true;
            }
        }
        self.center = self.center.clamp(Vec2::ZERO, vec2(mw, mh));
        if moving {
            ui.ctx().request_repaint();
        }
        let zoom = self.zoom;
        let center = self.center;
        let to_screen = |p: Vec2| rect.center() + (p - center) * zoom;
        let view_min = center - rect.size() / (2.0 * zoom);
        let view_max = center + rect.size() / (2.0 * zoom);

        // collect full-resolution tiles from the workers of all layers
        let ctx = ui.ctx().clone();
        let opts = TextureOptions { magnification: TextureFilter::Nearest, minification: TextureFilter::Linear, ..TextureOptions::LINEAR };
        for (l, src) in self.layers.iter().enumerate() {
            while let Ok(t) = src.rx.try_recv() {
                let img = ColorImage::from_gray([t.w as usize, t.h as usize], &t.data);
                let h = ctx.load_texture("t0", img, opts);
                self.tex.insert((l, 0, t.key.0, t.key.1), (h, self.frame));
            }
        }
        // The shown layer is drawn from coarse to fine: every zoom level already in memory is painted, so while the
        // sharp tiles load the picture is only slightly soft (no jump back to the very coarse overview). The other
        // layer (before / after) is loaded too, so Space / Blink switch without blur.
        let t_start = Instant::now();
        let mut pending = false;
        let mut level0_ok_shown = true;
        let mut order: Vec<usize> = vec![li];
        order.extend((0..self.layers.len()).filter(|&l| l != li));
        for &l in &order {
            let draw = l == li;
            let src = &self.layers[l];
            // pick level: coarsest level whose scale is still >= the screen zoom
            let nlev = src.levels.len();
            let k = if nlev > 1 { ((1.0 / zoom).log2().floor().max(0.0) as usize).min(nlev - 1) } else { 0 };
            let coarsest = nlev - 1;
            let level0_ok = nlev > 1 || zoom >= 0.2 || mw.max(mh) <= 2048.0;
            if draw {
                level0_ok_shown = level0_ok;
            }
            let mut want0: Vec<((u32, u32), f32)> = vec![];
            for lv in (k..=coarsest).rev() {
                // load: the overview, the wanted level and the one just coarser (quick stand-in while level 0 decodes)
                let load = lv == coarsest || lv == k || lv == k + 1;
                if !draw && !load {
                    continue;
                }
                let lvl = src.levels[lv];
                let (fx, fy) = (l0.w as f32 / lvl.w as f32, l0.h as f32 / lvl.h as f32);
                let tx0 = (view_min.x / fx / lvl.tw as f32).floor().max(0.0) as u32;
                let ty0 = (view_min.y / fy / lvl.th as f32).floor().max(0.0) as u32;
                let tx1 = ((view_max.x / fx / lvl.tw as f32).floor().max(-1.0) as i64).min(((lvl.w + lvl.tw - 1) / lvl.tw) as i64 - 1);
                let ty1 = ((view_max.y / fy / lvl.th as f32).floor().max(-1.0) as i64).min(((lvl.h + lvl.th - 1) / lvl.th) as i64 - 1);
                for ty in ty0 as i64..=ty1 {
                    for tx in tx0 as i64..=tx1 {
                        let key = (l, lv, tx as u32, ty as u32);
                        if !self.tex.contains_key(&key) && load {
                            if lv == 0 {
                                if level0_ok {
                                    let c = vec2((tx as f32 + 0.5) * lvl.tw as f32, (ty as f32 + 0.5) * lvl.th as f32);
                                    want0.push(((tx as u32, ty as u32), (c - center).length_sq()));
                                }
                            } else if t_start.elapsed().as_secs_f32() < 0.008 {
                                if let Some(mm) = &src.mmap {
                                    let x0 = tx as u32 * lvl.tw;
                                    let y0 = ty as u32 * lvl.th;
                                    let cw = lvl.tw.min(lvl.w - x0);
                                    let ch = lvl.th.min(lvl.h - y0);
                                    let mut buf = Vec::with_capacity((cw * ch) as usize);
                                    for y in y0..y0 + ch {
                                        let s = lvl.off + (y as usize) * lvl.w as usize + x0 as usize;
                                        if s + cw as usize > mm.len() {
                                            break;
                                        }
                                        buf.extend_from_slice(&mm[s..s + cw as usize]);
                                    }
                                    if buf.len() == (cw * ch) as usize {
                                        let img = ColorImage::from_gray([cw as usize, ch as usize], &buf);
                                        let h = ctx.load_texture("tm", img, opts);
                                        self.tex.insert(key, (h, self.frame));
                                    }
                                }
                            } else {
                                pending = true;
                            }
                        }
                        if let Some((h, used)) = self.tex.get_mut(&key) {
                            *used = self.frame;
                            if draw {
                                let x0 = tx as f32 * lvl.tw as f32;
                                let y0 = ty as f32 * lvl.th as f32;
                                let sz = h.size_vec2();
                                let r = Rect::from_min_max(to_screen(vec2(x0 * fx, y0 * fy)), to_screen(vec2((x0 + sz.x) * fx, (y0 + sz.y) * fy)));
                                painter.image(h.id(), r, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
                            }
                        }
                    }
                }
            }
            // ask the workers for missing full-resolution tiles (nearest to the view centre first; they pop from the end)
            want0.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
            let mut g = src.shared.m.lock().unwrap();
            let mut q: Vec<(u32, u32)> = want0.into_iter().map(|t| t.0).filter(|t| !g.current.contains(t)).take(96).collect();
            q.reverse();
            let any = !q.is_empty();
            g.queue = q;
            drop(g);
            if any {
                src.shared.cv.notify_all();
            }
        }
        if pending {
            ui.ctx().request_repaint();
        }
        // evict the tiles not seen for the longest time (never the ones in view)
        if self.tex.len() > 700 {
            let frame = self.frame;
            let mut v: Vec<(Key, u64)> = self.tex.iter().filter(|(_, v)| v.1 < frame).map(|(k, v)| (*k, v.1)).collect();
            v.sort_by_key(|x| x.1);
            let n = (self.tex.len() - 500).min(v.len());
            for (k, _) in v.into_iter().take(n) {
                self.tex.remove(&k);
            }
        }
        let level0_ok = level0_ok_shown;
        if !level0_ok {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                if self.building_cache {
                    "Building the zoom cache for this map (see log) ...\nZoom in to look at full resolution meanwhile."
                } else {
                    "This map has no zoom cache - zoom in, or click 'Build zoom cache' above."
                },
                FontId::proportional(16.0),
                crate::theme::ACCENT,
            );
        }

        // marker overlay
        if self.show_markers {
            let lab = zoom > 0.1 * (2048.0 / mw.max(2048.0)).max(0.2);
            for m in &self.markers {
                let p = to_screen(vec2(m.x, m.y));
                if !rect.expand(20.0).contains(p) {
                    continue;
                }
                let col = if m.overview { crate::theme::MARK } else { Color32::from_rgb(200, 176, 236) };
                painter.line_segment([p - vec2(6.0, 0.0), p + vec2(6.0, 0.0)], Stroke::new(1.5_f32, col));
                painter.line_segment([p - vec2(0.0, 6.0), p + vec2(0.0, 6.0)], Stroke::new(1.5_f32, col));
                if lab {
                    painter.text(p + vec2(7.0, -7.0), Align2::LEFT_BOTTOM, &m.label, FontId::proportional(12.0), crate::theme::MARK);
                }
            }
        }
        // dragging an end mark of the selected line: that end follows the pointer, the other end stays
        if let Some((n, s, grab)) = self.drag_end {
            let down = ui.input(|i| i.pointer.primary_down());
            match (ui.input(|i| i.pointer.interact_pos()), self.cands.get_mut(n)) {
                (Some(pp), Some(c)) if down => {
                    let a = c.angle_deg.to_radians();
                    let d = vec2(a.cos(), a.sin());
                    let fixed = vec2(c.x, c.y) - d * s * c.len_px / 2.0; // map px
                    let moved = center + (pp + grab - rect.center()) / zoom;
                    let v = (moved - fixed) * s; // direction from end -1 to end +1
                    if v.length() >= 3.0 {
                        let mid = (fixed + moved) / 2.0;
                        c.x = mid.x;
                        c.y = mid.y;
                        c.angle_deg = v.y.atan2(v.x).to_degrees();
                        c.len_px = v.length();
                    }
                    ui.ctx().request_repaint();
                }
                (_, Some(c)) if !down => {
                    // released: the correction is done (the app saves it)
                    let a = c.angle_deg.to_radians();
                    let dd = vec2(a.cos(), a.sin()) * c.len_px / 2.0;
                    self.edit_done = Some((n, vec2(c.x, c.y) - dd, vec2(c.x, c.y) + dd));
                    self.drag_end = None;
                }
                _ => self.drag_end = None,
            }
        }
        // candidate overlay (cands are in rank order): only the best ones in view, so the map stays readable;
        // brackets beside the line ends keep the line itself visible; far out a small dot per line
        if self.show_cands {
            const MAX_DRAW: usize = 40;
            let mut best: Option<(usize, f32)> = None;
            let click = if resp.clicked() { resp.interact_pointer_pos() } else { None };
            let mut drawn = 0;
            let mut order: Vec<usize> = (0..self.cands.len()).collect();
            if let Some(s) = self.selected {
                order.retain(|&k| k != s);
                order.push(s); // selected one last = on top
            }
            for n in order {
                let c = &self.cands[n];
                let p = to_screen(vec2(c.x, c.y));
                if !rect.expand(30.0).contains(p) {
                    continue;
                }
                let sel = self.selected == Some(n);
                if !sel {
                    if drawn >= MAX_DRAW {
                        continue;
                    }
                    drawn += 1;
                }
                // rejected lines are not drawn at all; the others as a small ring at the line centre (the image stays
                // readable); only the selected line gets the two brackets along its length
                if c.status < 0 && !sel {
                    continue;
                }
                let col = match (c.status, sel) {
                    (_, true) => crate::theme::MARK,
                    (1, _) => Color32::from_rgb(200, 176, 236),
                    _ if !c.verified => Color32::from_rgba_unmultiplied(200, 190, 215, 150),
                    _ => Color32::from_rgba_unmultiplied(200, 176, 236, 200),
                };
                let a = c.angle_deg.to_radians();
                let d = vec2(a.cos(), a.sin());
                let half = c.len_px * zoom / 2.0;
                if !sel {
                    let r = if c.status == 1 { 6.0 } else { 4.5 };
                    painter.circle_stroke(p, r + 1.0, Stroke::new(3.0_f32, Color32::from_black_alpha(110)));
                    painter.circle_stroke(p, r + 1.0, Stroke::new(if c.status == 1 { 2.2_f32 } else { 1.4_f32 }, col));
                } else if self.show_sel_mark {
                    // end marks just beyond the two line ends: a short bar across the line axis and a tail pointing
                    // away; the line itself stays completely free. Far out (short on screen) a ring around it.
                    // The end marks can be dragged to correct where the line really ends.
                    // light outline: the green / violet marks stand out on dark and on bright parts of the map
                    let halo = Color32::from_white_alpha(170);
                    let col = if c.adjusted { crate::theme::GNR_EDIT } else { col };
                    if half < 10.0 {
                        painter.circle_stroke(p, half + 12.0, Stroke::new(3.5_f32, halo));
                        painter.circle_stroke(p, half + 12.0, Stroke::new(1.8_f32, col));
                    } else {
                        let nrm = vec2(-d.y, d.x);
                        let gap = 7.0;
                        for s in [-1.0_f32, 1.0] {
                            let e = p + d * s * (half + gap);
                            let end = p + d * s * half; // the line end itself (screen)
                            let h = ui.interact(Rect::from_center_size(e, vec2(26.0, 26.0)), ui.id().with(("line_end", s as i32)), Sense::drag());
                            if h.drag_started() {
                                if let Some(pp) = h.interact_pointer_pos() {
                                    self.drag_end = Some((n, s, end - pp));
                                }
                            }
                            let active = h.hovered() || h.dragged();
                            if active {
                                ui.ctx().set_cursor_icon(if h.dragged() { CursorIcon::Grabbing } else { CursorIcon::Grab });
                                painter.circle_filled(e, 11.0, Color32::from_black_alpha(90));
                            }
                            let w = if active { 3.5_f32 } else { 2.6 };
                            let segs = [[e - nrm * 7.0, e + nrm * 7.0], [e, e + d * s * 12.0]];
                            for seg in segs {
                                painter.line_segment(seg, Stroke::new(w + 2.0, halo));
                            }
                            for seg in segs {
                                painter.line_segment(seg, Stroke::new(w, col));
                            }
                        }
                    }
                }
                if let Some(cp) = click {
                    let dist = (cp - p).length();
                    if dist < 14.0_f32.max(half * 0.6) && best.map_or(true, |b| dist < b.1) {
                        best = Some((n, dist));
                    }
                }
            }
            self.clicked_cand = best.map(|b| b.0);
        }
        // overlays in small translucent pills: layer, cursor position, zoom, scale bar
        let pill = |pos: Pos2, anchor: Align2, text: String, font: FontId, col: Color32| {
            let galley = painter.layout_no_wrap(text, font, col);
            let size = galley.size() + vec2(18.0, 10.0);
            let r = anchor.anchor_size(pos, size);
            painter.rect_filled(r, 7.0, Color32::from_black_alpha(165));
            painter.galley(r.min + vec2(9.0, 5.0), galley, col);
            r
        };
        if self.layers.len() > 1 {
            let (t, c) = if li == 0 {
                ("AFTER growth", crate::theme::AFTER)
            } else {
                ("BEFORE growth  (aligned to after)", crate::theme::BEFORE)
            };
            let r = pill(rect.left_top() + vec2(12.0, 12.0), Align2::LEFT_TOP, t.to_string(), FontId::proportional(15.0), c);
            painter.rect_filled(Rect::from_min_size(r.min + vec2(0.0, 6.0), vec2(3.0, r.height() - 12.0)), 1.5, c);
        }
        // the GNR being drawn ("Add GNR"), with its length
        if self.draw_mode {
            if let Some((a, b)) = self.draw_line {
                let (pa, pb) = (to_screen(a), to_screen(b));
                let col = crate::theme::GNR_EDIT;
                painter.line_segment([pa, pb], Stroke::new(4.5_f32, Color32::from_white_alpha(170)));
                painter.line_segment([pa, pb], Stroke::new(2.2_f32, col));
                for e in [pa, pb] {
                    painter.circle_filled(e, 4.0, col);
                    painter.circle_stroke(e, 4.0, Stroke::new(1.5_f32, Color32::from_white_alpha(200)));
                }
                let t = match self.um_per_px {
                    Some(u) => format!("{:.1} \u{b5}m", (b - a).length() * u),
                    None => format!("{:.0} px", (b - a).length()),
                };
                let g = painter.layout_no_wrap(t, FontId::monospace(12.5), Color32::WHITE);
                let r = Rect::from_center_size(pb + vec2(0.0, -20.0), g.size() + vec2(14.0, 8.0));
                painter.rect_filled(r, 6.0, Color32::from_black_alpha(170));
                painter.galley(r.min + vec2(7.0, 4.0), g, Color32::WHITE);
            }
            let msg = "Add GNR: drag from one end of the GNR to the other   \u{b7}   Esc = cancel";
            let g = painter.layout_no_wrap(msg.to_string(), FontId::proportional(14.0), Color32::WHITE);
            let r = Rect::from_center_size(pos2(rect.center().x, rect.top() + 70.0), g.size() + vec2(22.0, 12.0));
            painter.rect_filled(r, 8.0, crate::theme::GNR_EDIT.gamma_multiply(0.85));
            painter.galley(r.min + vec2(11.0, 6.0), g, Color32::WHITE);
        }
        if let Some(m) = resp.hover_pos() {
            let p = center + (m - rect.center()) / zoom;
            let s = match (self.nearest_marker(p), self.um_per_px) {
                (Some((l, dx, dy)), _) => format!("near {l}  {dx:+.1} / {dy:+.1} \u{b5}m"),
                (None, Some(u)) => format!("{:.1}, {:.1} \u{b5}m", p.x * u, p.y * u),
                _ => format!("{:.0}, {:.0} px", p.x, p.y),
            };
            pill(rect.left_bottom() + vec2(12.0, -12.0), Align2::LEFT_BOTTOM, s, FontId::monospace(12.0), Color32::from_gray(220));
        }
        let zr = pill(
            rect.right_bottom() + vec2(-12.0, -12.0),
            Align2::RIGHT_BOTTOM,
            format!("{:.0} %", zoom * 100.0),
            FontId::monospace(12.0),
            Color32::from_gray(220),
        );
        // mini-map of the whole chip once zoomed in: where the view is; click or drag on it to go there
        if zoom > fit_zoom * 1.5 && rect.width() > 500.0 {
            if !self.mini.contains_key(&li) {
                let src = &self.layers[li];
                let lv = *src.levels.last().unwrap();
                if src.levels.len() > 1 && lv.w.max(lv.h) <= 2048 {
                    if let Some(mm) = &src.mmap {
                        let n = (lv.w * lv.h) as usize;
                        if lv.off + n <= mm.len() {
                            let img = ColorImage::from_gray([lv.w as usize, lv.h as usize], &mm[lv.off..lv.off + n]);
                            self.mini.insert(li, ctx.load_texture("mini", img, TextureOptions::LINEAR));
                        }
                    }
                }
            }
            if let Some(t) = self.mini.get(&li) {
                let box_ = 180.0;
                let f = (box_ / mw).min(box_ / mh);
                let size = vec2(mw * f, mh * f);
                let mr = Rect::from_min_size(pos2(rect.right() - 12.0 - size.x, zr.top() - 8.0 - size.y), size);
                painter.rect_filled(mr.expand(4.0), 6.0, Color32::from_black_alpha(165));
                painter.image(t.id(), mr, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
                let vr = Rect::from_min_max(mr.min + view_min * f, mr.min + view_max * f).intersect(mr.expand(1.0));
                painter.rect_stroke(vr.expand(1.0), 0.0, Stroke::new(3.0_f32, Color32::from_black_alpha(140)));
                painter.rect_stroke(vr, 0.0, Stroke::new(1.5_f32, crate::theme::MARK));
                let mresp = ui.interact(mr.expand(4.0), ui.id().with("minimap"), Sense::click_and_drag()).on_hover_cursor(CursorIcon::Crosshair);
                if mresp.is_pointer_button_down_on() || mresp.clicked() || mresp.dragged() {
                    if let Some(pp) = mresp.interact_pointer_pos() {
                        self.center = ((pp - mr.min) / f).clamp(Vec2::ZERO, vec2(mw, mh));
                        self.fly_center = None;
                        self.anchor = None;
                        ui.ctx().request_repaint();
                    }
                }
            }
        }
        if let Some(u) = self.um_per_px {
            let target = 140.0 / zoom * u; // um for ~140 screen px
            let mag = 10f32.powf(target.log10().floor());
            let nice = [1.0, 2.0, 5.0, 10.0].iter().map(|f| f * mag).filter(|v| *v <= target * 1.2).last().unwrap_or(mag);
            let px = nice / u * zoom;
            let label = if nice >= 1000.0 { format!("{} mm", nice / 1000.0) } else { format!("{nice} \u{b5}m") };
            let box_r = Rect::from_min_max(pos2(rect.right() - px - 34.0, rect.top() + 12.0), pos2(rect.right() - 12.0, rect.top() + 48.0));
            painter.rect_filled(box_r, 7.0, Color32::from_black_alpha(165));
            let y = box_r.top() + 12.0;
            let x1 = box_r.right() - 11.0;
            painter.line_segment([pos2(x1 - px, y), pos2(x1, y)], Stroke::new(3.0_f32, Color32::WHITE));
            for x in [x1 - px, x1] {
                painter.line_segment([pos2(x, y - 4.0), pos2(x, y + 4.0)], Stroke::new(1.5_f32, Color32::WHITE));
            }
            painter.text(pos2(x1 - px / 2.0, y + 7.0), Align2::CENTER_TOP, label, FontId::proportional(12.0), Color32::WHITE);
        }
    }
}
