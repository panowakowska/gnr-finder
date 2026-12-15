#![cfg_attr(all(not(debug_assertions), windows), windows_subsystem = "windows")]
mod theme;
mod viewer;
use eframe::egui::{self, *};
use std::collections::VecDeque;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const IMG_EXT: [&str; 6] = ["tif", "tiff", "png", "jpg", "jpeg", "bmp"];
const GREEN: Color32 = theme::OK;
const ORANGE: Color32 = theme::WARN;
const BLUE: Color32 = theme::BEFORE;
const QUALITY: [(&str, f32); 3] = [("Overview", 0.25), ("Medium", 0.5), ("Full resolution", 1.0)];

// ------------------------------------------------------------------ settings
#[derive(Clone)]
struct Cfg {
    python: String,
    script: String,
    before: String,
    after: String,
    /// results folder of the current pair of maps: chosen automatically (resolve_out), one per chip
    out: String,
    /// where new results folders are made (result_<chip>); earlier results folders are also found elsewhere
    results_root: String,
    template: String,
    scale_idx: usize,
    rows: u32, // used when the picture count is not a square number
    cols: u32,
    step: f32,
    fov: f32, // 0 = from the SEM metadata
    guided: usize,
    seam: f32,
    thr: f32,
    flatfield: bool,
    /// even brightness + contrast over the map (even_brightness.py); on by default since 3 Dec 2026
    even: bool,
    no_crop: bool,
    // detection
    min_len: f32,
    sens: f32,
    line_w: f32,
    max_persist: f32,
    min_sig: f32,
    max_sig: f32,
    // layout
    left_open: bool,
    right_open: bool,
    keep_unchecked: bool, // the search also keeps lines where the before map has no picture (hidden by "Checked only")
    auto_next: bool,      // G / X / U go on to the next line
    crop_h: f32,          // height of the crop picture of the selected line (divider above the list); 0 = hidden
    shared: String,       // shared learning folder (training sets + model of all users); empty = this computer only
    auto_train: bool,     // retrain automatically after AUTO_TRAIN_EVERY new reviews
}
const AUTO_TRAIN_EVERY: usize = 30;
/// A file next to the program that pre-sets the shared learning folder for a group (distribution).
fn shared_default() -> String {
    std::env::current_exe()
        .ok()
        .and_then(|e| std::fs::read_to_string(e.with_file_name("shared_folder.txt")).ok())
        .and_then(|t| t.lines().map(|l| l.trim().trim_start_matches('\u{feff}').trim()).find(|l| !l.is_empty() && !l.starts_with('#')).map(|l| l.to_string()))
        .unwrap_or_default()
}
/// Python bundled with the program (distribution: python\python.exe next to the program), if there is one.
fn bundled_python() -> Option<String> {
    let exe = std::env::current_exe().ok()?;
    let p = exe.parent()?.join("python").join("python.exe");
    p.is_file().then(|| p.to_string_lossy().to_string())
}

fn find_upwards(name: &str) -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    exe.ancestors().skip(1).map(|d| d.join(name)).find(|p| p.is_file())
}
fn script_is_current(p: &str) -> bool {
    std::fs::read_to_string(p).map_or(false, |t| t.contains("write_map_info") && t.contains("step_y_um"))
}
fn compare_script(cfg: &Cfg) -> PathBuf {
    Path::new(&cfg.script).with_file_name("gnr_compare.py")
}
/// A real python.exe: the configured one, else one on PATH (skipping the Microsoft Store stub), else a standard install.
fn detect_python(configured: &str) -> Option<String> {
    if Path::new(configured).is_file() {
        return Some(configured.into());
    }
    let path = std::env::var("PATH").unwrap_or_default();
    for d in std::env::split_paths(&path) {
        if d.to_string_lossy().contains("WindowsApps") {
            continue;
        }
        let p = d.join("python.exe");
        if p.is_file() {
            return Some(p.to_string_lossy().into());
        }
    }
    let local = std::env::var("LOCALAPPDATA").unwrap_or_default();
    for base in [format!(r"{local}\Python\bin"), format!(r"{local}\Programs\Python")] {
        let direct = Path::new(&base).join("python.exe");
        if direct.is_file() {
            return Some(direct.to_string_lossy().into());
        }
        if let Ok(rd) = std::fs::read_dir(&base) {
            let mut v: Vec<PathBuf> = rd.flatten().map(|e| e.path().join("python.exe")).filter(|p| p.is_file()).collect();
            v.sort();
            if let Some(p) = v.pop() {
                return Some(p.to_string_lossy().into());
            }
        }
    }
    None
}

impl Default for Cfg {
    fn default() -> Self {
        let script = find_upwards("stitch_sem.py");
        let base = script
            .as_ref()
            .and_then(|s| s.parent()?.parent().map(|p| p.to_path_buf()))
            .unwrap_or_else(|| PathBuf::from(r"C:\Users\nopa\Desktop\SEM stitch script"));
        let b = |n: &str| base.join(n).to_string_lossy().to_string();
        let py_default = std::env::var("LOCALAPPDATA").map(|l| format!(r"{l}\Python\bin\python.exe")).unwrap_or_default();
        Self {
            python: bundled_python().or_else(|| detect_python(&py_default)).unwrap_or(py_default),
            script: script.map(|p| p.to_string_lossy().to_string()).unwrap_or_else(|| b("stitch_sem.py")),
            before: String::new(),
            after: String::new(),
            // distributed copy (Python bundled): results in Documents, marker template next to the program
            out: String::new(),
            results_root: default_results_root(&base),
            template: {
                let t = std::env::current_exe().ok().map(|e| e.with_file_name("marker_template.png"));
                match t {
                    Some(t) if t.is_file() => t.to_string_lossy().to_string(),
                    _ => b("marker_template.png"),
                }
            },
            scale_idx: 0,
            rows: 39, // default map: 26 columns x 39 rows (rows 133 um apart)
            cols: 26,
            step: 200.0,
            fov: 0.0,
            guided: 1,
            seam: 2.0,
            thr: 0.35,
            flatfield: false,
            even: true,
            no_crop: false,
            min_len: 8.0,
            sens: 4.5,
            line_w: 0.25,
            max_persist: 0.16,
            min_sig: 6.0,
            max_sig: 60.0,
            left_open: true,
            right_open: true,
            keep_unchecked: false,
            auto_next: true,
            crop_h: 200.0,
            shared: shared_default(),
            auto_train: true,
        }
    }
}
fn settings_file() -> PathBuf {
    std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join("sem_gui_settings.txt"))).unwrap_or("sem_gui_settings.txt".into())
}
impl Cfg {
    fn load() -> Self {
        let mut c = Cfg::default();
        let mut root_saved = false;
        if let Ok(t) = std::fs::read_to_string(settings_file()) {
            root_saved = t.lines().any(|l| l.starts_with("results_root=") && l.len() > "results_root=".len());
            for l in t.lines() {
                let Some((k, v)) = l.split_once('=') else { continue };
                let v = v.trim();
                let f = |d: f32| v.parse().unwrap_or(d);
                match k {
                    "python" => c.python = v.into(),
                    "script" => c.script = v.into(),
                    "before" => c.before = v.into(),
                    "after" => c.after = v.into(),
                    "out" => c.out = v.into(),
                    "results_root" => c.results_root = v.into(),
                    "template" => c.template = v.into(),
                    "scale_idx" => c.scale_idx = v.parse().unwrap_or(0).min(2),
                    "rows2" => c.rows = v.parse().unwrap_or(c.rows), // "rows" (26 x 26 era) is ignored
                    "cols2" => c.cols = v.parse().unwrap_or(c.cols),
                    "step" => c.step = f(c.step),
                    "fov_override" => c.fov = f(0.0),
                    "guided2" => c.guided = v.parse().unwrap_or(1).min(1),
                    "seam" => c.seam = f(c.seam),
                    "marker_thr" => c.thr = f(c.thr),
                    "flatfield" => c.flatfield = v == "1",
                    "even_brightness" => c.even = v == "1",
                    "no_crop" => c.no_crop = v == "1",
                    "min_len3" => c.min_len = f(c.min_len),
                    "sens2" => c.sens = f(c.sens),
                    "line_w2" => c.line_w = f(c.line_w),
                    "max_persist3" => c.max_persist = f(c.max_persist),
                    "min_sig3" => c.min_sig = f(c.min_sig),
                    "max_sig2" => c.max_sig = f(c.max_sig),
                    "left_open" => c.left_open = v != "0",
                    "right_open" => c.right_open = v != "0",
                    "keep_unchecked" => c.keep_unchecked = v == "1",
                    "auto_next" => c.auto_next = v != "0",
                    "crop_h" => c.crop_h = f(c.crop_h).clamp(0.0, 900.0),
                    "shared" => c.shared = v.into(),
                    "auto_train" => c.auto_train = v != "0",
                    _ => {}
                }
            }
        }
        if !script_is_current(&c.script) {
            if let Some(p) = find_upwards("stitch_sem.py").filter(|p| script_is_current(&p.to_string_lossy())) {
                c.script = p.to_string_lossy().into();
            }
        }
        // the Python bundled with a distributed GNR Finder always wins (colleagues need no own Python)
        if let Some(p) = bundled_python() {
            c.python = p;
        } else if !Path::new(&c.python).is_file() {
            if let Some(p) = detect_python(&c.python) {
                c.python = p;
            }
        }
        // settings of before Dec 2026 had only "out" (chosen by hand, e.g. ...\result_ch88): new results folders go
        // next to it, as before
        if !root_saved && !c.out.trim().is_empty() {
            let out = Path::new(c.out.trim());
            if ["GNR Finder results", "comparison"].iter().any(|n| folder_name(&c.out).eq_ignore_ascii_case(n)) {
                // the old default results folder: new results folders go inside it (its own results are still found)
                c.results_root = out.to_string_lossy().into();
            } else if let Some(p) = out.parent().filter(|p| !p.as_os_str().is_empty() && p.is_dir()) {
                c.results_root = p.to_string_lossy().into();
            }
        }
        c.resolve_out();
        // marker template next to the scripts (distribution) if the configured one is missing
        if !Path::new(&c.template).is_file() {
            let t = Path::new(&c.script).with_file_name("marker_template.png");
            if t.is_file() {
                c.template = t.to_string_lossy().into();
            }
        }
        c
    }
    fn save(&self) {
        let b = |x: bool| if x { "1" } else { "0" };
        let t = format!(
            "python={}\nscript={}\nbefore={}\nafter={}\nout={}\nresults_root={}\ntemplate={}\nscale_idx={}\nrows2={}\ncols2={}\nstep={}\nfov_override={}\nguided2={}\nseam={}\nmarker_thr={}\nflatfield={}\nno_crop={}\nmin_len3={}\nsens2={}\nline_w2={}\nmax_persist3={}\nmin_sig3={}\nmax_sig2={}\nleft_open={}\nright_open={}\nkeep_unchecked={}\nauto_next={}\ncrop_h={}\nshared={}\nauto_train={}\neven_brightness={}\n",
            self.python, self.script, self.before, self.after, self.out, self.results_root, self.template, self.scale_idx, self.rows, self.cols, self.step,
            self.fov, self.guided, self.seam, self.thr, b(self.flatfield), b(self.no_crop), self.min_len, self.sens, self.line_w, self.max_persist, self.min_sig, self.max_sig,
            b(self.left_open),
            b(self.right_open),
            b(self.keep_unchecked),
            b(self.auto_next),
            self.crop_h,
            self.shared,
            b(self.auto_train),
            b(self.even)
        );
        let _ = std::fs::write(settings_file(), t);
    }
    fn scale(&self) -> f32 {
        QUALITY[self.scale_idx].1
    }
    fn folder(&self, m: MapId) -> &str {
        match m {
            MapId::Before => &self.before,
            MapId::After => &self.after,
        }
    }
    /// Where the stitched map of a picture folder is kept: next to its pictures (<folder>\\_gnr_finder_map), so
    /// a map is stitched only once and reused by every later comparison. Results folder if that is read-only.
    fn map_out(&self, m: MapId) -> PathBuf {
        map_dir(self.folder(m), &self.out, m)
    }
    fn cmp_out(&self) -> PathBuf {
        Path::new(&self.out).join("compare")
    }
    /// Choose the results folder for the current before / after maps, so that results of one chip never end up in
    /// the folder of another (10 Dec 2026: a Ch86 search replaced the Ch84 candidates, the Ch84 decisions stayed):
    /// 1. an existing results folder that belongs to these two maps (compare\maps.json / compare_info.json), also the
    ///    ones made by hand before (result_ch84, result_even_brightness, ...): the latest one if there are several;
    /// 2. else a new folder <results root>\result_<chip>, with " (2)", " (3)" ... if that name is taken by other maps.
    /// Returns what happened, for the status line.
    fn resolve_out(&mut self) -> Option<String> {
        if self.before.trim().is_empty() && self.after.trim().is_empty() {
            return None;
        }
        let old = self.out.clone();
        let both = !self.before.trim().is_empty() && !self.after.trim().is_empty();
        if both {
            let mut found: Vec<(std::time::SystemTime, PathBuf)> = self
                .results_search_dirs()
                .into_iter()
                .filter(|d| self.belongs_here(d) == Some(true))
                .map(|d| (results_mtime(&d), d))
                .collect();
            // the folder in use stays (also when a copy of it exists elsewhere), else the latest one
            if found.iter().any(|(_, d)| same_folder(&d.to_string_lossy(), &old)) {
                return None;
            }
            found.sort();
            if let Some((_, d)) = found.pop() {
                self.out = d.to_string_lossy().into();
                return (!same_folder(&old, &self.out)).then(|| format!("Earlier results of these maps opened: {}", self.out));
            }
        }
        let name = results_name(&self.before, &self.after);
        let root = Path::new(self.results_root.trim());
        for n in 1..1000 {
            let d = root.join(if n == 1 { name.clone() } else { format!("{name} ({n})") });
            let free = !d.exists() || dir_is_empty(&d) || (both && self.belongs_here(&d) == Some(true));
            // one map only (no comparison yet): any folder of that name made for the same picture folder
            let free = free || (!both && self.belongs_here(&d).is_none() && !d.join("compare").exists());
            if free {
                self.out = d.to_string_lossy().into();
                return (!same_folder(&old, &self.out)).then(|| format!("Results of these maps go to {}", self.out));
            }
        }
        None
    }
    /// Some(true) if results folder d holds the comparison of the current before / after maps, Some(false) if of other
    /// maps (or of unknown maps: results without a record), None if it has no comparison.
    fn belongs_here(&self, d: &Path) -> Option<bool> {
        let c = d.join("compare");
        match recorded_maps(&c) {
            Some((b, a)) => Some(
                same_map(&b, &map_dir(&self.before, &d.to_string_lossy(), MapId::Before))
                    && same_map(&a, &map_dir(&self.after, &d.to_string_lossy(), MapId::After)),
            ),
            None if c.join("candidates.csv").exists() || c.join("review.csv").exists() || c.join("alignment.csv").exists() => Some(false),
            None => None,
        }
    }
    /// Folders that may be results folders: in the results root, next to the program folder (laptop: result_ch84 ...
    /// in "SEM stitch script"), next to the last used results folder, and that folder itself.
    fn results_search_dirs(&self) -> Vec<PathBuf> {
        let mut parents: Vec<PathBuf> = vec![PathBuf::from(self.results_root.trim())];
        if let Some(b) = Path::new(&self.script).parent().and_then(|p| p.parent()) {
            parents.push(b.to_path_buf());
        }
        if let Some(p) = Path::new(self.out.trim()).parent() {
            parents.push(p.to_path_buf());
        }
        let mut v: Vec<PathBuf> = vec![];
        if !self.out.trim().is_empty() {
            v.push(PathBuf::from(self.out.trim()));
        }
        for p in parents.iter().filter(|p| !p.as_os_str().is_empty()) {
            if let Ok(rd) = std::fs::read_dir(p) {
                v.extend(rd.flatten().map(|e| e.path()).filter(|d| d.join("compare").is_dir()));
            }
        }
        let mut seen = std::collections::HashSet::new();
        v.retain(|d| d.join("compare").is_dir() && seen.insert(d.to_string_lossy().to_lowercase()));
        v
    }
    /// Record in the results folder which maps it belongs to (before anything is written there), so that it is found
    /// again and never taken for other maps. gnr_compare.py writes the same file and refuses a folder of other maps.
    fn stamp_out(&self) {
        if self.before.trim().is_empty() || self.after.trim().is_empty() {
            return;
        }
        let c = self.cmp_out();
        if recorded_maps(&c).is_some() {
            return;
        }
        let _ = std::fs::create_dir_all(&c);
        let j = serde_json::json!({
            "before": self.map_out(MapId::Before).to_string_lossy(),
            "after": self.map_out(MapId::After).to_string_lossy(),
        });
        let _ = std::fs::write(c.join(MAPS_FILE), serde_json::to_string_pretty(&j).unwrap_or_default());
    }
    fn stitch_args(&self, m: MapId, info: &MapInfo, extra: &[String]) -> Vec<String> {
        let (rows, cols) = info.grid(self);
        let mut a: Vec<String> = vec!["-u".into(), self.script.clone()];
        let mut p = |k: &str, v: String| {
            a.push(k.into());
            a.push(v);
        };
        p("--folder", self.folder(m).into());
        p("--out", self.map_out(m).to_string_lossy().into());
        p("--rows", rows.to_string());
        p("--cols", cols.to_string());
        p("--step-um", self.step.to_string());
        p("--template", self.template.clone());
        p("--scale", self.scale().to_string());
        p("--seam-um", self.seam.to_string());
        p("--marker-thr", self.thr.to_string());
        p("--guided-thr", self.thr.to_string());
        p("--guided", ["off", "all"][self.guided.min(1)].into());
        if self.fov > 0.0 {
            p("--fov-um", self.fov.to_string());
        }
        if self.even {
            a.push("--even-brightness".into());
        } else if self.flatfield {
            a.push("--flatfield".into());
        }
        if self.no_crop {
            a.push("--no-crop".into());
        }
        a.extend(extra.iter().cloned());
        a
    }
    fn compare_args(&self, extra: &[&str]) -> Vec<String> {
        let mut a: Vec<String> = vec!["-u".into(), compare_script(self).to_string_lossy().into()];
        for (k, v) in [
            ("--before", self.map_out(MapId::Before).to_string_lossy().to_string()),
            ("--after", self.map_out(MapId::After).to_string_lossy().to_string()),
            ("--out", self.cmp_out().to_string_lossy().to_string()),
            ("--min-total-um", self.min_len.to_string()),
            ("--min-sigma", self.min_sig.to_string()),
            ("--max-sigma", self.max_sig.to_string()),
            ("--threshold", self.sens.to_string()),
            ("--line-width-um", self.line_w.to_string()),
            ("--max-persistence", self.max_persist.to_string()),
            ("--crops", "0".into()), // crop pictures are not shown any more: none written (faster search)
        ] {
            a.push(k.into());
            a.push(v);
        }
        if self.keep_unchecked {
            a.push("--keep-unchecked".into());
        }
        a.extend(extra.iter().map(|s| s.to_string()));
        a
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum MapId {
    Before,
    After,
}
impl MapId {
    fn dir(self) -> &'static str {
        match self {
            MapId::Before => "before",
            MapId::After => "after",
        }
    }
    fn name(self) -> &'static str {
        match self {
            MapId::Before => "before",
            MapId::After => "after",
        }
    }
}

// ------------------------------------------------------------------ helpers
const MAP_DIR: &str = "_gnr_finder_map";
/// in <results>\compare: the before / after map folders this comparison belongs to
const MAPS_FILE: &str = "maps.json";
fn default_results_root(base: &Path) -> String {
    // distributed copy (Python bundled): results in Documents; else next to the program folder, as result_ch84 etc.
    if bundled_python().is_some() {
        if let Ok(h) = std::env::var("USERPROFILE") {
            return Path::new(&h).join("Documents").join("GNR Finder results").to_string_lossy().into();
        }
    }
    base.to_string_lossy().into()
}
/// (before, after) map folders recorded in a compare folder: maps.json, else compare_info.json (older results).
fn recorded_maps(c: &Path) -> Option<(String, String)> {
    [MAPS_FILE, "compare_info.json"].iter().find_map(|n| {
        let j = json(&c.join(n))?;
        Some((j["before"].as_str().unwrap_or("").to_string(), j["after"].as_str().unwrap_or("").to_string()))
    })
}
/// Picture-folder name of a map folder (<pictures>\_gnr_finder_map -> <pictures>), lower case.
fn map_name(p: &str) -> String {
    let p = Path::new(p.trim_end_matches(['\\', '/']));
    let p = if p.file_name().map_or(false, |n| n.to_string_lossy().eq_ignore_ascii_case(MAP_DIR)) { p.parent().unwrap_or(p) } else { p };
    p.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default()
}
/// A recorded map folder is the current one: the same folder; or, if the recorded one does not exist any more (folders
/// moved, other drive letter), the same picture-folder name. Same rule as same_map() in gnr_compare.py.
fn same_map(recorded: &str, current: &Path) -> bool {
    let cur = current.to_string_lossy();
    if recorded.trim().is_empty() || cur.trim().is_empty() {
        return recorded.trim().is_empty() && cur.trim().is_empty();
    }
    same_folder(recorded, &cur) || (!Path::new(recorded).exists() && map_name(recorded) == map_name(&cur))
}
fn folder_name(p: &str) -> String {
    Path::new(p.trim().trim_end_matches(['\\', '/'])).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()
}
/// Name of a new results folder: result_<chip>, the chip being the common start of the two picture-folder names up to
/// a separator (Ch84_lineinteg8 + Ch84_after_li8 -> result_ch84). Without one: result_<before> vs <after>.
fn results_name(before: &str, after: &str) -> String {
    let (b, a) = (folder_name(before), folder_name(after));
    let name = if b.is_empty() || a.is_empty() {
        if b.is_empty() { a } else { b }
    } else {
        let (bc, ac): (Vec<char>, Vec<char>) = (b.chars().collect(), a.chars().collect());
        let mut n = bc.iter().zip(&ac).take_while(|(x, y)| x.to_lowercase().eq(y.to_lowercase())).count();
        // the common part must end where a word ends in both names (not "Ch8" of Ch84 / Ch86)
        let ends = |v: &Vec<char>, i: usize| i >= v.len() || !v[i].is_alphanumeric();
        while n > 0 && !(ends(&bc, n) && ends(&ac, n)) {
            n -= 1;
        }
        let chip: String = bc[..n].iter().collect::<String>().trim_end_matches(|c: char| !c.is_alphanumeric()).to_string();
        if chip.chars().count() >= 2 && chip.chars().any(|c| c.is_ascii_digit()) {
            chip.to_lowercase()
        } else {
            format!("{b} vs {a}")
        }
    };
    let clean: String = name.chars().map(|c| if "<>:\"/\\|?*".contains(c) || c.is_control() { '_' } else { c }).collect();
    format!("result_{}", clean.trim().trim_end_matches('.'))
}
fn dir_is_empty(d: &Path) -> bool {
    std::fs::read_dir(d).map_or(false, |mut r| r.next().is_none())
}
/// When a results folder was last worked on (decisions, else the search).
fn results_mtime(d: &Path) -> std::time::SystemTime {
    ["review.csv", "candidates.csv", MAPS_FILE, "compare_info.json"]
        .iter()
        .find_map(|n| std::fs::metadata(d.join("compare").join(n)).and_then(|m| m.modified()).ok())
        .unwrap_or(std::time::UNIX_EPOCH)
}
const STITCH_VERSION: u64 = 2;
fn map_dir(folder: &str, out: &str, m: MapId) -> PathBuf {
    let f = Path::new(folder.trim());
    if !folder.trim().is_empty() && f.is_dir() {
        let d = f.join(MAP_DIR);
        if d.is_dir() || std::fs::metadata(f).map_or(false, |md| !md.permissions().readonly()) {
            return d;
        }
    }
    Path::new(out).join(m.dir())
}
fn order_key(stem: &str) -> (String, u32) {
    let s = stem.trim_end();
    if s.ends_with(')') {
        if let Some(i) = s.rfind('(') {
            if let Ok(n) = s[i + 1..s.len() - 1].parse::<u32>() {
                let base = s[..i].trim_end();
                if !base.is_empty() {
                    return (base.to_lowercase(), n + 1);
                }
            }
        }
    }
    let digits = s.len() - s.trim_end_matches(|c: char| c.is_ascii_digit()).len();
    if digits > 0 {
        let head = &s[..s.len() - digits];
        let t = head.trim_end_matches([' ', '_', '-']);
        if t.len() < head.len() && !t.is_empty() {
            return (t.to_lowercase(), s[s.len() - digits..].parse::<u32>().unwrap_or(0) + 1);
        }
    }
    (s.to_lowercase(), 0)
}
fn list_images(folder: &str) -> Vec<PathBuf> {
    if folder.trim().is_empty() {
        return vec![];
    }
    let mut v: Vec<PathBuf> = std::fs::read_dir(folder)
        .map(|d| {
            d.flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().map_or(false, |e| IMG_EXT.contains(&e.to_string_lossy().to_lowercase().as_str())))
                .collect()
        })
        .unwrap_or_default();
    v.sort_by_key(|p| order_key(&p.file_stem().unwrap_or_default().to_string_lossy()));
    v
}
/// Values written by FEI / Thermo Fisher SEMs into their TIFF files: `keys` = (section, key), e.g. ("[Stage]", "StageX").
fn fei_values(p: &Path, keys: &[(&str, &str)]) -> Vec<Option<f64>> {
    let mut out = vec![None; keys.len()];
    let Ok(f) = std::fs::File::open(p) else { return out };
    let Ok(mut d) = tiff::decoder::Decoder::new(std::io::BufReader::new(f)) else { return out };
    for tag in [34682u16, 34680] {
        if let Ok(s) = d.get_tag_ascii_string(tiff::tags::Tag::Unknown(tag)) {
            let mut sec = "";
            for l in s.lines() {
                let l = l.trim();
                if l.starts_with('[') {
                    sec = l;
                } else if let Some((k, v)) = l.split_once('=') {
                    for (n, (ks, kk)) in keys.iter().enumerate() {
                        if out[n].is_none() && (sec == *ks || (*ks == "[Scan]" && sec == "[EScan]")) && k.trim() == *kk {
                            out[n] = v.trim().parse::<f64>().ok();
                        }
                    }
                }
            }
            if out.iter().all(|v| v.is_some()) {
                break;
            }
        }
    }
    out
}
/// Pixel size (um) written by FEI / Thermo Fisher SEMs into their TIFF files.
fn fei_pixel_um(p: &Path) -> Option<f32> {
    fei_values(p, &[("[Scan]", "PixelWidth")])[0].map(|v| (v * 1e6) as f32)
}
/// Stage position (um) of a picture, from the SEM metadata.
fn fei_stage_um(p: &Path) -> Option<(f64, f64)> {
    match fei_values(p, &[("[Stage]", "StageX"), ("[Stage]", "StageY")])[..] {
        [Some(x), Some(y)] => Some((x * 1e6, y * 1e6)),
        _ => None,
    }
}
/// Picture grid (rows, columns) from the stage positions the SEM wrote into the files: the first pictures give the
/// step along a row and the number of columns, the last picture the number of rows. Works with any grid
/// (26 x 26, 26 columns x 39 rows ...), also when some pictures are missing.
fn grid_from_stage(l: &[PathBuf]) -> Option<(u32, u32)> {
    if l.len() < 4 {
        return None;
    }
    let pos: Vec<(f64, f64)> = l.iter().take(90).filter_map(|p| fei_stage_um(p)).collect();
    let last = fei_stage_um(l.last()?)?;
    if pos.len() < 4 {
        return None;
    }
    let med = |mut v: Vec<f64>| -> Option<f64> {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (!v.is_empty()).then(|| v[v.len() / 2])
    };
    // neighbours in a row: same y (within 5 um), x apart by a step
    let sx = med(pos.windows(2).filter(|w| (w[1].1 - w[0].1).abs() < 5.0).map(|w| (w[1].0 - w[0].0).abs()).filter(|d| *d > 5.0 && *d < 1000.0).collect())?;
    // row changes: y jumps
    let sy = med(pos.windows(2).map(|w| (w[1].1 - w[0].1).abs()).filter(|d| *d > 5.0 && *d < 1000.0).collect())?;
    let x0 = pos.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
    let x1 = pos.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
    let cols = ((x1 - x0) / sx).round() as u32 + 1;
    let y_first = pos[0].1;
    // The stage coordinates must run on through the whole map. If the SEM's stage origin changed during the
    // scan (Ch87 before: rows 19 and 33 start somewhere else), the last picture lies outside the columns of the
    // first rows or on the wrong side of the first row: then the stage cannot give the grid, and the
    // number of pictures (Advanced: rows x columns) is used instead.
    let row_dir = pos.windows(2).map(|w| w[1].1 - w[0].1).find(|d| d.abs() > 5.0 && d.abs() < 1000.0).unwrap_or(0.0);
    let in_columns = last.0 > x0 - sx / 2.0 && last.0 < x1 + sx / 2.0;
    let right_side = row_dir == 0.0 || (last.1 - y_first) * row_dir >= -sy / 2.0;
    if !in_columns || !right_side {
        return None;
    }
    let rows = ((last.1 - y_first).abs() / sy).round() as u32 + 1;
    (cols >= 2 && rows >= 1 && cols <= 200 && rows <= 200).then_some((rows, cols))
}
/// File names of the pictures 1 .. n that are not in the folder ("name" = picture 1, "name-1" = picture 2, ...).
fn missing_pictures(l: &[PathBuf], n: usize) -> Vec<String> {
    let stems: Vec<String> = l.iter().map(|p| p.file_stem().unwrap_or_default().to_string_lossy().to_string()).collect();
    let keys: Vec<(String, u32)> = stems.iter().map(|s| order_key(s)).collect();
    let Some(base) = keys.iter().map(|k| &k.0).max_by_key(|b| keys.iter().filter(|k| &k.0 == *b).count()).cloned() else {
        return vec![];
    };
    let have: std::collections::HashSet<u32> = keys.iter().filter(|k| k.0 == base).map(|k| k.1).collect();
    // spelling of the names: stem and separator of a numbered file ("ch84" + "-")
    let (stem, sep) = stems
        .iter()
        .find_map(|s| {
            let t = s.trim_end_matches(|c: char| c.is_ascii_digit());
            let h = t.trim_end_matches([' ', '_', '-']);
            (t.len() < s.len() && h.len() < t.len() && !h.is_empty()).then(|| (h.to_string(), t[h.len()..].to_string()))
        })
        .unwrap_or((base.clone(), "-".into()));
    let ext = l[0].extension().map(|e| format!(".{}", e.to_string_lossy())).unwrap_or_default();
    // order_key: "name" -> 0, "name-k" -> k + 1
    (0..n as u32)
        .filter(|k| !have.contains(&if *k == 0 { 0 } else { k + 1 }))
        .map(|k| if k == 0 { format!("{stem}{ext}") } else { format!("{stem}{sep}{k}{ext}") })
        .collect()
}
/// "a, b, c ... (226 missing)" for messages.
fn short_list(v: &[String], max: usize) -> String {
    let head = v.iter().take(max).cloned().collect::<Vec<_>>().join(", ");
    if v.len() > max {
        format!("{head} \u{2026} ({} missing)", v.len())
    } else {
        format!("{head} ({} missing)", v.len())
    }
}
fn open_path(p: &Path) {
    #[cfg(windows)]
    let _ = Command::new("explorer").arg(p).spawn();
    #[cfg(not(windows))]
    let _ = Command::new("xdg-open").arg(p).spawn();
}
fn load_gray_texture(ctx: &Context, p: &Path, name: &str, crop: Option<u32>) -> Option<TextureHandle> {
    let img = image::open(p).ok()?.to_luma8();
    let (w, h) = img.dimensions();
    let (cw, ch) = crop.map_or((w, h), |c| (c.min(w), c.min(h)));
    let sub = image::imageops::crop_imm(&img, 0, 0, cw, ch).to_image();
    let ci = ColorImage::from_gray([cw as usize, ch as usize], sub.as_raw());
    Some(ctx.load_texture(name, ci, TextureOptions::NEAREST))
}
/// Decodes the crop pictures of the selected line and its neighbours in the background, so going through the list
/// does not stall on reading / decoding PNG files.
#[allow(dead_code)]
struct CropLoader {
    cache: std::collections::HashMap<PathBuf, Option<ColorImage>>,
    pending: std::collections::HashSet<PathBuf>,
    tx: mpsc::Sender<(PathBuf, Option<ColorImage>)>,
    rx: Receiver<(PathBuf, Option<ColorImage>)>,
}
#[allow(dead_code)]
impl CropLoader {
    fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        Self { cache: Default::default(), pending: Default::default(), tx, rx }
    }
    fn clear(&mut self) {
        self.cache.clear();
    }
    fn poll(&mut self) {
        while let Ok((p, img)) = self.rx.try_recv() {
            self.pending.remove(&p);
            self.cache.insert(p, img);
        }
    }
    /// Start loading the pictures that are not there yet; keeps only these (and a few more) in memory.
    fn want(&mut self, ctx: &Context, paths: &[PathBuf]) {
        if self.cache.len() > 40 {
            self.cache.retain(|k, _| paths.contains(k));
        }
        for p in paths {
            if self.cache.contains_key(p) || self.pending.contains(p) {
                continue;
            }
            self.pending.insert(p.clone());
            let (tx, p, ctx) = (self.tx.clone(), p.clone(), ctx.clone());
            std::thread::spawn(move || {
                let img = image::open(&p).ok().map(|i| {
                    let i = i.to_rgba8();
                    ColorImage::from_rgba_unmultiplied([i.width() as usize, i.height() as usize], i.as_raw())
                });
                let _ = tx.send((p, img));
                ctx.request_repaint();
            });
        }
    }
    /// The picture if it is loaded: Some(None) = there is no such picture, None = still loading.
    fn get(&self, p: &Path) -> Option<Option<&ColorImage>> {
        self.cache.get(p).map(|o| o.as_ref())
    }
}

#[allow(dead_code)]
fn load_color_texture(ctx: &Context, p: &Path, name: &str) -> Option<TextureHandle> {
    let img = image::open(p).ok()?.to_rgba8();
    let (w, h) = img.dimensions();
    let ci = ColorImage::from_rgba_unmultiplied([w as usize, h as usize], img.as_raw());
    Some(ctx.load_texture(name, ci, TextureOptions::NEAREST))
}
fn progress_of(line: &str) -> Option<f32> {
    line.split_whitespace().rev().find_map(|tok| {
        let (a, b) = tok.split_once('/')?;
        let a: f32 = a.trim_matches(|c: char| !c.is_ascii_digit()).parse().ok()?;
        let b: f32 = b.trim_matches(|c: char| !c.is_ascii_digit()).parse().ok()?;
        (b > 0.0).then(|| (a / b).clamp(0.0, 1.0))
    })
}
/// Delete the large temporary working files (<name>.tif.raw, .lvlN.raw, .crop.raw) a stopped run leaves behind.
fn cleanup_raw(dir: &Path) -> (usize, u64) {
    let (mut n, mut bytes) = (0, 0);
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().to_lowercase();
            if name.ends_with(".raw") && name.contains(".tif.") {
                let sz = e.metadata().map_or(0, |m| m.len());
                if std::fs::remove_file(e.path()).is_ok() {
                    n += 1;
                    bytes += sz;
                }
            }
        }
    }
    (n, bytes)
}
/// "2026-11-26_1530" (UTC) for folder names.
fn date_stamp() -> String {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()) as i64;
    let (days, sec) = (t.div_euclid(86400), t.rem_euclid(86400));
    // civil date from days since 1970-01-01 (H. Hinnant)
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}_{:02}{:02}", sec / 3600, (sec % 3600) / 60)
}
fn json(p: &Path) -> Option<serde_json::Value> {
    serde_json::from_str(&std::fs::read_to_string(p).ok()?).ok()
}
fn same_folder(a: &str, b: &str) -> bool {
    let n = |s: &str| std::fs::canonicalize(s).map(|p| p.to_string_lossy().to_lowercase()).unwrap_or_else(|_| s.to_lowercase());
    n(a) == n(b)
}

// ------------------------------------------------------------------ map status
#[derive(Default, Clone)]
struct MapInfo {
    folder: String,
    n: usize,
    first: Option<PathBuf>,
    size: Option<[u32; 2]>,
    pix_um: Option<f32>,
    stitched_scale: Option<f32>, // Some if the output folder holds a stitching of THIS folder
    stage_grid: Option<(u32, u32)>, // (rows, cols) from the stage positions in the SEM files
    missing: Vec<String>,           // pictures of that grid that are not in the folder
}
impl MapInfo {
    fn read(folder: &str, out: &Path) -> Self {
        let l = list_images(folder);
        let first = l.first().cloned();
        let size = first.as_ref().and_then(|p| image::image_dimensions(p).ok()).map(|(w, h)| [w, h]);
        let pix_um = first.as_ref().and_then(|p| fei_pixel_um(p));
        let stitched_scale = json(&out.join("map_info.json")).and_then(|j| {
            let f = j["folder"].as_str()?;
            // maps of an older program version (wrong marker matching) are stitched again
            let current = j["stitch_version"].as_u64().unwrap_or(1) >= STITCH_VERSION;
            (current && same_folder(f, folder) && out.join("mosaic.tif").exists()).then(|| j["mosaic"]["scale"].as_f64().unwrap_or(0.0) as f32)
        });
        let stage_grid = grid_from_stage(&l);
        let mut s = Self { folder: folder.into(), n: l.len(), first, size, pix_um, stitched_scale, stage_grid, missing: vec![] };
        if !l.is_empty() {
            let (r, c) = s.grid_raw(None);
            if (r * c) as usize > s.n {
                s.missing = missing_pictures(&l, (r * c) as usize);
            }
        }
        s
    }
    /// Grid of the pictures: from the SEM stage positions; else a square number of pictures; else Advanced: rows x columns.
    fn grid_raw(&self, cfg: Option<&Cfg>) -> (u32, u32) {
        if let Some(g) = self.stage_grid {
            return g;
        }
        let r = (self.n as f64).sqrt().round() as u32;
        if r > 1 && (r * r) as usize == self.n {
            (r, r)
        } else {
            cfg.map_or((39, 26), |c| (c.rows, c.cols))
        }
    }
    fn grid(&self, cfg: &Cfg) -> (u32, u32) {
        self.grid_raw(Some(cfg))
    }
    /// Why the folder cannot be stitched (number of pictures does not fit the grid), for the status line.
    fn problem(&self, cfg: &Cfg, name: &str) -> String {
        let (r, c) = self.grid(cfg);
        let exp = (r * c) as usize;
        if self.n < exp && !self.missing.is_empty() {
            format!(
                "The {name} folder has {} of {exp} pictures ({c} columns \u{d7} {r} rows) - {}. Was the copy complete? \
                 Copy the missing pictures into the folder and try again.",
                self.n,
                short_list(&self.missing, 8)
            )
        } else {
            format!("The {name} folder has {} pictures, expected {c} columns \u{d7} {r} rows = {exp} - check the folder (Advanced: rows / columns).", self.n)
        }
    }
    fn ok(&self, cfg: &Cfg) -> bool {
        let (r, c) = self.grid(cfg);
        self.n > 0 && self.n == (r * c) as usize
    }
}

// ------------------------------------------------------------------ candidates
#[derive(Clone)]
struct Cand {
    id: usize,
    score: f32,
    after_sigma: f32,
    before_strength: Option<f32>,
    length_um: f32,
    angle: f32,
    pair_with: Option<usize>,
    cover: f32,
    picture: usize,
    marker: String,
    dx: f32,
    dy: f32,
    mx: f32,
    my: f32,
    chip: (f32, f32),
    status: i8,
    in_flake: bool,
    checked: bool,
    /// probability from the ML check (gnr_ml.py), None before the model is trained
    ml: Option<f32>,
    ml_unlikely: bool,
    /// ML probability without / with a confirmed GNR aligned nearby, and the 'unlikely' threshold (gnr_ml.py):
    /// G / X switch between the two at once, without training again
    ml_al: Option<(f32, f32, f32)>,
    /// a confirmed GNR lies within 20 um at a multiple of 30 deg (same rule as gnr_ml.py, gnr_aligned)
    aligned: bool,
    /// line corrected by hand (end marks dragged on the map): chip x, chip y (um), angle (deg), length (um)
    adj: Option<[f32; 4]>,
    /// ends fitted by the learned end rule (gnr_ml.py): same form as adj
    fit: Option<[f32; 4]>,
    /// added by hand ("Add GNR", gnr_manual.py): its number (shown as M1, M2 ...)
    manual: Option<u32>,
    /// measured at the corrected place by "Refresh" (gnr_manual.py): marker, offset x / y (um), the corrected line measured
    cor: Option<(String, f32, f32, String)>,
    /// changed here (a line added by hand was moved) and not measured again yet
    remeasure: bool,
}
/// The corrected line as gnr_manual.py writes it into cor_key (same rounding as review.csv).
fn adj_key(a: &[f32; 4]) -> String {
    format!("{:.2};{:.2};{:.1};{:.2}", a[0], a[1], a[2], a[3])
}
impl Cand {
    /// Centre (chip um), angle and length: the corrected line if there is one.
    fn line(&self) -> (f32, f32, f32, f32) {
        match self.adj.or(self.fit) {
            Some(a) => (a[0], a[1], a[2], a[3]),
            None => (self.chip.0, self.chip.1, self.angle, self.length_um),
        }
    }
    /// "M3" for a line added by hand, else its number
    fn label(&self) -> String {
        match self.manual {
            Some(n) => format!("M{n}"),
            None => format!("{}", self.id),
        }
    }
    /// changed by hand since it was last measured ("Refresh" measures it again)
    fn stale(&self) -> bool {
        self.remeasure
            || match (&self.adj, &self.cor) {
                (Some(a), Some(c)) => c.3 != adj_key(a),
                (Some(_), None) => true,
                _ => false,
            }
    }
    /// Nearest marker and offset (um) of the line as shown; true = estimated (changed, not measured again yet:
    /// the marker of the found line, offset moved by the correction)
    fn place(&self) -> (String, f32, f32, bool) {
        if let Some(a) = self.adj {
            if let Some(c) = &self.cor {
                if c.3 == adj_key(&a) {
                    return (c.0.clone(), c.1, c.2, false);
                }
            }
            return (self.marker.clone(), self.dx + a[0] - self.chip.0, self.dy + a[1] - self.chip.1, true);
        }
        let (lx, ly, _, _) = self.line();
        (self.marker.clone(), self.dx + lx - self.chip.0, self.dy + ly - self.chip.1, self.remeasure)
    }
}
fn load_candidates(dir: &Path) -> Vec<Cand> {
    let Ok(txt) = std::fs::read_to_string(dir.join("candidates.csv")) else { return vec![] };
    let mut lines = txt.lines();
    let Some(head) = lines.next() else { return vec![] };
    let h: Vec<&str> = head.split(',').collect();
    let ix = |n: &str| h.iter().position(|x| *x == n);
    let mut out = vec![];
    for l in lines {
        let f: Vec<&str> = l.split(',').collect();
        let g = |n: &str| ix(n).and_then(|i| f.get(i)).map(|s| s.trim()).unwrap_or("");
        let fl = |n: &str| g(n).parse::<f32>().unwrap_or(0.0);
        out.push(Cand {
            id: g("id").parse().unwrap_or(0),
            score: fl("score"),
            after_sigma: fl("after_sigma"),
            before_strength: g("before_strength").parse().ok(),
            length_um: fl("length_um"),
            angle: fl("angle_deg"),
            pair_with: g("pair_with").parse().ok(),
            cover: fl("before_coverage"),
            picture: g("after_picture").parse().unwrap_or(0),
            marker: g("near_marker").into(),
            dx: fl("dx_um"),
            dy: fl("dy_um"),
            mx: fl("mosaic_x"),
            my: fl("mosaic_y"),
            chip: (fl("chip_x_um"), fl("chip_y_um")),
            status: 0,
            in_flake: ix("in_flake").map_or(true, |_| g("in_flake") == "1"),
            checked: ix("checked").map_or(fl("before_coverage") >= 0.5, |_| g("checked") == "1"),
            ml: g("ml_prob").parse().ok(),
            ml_unlikely: g("ml_class") == "0",
            ml_al: match (g("ml_prob_alone").parse::<f32>(), g("ml_prob_aligned").parse::<f32>(), g("ml_thr").parse::<f32>()) {
                (Ok(a), Ok(b), Ok(t)) => Some((a, b, t)),
                _ => None,
            },
            aligned: g("ml_aligned") == "1",
            adj: None,
            fit: match (g("fit_dx_um").parse::<f32>(), g("fit_dy_um").parse::<f32>(), g("fit_angle_deg").parse::<f32>(), g("fit_length_um").parse::<f32>()) {
                (Ok(dx), Ok(dy), Ok(a), Ok(l)) if l > 0.5 => Some([fl("chip_x_um") + dx, fl("chip_y_um") + dy, a, l]),
                _ => None,
            },
            manual: g("manual").parse().ok(),
            cor: (!g("cor_key").is_empty()).then(|| (g("cor_marker").to_string(), fl("cor_dx_um"), fl("cor_dy_um"), g("cor_key").to_string())),
            remeasure: false,
        });
    }
    // review decisions survive a new search: matched by position on the chip
    let rev = read_review(dir);
    for c in &mut out {
        if let Some(r) = rev.iter().find(|r| review_matches(r.0, r.1, c)) {
            c.status = r.2;
            c.adj = r.4;
        }
    }
    realign(&mut out);
    out
}
/// Same rule as gnr_aligned in gnr_ml.py: another confirmed GNR within ALIGN_R_UM (centre to centre) at a multiple of
/// 30 deg (+- ALIGN_TOL_DEG). Updates the ML probability of every line whose state changed; returns the lines that
/// just became aligned.
const ALIGN_R_UM: f32 = 20.0;
const ALIGN_TOL_DEG: f32 = 3.0;
fn realign(cands: &mut [Cand]) -> Vec<usize> {
    // the line as gnr_ml.py measures it: corrected by hand, else as found (not the fitted ends)
    let geo = |c: &Cand| match c.adj {
        Some(a) => (a[0], a[1], a[2]),
        None => (c.chip.0, c.chip.1, c.angle),
    };
    let gnrs: Vec<(usize, (f32, f32, f32))> = cands.iter().enumerate().filter(|(_, c)| c.status == 1).map(|(i, c)| (i, geo(c))).collect();
    let mut newly = vec![];
    for i in 0..cands.len() {
        let Some((p0, p1, thr)) = cands[i].ml_al else { continue };
        let (x, y, a) = geo(&cands[i]);
        let on = gnrs.iter().any(|&(j, (gx, gy, ga))| {
            let d = ((gx - x).powi(2) + (gy - y).powi(2)).sqrt();
            let da = ((ga - a + 15.0).rem_euclid(30.0) - 15.0).abs();
            j != i && d > 0.5 && d < ALIGN_R_UM && da < ALIGN_TOL_DEG
        });
        let c = &mut cands[i];
        if on != c.aligned || c.ml.is_none() {
            if on && !c.aligned {
                newly.push(i);
            }
            c.aligned = on;
            let m = if on { p1 } else { p0 };
            c.ml = Some(m);
            c.ml_unlikely = m < thr;
        }
    }
    newly
}
/// (chip_x_um, chip_y_um, status, the whole csv line, corrected line) of every saved decision.
fn read_review(dir: &Path) -> Vec<(f32, f32, i8, String, Option<[f32; 4]>)> {
    let Ok(r) = std::fs::read_to_string(dir.join("review.csv")) else { return vec![] };
    r.lines()
        .skip(1)
        .filter_map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            Some((f.first()?.parse().ok()?, f.get(1)?.parse().ok()?, match *f.get(2)? {
                "GNR" => 1,
                "no" => -1,
                "unsure" => 2,
                _ => 0,
            }, l.to_string(), {
                let v: Vec<f32> = f.iter().skip(9).take(4).filter_map(|x| x.trim().parse().ok()).collect();
                (v.len() == 4).then(|| [v[0], v[1], v[2], v[3]])
            }))
        })
        .collect()
}
/// A saved decision belongs to a line if its position lies on that line (a new search may join or split
/// pieces, so the line centre can move along the line).
fn review_matches(x: f32, y: f32, c: &Cand) -> bool {
    let (dx, dy) = (x - c.chip.0, y - c.chip.1);
    if dx.abs() < 1.0 && dy.abs() < 1.0 {
        return true;
    }
    let a = c.angle.to_radians();
    let (ux, uy) = (a.cos(), a.sin());
    let along = (dx * ux + dy * uy).abs();
    let perp = (-dx * uy + dy * ux).abs();
    perp < 1.0 && along < 0.5 * c.length_um + 0.5
}
/// Removes the saved decisions that belong to line `c` (a line added by hand that is deleted or moved).
fn drop_review_of(dir: &Path, c: &Cand) {
    let Ok(r) = std::fs::read_to_string(dir.join("review.csv")) else { return };
    let mut lines = r.lines();
    let Some(head) = lines.next() else { return };
    let mut t = format!("{head}\n");
    for l in lines {
        let f: Vec<&str> = l.split(',').collect();
        let pos = (f.first().and_then(|x| x.parse::<f32>().ok()), f.get(1).and_then(|x| x.parse::<f32>().ok()));
        if let (Some(x), Some(y)) = pos {
            if review_matches(x, y, c) {
                continue;
            }
        }
        t += l;
        t.push('\n');
    }
    let _ = std::fs::write(dir.join("review.csv"), t);
}
const MANUAL_HEAD: &str = "uid,x0_px,y0_px,x1_px,y1_px,added,status_written";
/// manual_lines.csv (lines added by hand) without the line `skip`; the header first.
fn manual_lines(dir: &Path, skip: Option<u32>) -> Vec<String> {
    let txt = std::fs::read_to_string(dir.join("manual_lines.csv")).unwrap_or_default();
    let mut out = vec![MANUAL_HEAD.to_string()];
    for l in txt.lines().skip(1).filter(|l| !l.trim().is_empty()) {
        let uid = l.split(',').next().and_then(|u| u.trim().parse::<u32>().ok());
        if uid.is_some() && uid != skip {
            out.push(l.to_string());
        }
    }
    out
}
fn save_manual_lines(dir: &Path, lines: &[String]) -> bool {
    std::fs::write(dir.join("manual_lines.csv"), lines.join("\n") + "\n").is_ok()
}

fn save_review(dir: &Path, cands: &[Cand]) {
    let mut t = String::from("chip_x_um,chip_y_um,status,id,near_marker,dx_um,dy_um,length_um,after_picture,adj_x_um,adj_y_um,adj_angle_deg,adj_length_um\n");
    // decisions about lines that are not in the current list (other settings, earlier searches) are kept
    for r in read_review(dir) {
        if !cands.iter().any(|c| review_matches(r.0, r.1, c)) {
            t += &r.3;
            t.push('\n');
        }
    }
    // a line is saved when it was decided (G / X / U) or corrected by hand
    for c in cands.iter().filter(|c| c.status != 0 || c.adj.is_some()) {
        let adj = c.adj.map_or(",,,".to_string(), |a| format!("{:.2},{:.2},{:.1},{:.2}", a[0], a[1], a[2], a[3]));
        t += &format!(
            "{:.2},{:.2},{},{},{},{:.1},{:.1},{:.2},{},{}\n",
            c.chip.0,
            c.chip.1,
            match c.status {
                1 => "GNR",
                2 => "unsure",
                -1 => "no",
                _ => "",
            },
            c.id,
            c.marker,
            c.dx,
            c.dy,
            c.length_um,
            c.picture,
            adj
        );
    }
    let _ = std::fs::write(dir.join("review.csv"), t);
}

// ------------------------------------------------------------------ jobs
#[derive(Clone, PartialEq, Debug)]
enum Step {
    Stitch(MapId),
    Render(MapId),
    Compare { reuse: bool },
    CompareRender,
    ViewCache(PathBuf),
    CropTemplate(MapId),
    Check(MapId, usize),
    Export { which: usize, pictures: bool, dest: PathBuf },
    Learn,
    /// measure the lines changed by hand again, add the lines drawn by hand (gnr_manual.py)
    Refresh,
}
impl Step {
    fn stages(&self) -> &'static [&'static str] {
        match self {
            Step::Stitch(_) => &["registering pictures + finding markers", "solving positions", "brightness / contrast", "rendering", "writing TIFF"],
            Step::Render(_) => &["brightness / contrast", "rendering", "writing TIFF"],
            Step::Compare { .. } => &["aligning the two maps", "looking for new GNRs", "candidates + crops", "rendering the aligned before map"],
            Step::CompareRender => &["loading alignment", "rendering the aligned before map"],
            Step::ViewCache(_) => &["building zoom cache"],
            Step::CropTemplate(_) | Step::Check(..) => &["checking marker detection"],
            Step::Export { .. } => &["writing the list and pictures"],
            Step::Learn => &["measuring the lines + learning from your G / X"],
            Step::Refresh => &["measuring the changed lines"],
        }
    }
    fn title(&self) -> String {
        match self {
            Step::Stitch(m) => format!("Stitching the {} map", m.name()),
            Step::Render(m) => format!("Re-rendering the {} map", m.name()),
            Step::Compare { .. } => "Comparing the maps".into(),
            Step::CompareRender => "Re-rendering the aligned before map".into(),
            Step::ViewCache(_) => "Building zoom cache".into(),
            Step::CropTemplate(_) | Step::Check(..) => "Marker check".into(),
            Step::Export { .. } => "Exporting the GNR list".into(),
            Step::Learn => "Learning from your G / X decisions".into(),
            Step::Refresh => "Measuring the changed lines".into(),
        }
    }
    fn writes_maps(&self) -> bool {
        matches!(self, Step::Stitch(_) | Step::Render(_) | Step::Compare { .. } | Step::CompareRender)
    }
}
struct Job {
    child: Arc<Mutex<Child>>,
    rx: Receiver<String>,
    step: Step,
    started: Instant,
    stages: usize,
    sub: f32,
    stopped: bool,
}
fn spawn_job(python: &str, args: Vec<String>, step: Step) -> Result<Job, String> {
    let mut cmd = Command::new(python);
    cmd.args(&args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .stdin(Stdio::null())
        .env("PYTHONUNBUFFERED", "1")
        .env("GNR_SHARED_DIR", std::env::var("GNR_FINDER_SHARED").unwrap_or_default())
        .env("PYTHONIOENCODING", "utf-8")
        .env("OPENCV_LOG_LEVEL", "ERROR")
        .env("SEM_GUI", "1");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // no console window
    }
    let mut child = cmd.spawn().map_err(|e| format!("Cannot start Python ({python}): {e}"))?;
    let (tx, rx) = mpsc::channel();
    let out = child.stdout.take().unwrap();
    let err = child.stderr.take().unwrap();
    for r in [Box::new(out) as Box<dyn Read + Send>, Box::new(err)] {
        let tx = tx.clone();
        std::thread::spawn(move || {
            // split on \n AND \r, so "rendered 1024/8983\r" progress updates arrive live
            let mut r = r;
            let mut chunk = [0u8; 4096];
            let mut line = Vec::new();
            loop {
                let n = match r.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => n,
                };
                for &b in &chunk[..n] {
                    if b == b'\n' || b == b'\r' {
                        if !line.is_empty() {
                            let _ = tx.send(String::from_utf8_lossy(&line).trim_end().to_string());
                            line.clear();
                        }
                    } else {
                        line.push(b);
                    }
                }
            }
            if !line.is_empty() {
                let _ = tx.send(String::from_utf8_lossy(&line).trim_end().to_string());
            }
        });
    }
    Ok(Job { child: Arc::new(Mutex::new(child)), rx, step, started: Instant::now(), stages: 0, sub: 0.0, stopped: false })
}

// ------------------------------------------------------------------ picker
#[derive(PartialEq)]
enum PickState {
    Select,
    Checking,
    Review,
}
struct Picker {
    map: MapId,
    tex: Option<TextureHandle>,
    drag_start: Option<Pos2>,
    sel: Option<Rect>,
    state: PickState,
    review: Option<TextureHandle>,
    picture: usize,
}

// ------------------------------------------------------------------ app
struct App {
    cfg: Cfg,
    maps: [MapInfo; 2],
    viewer: viewer::Viewer,
    job: Option<Job>,
    queue: VecDeque<Step>,
    queue_total: usize,
    queue_done: usize,
    log: Vec<String>,
    status: (String, bool),
    picker: Option<Picker>,
    tmpl_tex: Option<TextureHandle>,
    tmpl_path: String,
    log_open: bool,
    check_n: usize,
    check_map: MapId,
    cands: Vec<Cand>,
    visible: Vec<usize>,
    sel: Option<usize>, // index into cands
    crop_tex: Option<(usize, Option<TextureHandle>)>,
    crops: CropLoader,
    goto: String, // "go to marker" box
    crop_shown: f32, // height of the crop picture as last drawn
    only_verified: bool,
    only_flakes: bool,
    hide_rejected: bool,
    hide_reviewed: bool,
    only_reviewed: bool, // list (and map) show only the lines already marked G, X or U
    only_gnr: bool, // list (and map) show only the lines marked as GNR
    /// list order: 0 = as in candidates.csv, 1 = number, 2 = marker, 3 = length, 4 = ML (or score)
    sort_key: u8,
    sort_desc: bool,
    blink: bool,
    solo_before: bool, // no comparison yet: the before map is shown on its own
    blink_t: Instant,
    scroll_to_sel: bool,
    list_view: (f32, f32), // candidate list: scroll offset and visible height
    scroll_top: bool,      // list: go to the top (after sorting)
    start_frames: u32,     // first frames after start (window is maximized on the 2nd)
    review_dirty: bool,    // decisions changed since the last check for automatic training
    auto_learning: bool,   // the running Learn job was started automatically (keep the list as it is afterwards)
    auto_tried_at: usize,  // number of learnable reviews (G / X / corrected ends) at the last automatic training (also if it failed)
    auto_base: Option<(usize, usize)>, // (count in ml_last_train.txt, learnable reviews at that training) - unsure lines are not counted
    scroll_to_sel_rows: bool, // list: make the selected row fully visible once it is drawn
    export_open: bool,
    export_which: usize,
    export_pics: bool,
    /// line added by hand, waiting for "Refresh" to measure it: select it then
    pending_manual: Option<u32>,
}

impl App {
    fn new(cc: &eframe::CreationContext) -> Self {
        theme::setup(&cc.egui_ctx);
        let cfg = Cfg::load();
        let mut app = Self {
            maps: [MapInfo::default(), MapInfo::default()],
            viewer: viewer::Viewer::new(),
            job: None,
            queue: VecDeque::new(),
            queue_total: 0,
            queue_done: 0,
            log: vec![],
            status: ("Ready.".into(), false),
            picker: None,
            tmpl_tex: None,
            tmpl_path: String::new(),
            log_open: false,
            check_n: 1,
            check_map: MapId::After,
            cands: vec![],
            visible: vec![],
            sel: None,
            crop_tex: None,
            crops: CropLoader::new(),
            goto: String::new(),
            crop_shown: 0.0,
            only_verified: true,
            only_flakes: true,
            hide_rejected: false,
            hide_reviewed: false,
            only_reviewed: false,
            only_gnr: false,
            sort_key: 0,
            sort_desc: false,
            blink: false,
            blink_t: Instant::now(),
            scroll_to_sel: false,
            list_view: (0.0, 0.0),
            scroll_top: false,
            start_frames: 0,
            review_dirty: false,
            auto_learning: false,
            auto_tried_at: 0,
            auto_base: None,
            scroll_to_sel_rows: false,
            export_open: false,
            solo_before: false,
            export_which: 0,
            export_pics: true,
            pending_manual: None,
            cfg,
        };
        app.refresh_maps();
        app.reload_results(&cc.egui_ctx);
        app
    }
    fn map(&self, m: MapId) -> &MapInfo {
        &self.maps[m as usize]
    }
    fn refresh_maps(&mut self) {
        for m in [MapId::Before, MapId::After] {
            self.maps[m as usize] = MapInfo::read(self.cfg.folder(m), &self.cfg.map_out(m));
        }
    }
    fn refresh_if_changed(&mut self) {
        if self.maps[0].folder != self.cfg.before || self.maps[1].folder != self.cfg.after {
            self.refresh_maps();
        }
    }
    /// Show the after map (+ aligned before map and candidates if the comparison exists); else whatever map exists.
    fn reload_results(&mut self, ctx: &Context) {
        let after = self.cfg.map_out(MapId::After).join("mosaic.tif");
        let before = self.cfg.map_out(MapId::Before).join("mosaic.tif");
        let aligned = self.cfg.cmp_out().join("before_aligned.tif");
        self.cands.clear();
        self.sel = None;
        self.crop_tex = None;
        self.crops.clear();
        if after.exists() {
            self.viewer.load(ctx, &after);
            if aligned.exists() && self.viewer.load_alt(ctx, &aligned) {
                self.cands = load_candidates(&self.cfg.cmp_out());
            }
        } else if before.exists() {
            self.viewer.load(ctx, &before);
        } else {
            self.viewer.close("");
        }
        self.solo_before = !after.exists() && before.exists();
        self.viewer.active = 0;
        self.update_visible();
        self.ensure_view_cache(ctx);
    }
    /// Shows one of the two stitched maps on its own (before a comparison exists).
    fn show_single(&mut self, ctx: &Context, before: bool) {
        let p = self.cfg.map_out(if before { MapId::Before } else { MapId::After }).join("mosaic.tif");
        if p.exists() {
            self.solo_before = before;
            self.viewer.load(ctx, &p);
            self.update_visible();
            self.ensure_view_cache(ctx);
        }
    }
    fn ensure_view_cache(&mut self, ctx: &Context) {
        let need = self.viewer.needs_cache();
        if self.job.is_none() && !need.is_empty() {
            for p in need {
                self.queue.push_back(Step::ViewCache(p));
            }
            self.queue_total = self.queue.len();
            self.queue_done = 0;
            self.next_step(ctx);
        }
    }
    fn update_visible(&mut self) {
        self.visible = (0..self.cands.len())
            .filter(|&i| {
                let c = &self.cands[i];
                let mine = c.manual.is_some(); // lines added by hand are always listed
                (mine || !self.only_verified || c.checked) && (mine || !self.only_flakes || c.in_flake) && !(self.hide_rejected && c.status < 0)
                    && !(self.hide_reviewed && !self.only_gnr && !self.only_reviewed && c.status != 0)
                    && !(self.only_reviewed && c.status == 0)
                    && !(self.only_gnr && c.status != 1)
            })
            .collect();
        if self.sort_key > 0 {
            let cands = &self.cands;
            let (key, desc) = (self.sort_key, self.sort_desc);
            let num = |c: &Cand| c.ml.unwrap_or(c.score);
            self.visible.sort_by(|&a, &b| {
                let (x, y) = (&cands[a], &cands[b]);
                let o = match key {
                    1 => x.id.cmp(&y.id),
                    2 => x.marker.cmp(&y.marker).then(x.id.cmp(&y.id)),
                    3 => x.line().3.partial_cmp(&y.line().3).unwrap_or(std::cmp::Ordering::Equal),
                    _ => num(x).partial_cmp(&num(y)).unwrap_or(std::cmp::Ordering::Equal),
                };
                if desc {
                    o.reverse()
                } else {
                    o
                }
            });
        }
        self.viewer.cands = self
            .visible
            .iter()
            .map(|&i| {
                let c = &self.cands[i];
                match (c.adj.or(c.fit), self.viewer.um_per_px) {
                    (Some(a), Some(u)) if u > 0.0 => viewer::CandMark {
                        x: c.mx + (a[0] - c.chip.0) / u,
                        y: c.my + (a[1] - c.chip.1) / u,
                        angle_deg: a[2],
                        len_px: a[3] / u,
                        status: c.status,
                        verified: c.checked,
                        adjusted: c.adj.is_some(),
                    },
                    _ => {
                        let len_px = self.viewer.um_per_px.map_or(10.0, |u| c.length_um / u);
                        viewer::CandMark { x: c.mx, y: c.my, angle_deg: c.angle, len_px, status: c.status, verified: c.checked, adjusted: false }
                    }
                }
            })
            .collect();
        self.viewer.selected = self.sel.and_then(|s| self.visible.iter().position(|&v| v == s));
    }
    fn select(&mut self, idx: Option<usize>) {
        self.sel = idx;
        self.viewer.selected = idx.and_then(|s| self.visible.iter().position(|&v| v == s));
        if let Some(i) = idx {
            let c = &self.cands[i];
            // ~60 um across the view
            let z = self.viewer.um_per_px.map_or(4.0, |u| 900.0 * u / 60.0).min(32.0);
            self.viewer.focus(c.mx, c.my, z);
            self.scroll_to_sel = true;
        }
    }
    fn step_sel(&mut self, d: i32) {
        if self.visible.is_empty() {
            return;
        }
        let pos = self.sel.and_then(|s| self.visible.iter().position(|&v| v == s));
        let n = self.visible.len() as i32;
        let next = match pos {
            Some(p) => (p as i32 + d).clamp(0, n - 1),
            None => 0,
        };
        self.select(Some(self.visible[next as usize]));
    }
    /// The end marks of the line at list position `k` were dragged to `a` / `b` (map pixels): save the corrected line.
    fn apply_edit(&mut self, k: usize, a: Vec2, b: Vec2) {
        let (Some(&i), Some(u)) = (self.visible.get(k), self.viewer.um_per_px) else { return };
        let c = &mut self.cands[i];
        let to_chip = |p: Vec2| (c.chip.0 + (p.x - c.mx) * u, c.chip.1 + (p.y - c.my) * u);
        let (p0, p1) = (to_chip(a), to_chip(b));
        let (vx, vy) = (p1.0 - p0.0, p1.1 - p0.1);
        let mut ang = vy.atan2(vx).to_degrees();
        while ang < 0.0 {
            ang += 180.0; // a line has no direction: 0 ... 180 deg as in the search
        }
        while ang >= 180.0 {
            ang -= 180.0;
        }
        if let Some(uid) = c.manual {
            // a line added by hand: its ends ARE the line (manual_lines.csv), no separate correction
            let dir = self.cfg.cmp_out();
            let old = c.clone();
            let cen = ((p0.0 + p1.0) / 2.0, (p0.1 + p1.1) / 2.0);
            c.dx += cen.0 - c.chip.0;
            c.dy += cen.1 - c.chip.1;
            c.chip = cen;
            c.mx = (a.x + b.x) / 2.0;
            c.my = (a.y + b.y) / 2.0;
            c.angle = ang;
            c.length_um = (vx * vx + vy * vy).sqrt();
            c.remeasure = true;
            let mut lines = manual_lines(&dir, None);
            for l in lines.iter_mut().skip(1) {
                let f: Vec<&str> = l.split(',').collect();
                if f.first().and_then(|u| u.trim().parse::<u32>().ok()) == Some(uid) {
                    let rest: Vec<String> = f.iter().skip(5).map(|x| x.to_string()).collect();
                    *l = format!("{uid},{:.1},{:.1},{:.1},{:.1},{}", a.x, a.y, b.x, b.y, rest.join(","));
                }
            }
            save_manual_lines(&dir, &lines);
            drop_review_of(&dir, &old);
            save_review(&dir, &self.cands);
            self.review_dirty = true;
            self.update_visible();
            return;
        }
        c.adj = Some([(p0.0 + p1.0) / 2.0, (p0.1 + p1.1) / 2.0, ang, (vx * vx + vy * vy).sqrt()]);
        save_review(&self.cfg.cmp_out(), &self.cands);
        self.review_dirty = true;
        self.update_visible();
    }
    /// "Add GNR": a line was drawn on the map from `a` to `b` (map px). Saved in manual_lines.csv, then measured.
    fn add_manual(&mut self, ctx: &Context, a: Vec2, b: Vec2) {
        let dir = self.cfg.cmp_out();
        let mut lines = manual_lines(&dir, None);
        let used = lines.iter().skip(1).filter_map(|l| l.split(',').next()?.trim().parse::<u32>().ok());
        let uid = used.chain(self.cands.iter().filter_map(|c| c.manual)).max().unwrap_or(0) + 1;
        lines.push(format!("{uid},{:.1},{:.1},{:.1},{:.1},{},", a.x, a.y, b.x, b.y, date_stamp()));
        if !save_manual_lines(&dir, &lines) {
            self.say(&format!("Could not write {}", dir.join("manual_lines.csv").display()), true);
            return;
        }
        self.viewer.draw_mode = false;
        self.pending_manual = Some(uid);
        if self.job.is_some() {
            self.say(&format!("GNR M{uid} saved. It is measured and listed with \u{27f3} Refresh once the running job is done."), false);
        } else {
            self.enqueue(ctx, vec![Step::Refresh]);
        }
    }
    /// Deletes the selected line added by hand.
    fn delete_manual(&mut self, ctx: &Context) {
        let Some(i) = self.sel else { return };
        let Some(uid) = self.cands[i].manual else { return };
        let dir = self.cfg.cmp_out();
        save_manual_lines(&dir, &manual_lines(&dir, Some(uid)));
        let c = self.cands.remove(i);
        drop_review_of(&dir, &c);
        save_review(&dir, &self.cands);
        self.sel = None;
        self.crop_tex = None;
        self.update_visible();
        self.say(&format!("Line {} deleted.", c.label()), false);
        if self.job.is_none() {
            self.enqueue(ctx, vec![Step::Refresh]);
        }
    }
    fn reset_edit(&mut self) {
        if let Some(i) = self.sel {
            self.cands[i].adj = None;
            save_review(&self.cfg.cmp_out(), &self.cands);
            self.update_visible();
        }
    }
    /// Retrain in the background after AUTO_TRAIN_EVERY new reviewed lines (G / X decisions or corrected ends; unsure
    /// lines are not learned from and do not count) since the last training (ml_last_train.txt, written by gnr_ml.py).
    fn maybe_auto_train(&mut self, ctx: &Context) {
        if !self.cfg.auto_train || self.cands.is_empty() {
            return;
        }
        let n_gnr = self.cands.iter().filter(|c| c.status == 1).count();
        let n_no = self.cands.iter().filter(|c| c.status == -1).count();
        if n_gnr < 3 || n_no < 3 {
            return;
        }
        let dir = self.cfg.cmp_out();
        // only reviews the learning can use: G / X decisions and corrected ends (unsure lines are no label)
        let (mut n_all, mut n_unsure) = (0usize, 0usize);
        if let Ok(t) = std::fs::read_to_string(dir.join("review.csv")) {
            for l in t.lines().skip(1).filter(|l| !l.trim().is_empty()) {
                n_all += 1;
                let f: Vec<&str> = l.split(',').collect();
                let st = f.get(2).map_or("", |s| s.trim());
                let corrected = f.get(9).map_or(false, |s| !s.trim().is_empty());
                if st != "GNR" && st != "no" && !corrected {
                    n_unsure += 1;
                }
            }
        }
        let n_now = n_all - n_unsure;
        // gnr_ml.py writes the number of all lines of review.csv (unsure ones too) at each training
        let n_last: usize = std::fs::read_to_string(dir.join("ml_last_train.txt"))
            .ok()
            .and_then(|t| t.lines().next().and_then(|l| l.trim().parse().ok()))
            .unwrap_or(0);
        let prev = self.auto_base;
        let base = match prev {
            Some((seen, b)) if seen == n_last => b,
            _ => {
                // a new training (or the first check): its learnable reviews = all of them then minus the unsure ones now
                let b = n_last.saturating_sub(n_unsure).min(n_now);
                self.auto_base = Some((n_last, b));
                b
            }
        };
        if n_now >= base.max(self.auto_tried_at) + AUTO_TRAIN_EVERY {
            self.auto_tried_at = n_now;
            self.auto_learning = true;
            self.say(&format!("Learning from the {} new reviews in the background - you can go on reviewing.", n_now - base), false);
            self.enqueue(ctx, vec![Step::Learn]);
        }
    }
    fn set_status(&mut self, s: i8) {
        if let Some(i) = self.sel {
            let pos = self.visible.iter().position(|&v| v == i);
            self.cands[i].status = if self.cands[i].status == s { 0 } else { s };
            save_review(&self.cfg.cmp_out(), &self.cands);
            self.review_dirty = true;
            // a new GNR pulls the unreviewed lines aligned with it nearby up the list (crystal directions)
            let newly: Vec<usize> = realign(&mut self.cands).into_iter().filter(|&k| self.cands[k].status == 0).collect();
            self.update_visible();
            if self.cands[i].status == 1 && !newly.is_empty() {
                let shown: Vec<usize> = newly.iter().copied().filter(|k| self.visible.contains(k)).collect();
                let names: Vec<String> = newly.iter().map(|&k| format!("#{}", self.cands[k].label())).collect();
                if let Some(&k) = shown.iter().max_by(|&&a, &&b| {
                    self.cands[a].ml.unwrap_or(0.0).partial_cmp(&self.cands[b].ml.unwrap_or(0.0)).unwrap_or(std::cmp::Ordering::Equal)
                }) {
                    self.say(&format!(
                        "Aligned with this GNR nearby (0/30/60/90\u{b0}, < 20 \u{3bc}m): {} - moved up; showing #{} next.",
                        names.join(", "),
                        self.cands[k].label()
                    ), false);
                    self.select(Some(k));
                    return;
                }
            }
            // the line was just hidden (Hide reviewed / Hide rejected): go on with the line that followed it
            if let Some(p) = pos {
                if !self.visible.contains(&i) && !self.visible.is_empty() {
                    let k = self.visible[p.min(self.visible.len() - 1)];
                    self.select(Some(k));
                } else if self.cfg.auto_next && self.cands[i].status == s {
                    self.step_sel(1); // G / X / U: go on with the next line (unsure lines stay in the list)
                }
            }
        }
    }
    /// The safety check of gnr_ml.py refused the newly trained model (it looked worse): the message for the status line.
    fn refused_msg(&self) -> Option<String> {
        let start = self.log.iter().rposition(|l| l.starts_with("> python")).unwrap_or(0);
        let l = self.log[start..].iter().find(|l| l.contains("New model NOT used"))?;
        let why = l.split("because").nth(1).unwrap_or("").trim().trim_end_matches('.');
        let odd = self.log[start..].iter().filter(|l| l.contains("please check these reviews")).count();
        Some(format!(
            "Safety check: the new model was NOT used, the previous one is kept ({why}).{} Details in the Log; earlier models: \"Restore earlier GNR model.bat\".",
            if odd > 0 { format!(" {odd} training set(s) disagree with the others - check those reviews.") } else { String::new() }
        ))
    }

    fn say(&mut self, s: &str, err: bool) {
        self.status = (s.into(), err);
        if err {
            self.log_open = true;
        }
    }

    // ------------------------------------------------------------ running
    fn check_ready(&mut self) -> bool {
        if !Path::new(&self.cfg.python).is_file() {
            match detect_python(&self.cfg.python) {
                Some(p) => self.cfg.python = p,
                None => {
                    self.say("Python not found - set the path under Advanced > Paths.", true);
                    return false;
                }
            }
        }
        if !script_is_current(&self.cfg.script) || !compare_script(&self.cfg).exists() {
            self.say("stitch_sem.py / gnr_compare.py not found or outdated - set the path under Advanced > Paths.", true);
            return false;
        }
        true
    }
    /// Everything that is needed: stitch (or re-render) the maps that are not up to date, then compare.
    fn run_all(&mut self, ctx: &Context, force: bool) {
        if self.job.is_some() || !self.check_ready() {
            return;
        }
        self.refresh_maps();
        let mut q = VecDeque::new();
        let mut restitched = false;
        let mut n_maps = 0;
        for m in [MapId::Before, MapId::After] {
            let info = self.map(m).clone();
            if self.cfg.folder(m).trim().is_empty() {
                continue;
            }
            if !info.ok(&self.cfg) {
                return self.say(&info.problem(&self.cfg, m.name()), true);
            }
            n_maps += 1;
            match info.stitched_scale {
                Some(s) if !force && (s - self.cfg.scale()).abs() < 1e-6 => {}
                Some(_) if !force => q.push_back(Step::Render(m)),
                _ => {
                    q.push_back(Step::Stitch(m));
                    restitched = true;
                }
            }
        }
        if n_maps == 0 {
            return self.say("Choose the picture folder of at least one map.", true);
        }
        if !Path::new(&self.cfg.template).exists() {
            return self.say("No marker template yet - open 'Marker template' below and pick one.", true);
        }
        if n_maps == 2 {
            let have_cmp = self.cfg.cmp_out().join("alignment.csv").exists() && self.cfg.cmp_out().join("candidates.csv").exists();
            let rerender = q.iter().any(|s| matches!(s, Step::Render(_)));
            // detection settings of the last search (compare_info.json) vs the current ones
            let same_settings = json(&self.cfg.cmp_out().join("compare_info.json")).map_or(false, |j| {
                let p = &j["params"];
                let eq = |k: &str, v: f32| p[k].as_f64().map_or(false, |x| (x as f32 - v).abs() < 1e-4);
                eq("min_total_um", self.cfg.min_len) && eq("threshold", self.cfg.sens) && eq("line_width_um", self.cfg.line_w)
                    && eq("max_persistence", self.cfg.max_persist) && eq("min_sigma", self.cfg.min_sig) && eq("max_sigma", self.cfg.max_sig)
                    && p["keep_unchecked"].as_bool().unwrap_or(false) == self.cfg.keep_unchecked
            });
            if !have_cmp || restitched || force {
                q.push_back(Step::Compare { reuse: false });
            } else if !same_settings {
                q.push_back(Step::Compare { reuse: true }); // new detection settings: search again, keep the alignment
            } else if rerender {
                q.push_back(Step::CompareRender); // only the quality changed: same lines, new aligned before map
            }
        }
        if q.is_empty() {
            return self.say("Everything is up to date.", false);
        }
        self.queue = q;
        self.queue_total = self.queue.len();
        self.queue_done = 0;
        self.next_step(ctx);
    }
    /// Only stitch (or re-draw at another resolution) the maps, no GNR search.
    fn stitch_only(&mut self, ctx: &Context) {
        if self.job.is_some() || !self.check_ready() {
            return;
        }
        self.refresh_maps();
        if !Path::new(&self.cfg.template).exists() {
            return self.say("No marker template yet - open 'Marker template' below and pick one.", true);
        }
        let mut q = VecDeque::new();
        let mut n = 0;
        for m in [MapId::Before, MapId::After] {
            if self.cfg.folder(m).trim().is_empty() {
                continue;
            }
            let info = self.map(m).clone();
            if !info.ok(&self.cfg) {
                return self.say(&info.problem(&self.cfg, m.name()), true);
            }
            n += 1;
            match info.stitched_scale {
                Some(s) if (s - self.cfg.scale()).abs() < 1e-6 => {}
                Some(_) => q.push_back(Step::Render(m)),
                None => q.push_back(Step::Stitch(m)),
            }
        }
        if n == 0 {
            return self.say("Choose the picture folder of at least one map.", true);
        }
        // an existing comparison: its aligned before map must follow the new resolution
        if n == 2 && !q.is_empty() && self.cfg.cmp_out().join("alignment.csv").exists() {
            q.push_back(Step::CompareRender);
        }
        if q.is_empty() {
            return self.say("The maps are already stitched at this resolution.", false);
        }
        self.queue = q;
        self.queue_total = self.queue.len();
        self.queue_done = 0;
        self.next_step(ctx);
    }
    fn enqueue(&mut self, ctx: &Context, steps: Vec<Step>) {
        if self.job.is_some() || !self.check_ready() {
            return;
        }
        self.queue = steps.into();
        self.queue_total = self.queue.len();
        self.queue_done = 0;
        self.next_step(ctx);
    }
    fn next_step(&mut self, ctx: &Context) {
        let Some(step) = self.queue.pop_front() else {
            return;
        };
        let args = match &step {
            Step::Stitch(m) => self.cfg.stitch_args(*m, self.map(*m), &[]),
            Step::Render(m) => self.cfg.stitch_args(*m, self.map(*m), &["--render-only".into()]),
            Step::Compare { reuse } => self.cfg.compare_args(if *reuse { &["--reuse-alignment"] } else { &[] }),
            Step::CompareRender => self.cfg.compare_args(&["--render-only"]),
            Step::ViewCache(p) => vec!["-u".into(), self.cfg.script.clone(), "--make-view-cache".into(), p.to_string_lossy().into()],
            Step::CropTemplate(m) => {
                let Some(p) = &self.picker else { return };
                let Some(s) = p.sel else { return };
                let e: Vec<String> = ["--crop-template".to_string(), (s.min.x as u32).to_string(), (s.min.y as u32).to_string(), (s.width() as u32).to_string(), (s.height() as u32).to_string()].to_vec();
                self.cfg.stitch_args(*m, self.map(*m), &e)
            }
            Step::Check(m, n) => self.cfg.stitch_args(*m, self.map(*m), &["--debug-picture".into(), n.to_string()]),
            Step::Export { which, pictures, dest } => {
                let d = dest.to_string_lossy().to_string();
                let mut e = vec!["--export", d.as_str(), "--export-which", ["gnr", "reviewed", "all"][(*which).min(2)]];
                if *pictures {
                    e.push("--export-pictures");
                }
                self.cfg.compare_args(&e)
            }
            Step::Learn => vec![
                "-u".into(),
                "-W".into(),
                "ignore".into(),
                compare_script(&self.cfg).with_file_name("gnr_ml.py").to_string_lossy().into(),
                "train".into(),
                self.cfg.cmp_out().to_string_lossy().into(),
            ],
            Step::Refresh => vec![
                "-u".into(),
                "-W".into(),
                "ignore".into(),
                compare_script(&self.cfg).with_file_name("gnr_manual.py").to_string_lossy().into(),
                "refresh".into(),
                self.cfg.cmp_out().to_string_lossy().into(),
            ],
        };
        self.cfg.save();
        if step.writes_maps() {
            // release the map files, otherwise Windows does not let the scripts overwrite them
            self.viewer.close("Working ... the maps open here when everything is done.");
            self.cands.clear();
            self.update_visible();
        }
        let _ = std::fs::create_dir_all(&self.cfg.out);
        self.cfg.stamp_out();
        self.log.push(format!("> python {}", args.join(" ")));
        self.viewer.building_cache = matches!(step, Step::ViewCache(_));
        match spawn_job(&self.cfg.python, args, step.clone()) {
            Ok(j) => {
                self.job = Some(j);
                self.say(&format!("{} ...", step.title()), false);
            }
            Err(e) => {
                self.queue.clear();
                self.say(&e, true);
            }
        }
        let _ = ctx;
    }
    fn stop(&mut self) {
        self.queue.clear();
        if let Some(j) = self.job.as_mut() {
            j.stopped = true;
            let mut ch = j.child.lock().unwrap();
            // the Python launcher may start the real python.exe as a child process: end the whole process tree,
            // otherwise the child keeps running (and keeps the output pipe open)
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                let _ = Command::new("taskkill").args(["/PID", &ch.id().to_string(), "/T", "/F"]).creation_flags(0x0800_0000).status();
            }
            let _ = ch.kill();
        }
    }
    fn poll_job(&mut self, ctx: &Context) {
        let Some(job) = self.job.as_mut() else { return };
        let mut disconnected = false;
        loop {
            match job.rx.try_recv() {
                Ok(l) => {
                    let t = l.trim();
                    if t.starts_with('[') && t.ends_with(" s]") && t.contains(": ") {
                        job.stages += 1;
                        job.sub = 0.0;
                    } else if let Some(f) = progress_of(t) {
                        job.sub = f;
                    }
                    let is_counter = |s: &str| s.trim_start().starts_with("rendered ");
                    if is_counter(&l) && self.log.last().map_or(false, |p| is_counter(p)) {
                        *self.log.last_mut().unwrap() = l;
                    } else {
                        self.log.push(l);
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            }
        }
        if self.log.len() > 6000 {
            self.log.drain(0..1000);
        }
        let code = job.child.lock().unwrap().try_wait().ok().flatten();
        let (Some(st), true) = (code, disconnected) else { return };
        let Some(job) = self.job.take() else { return };
        self.viewer.building_cache = false;
        if job.stopped || !st.success() {
            self.queue.clear();
            self.auto_learning = false;
            let mut msg = if job.stopped {
                "Stopped.".to_string()
            } else {
                let last = self.log.iter().rev().find(|l| !l.trim().is_empty()).cloned().unwrap_or_default();
                format!("{} failed: {}", job.step.title(), last.trim().trim_start_matches("!!").trim())
            };
            let mut freed = (0, 0);
            for d in [self.cfg.map_out(MapId::Before), self.cfg.map_out(MapId::After), self.cfg.cmp_out()] {
                let (n, b) = cleanup_raw(&d);
                freed = (freed.0 + n, freed.1 + b);
            }
            if freed.0 > 0 {
                msg += &format!(" Removed {} temporary file(s) ({:.1} GB).", freed.0, freed.1 as f64 / 1e9);
            }
            self.say(&msg, !job.stopped);
            if let Some(p) = self.picker.as_mut() {
                p.state = if p.tex.is_some() { PickState::Select } else { PickState::Review };
                if p.tex.is_none() && p.review.is_none() {
                    self.picker = None;
                }
            }
            if job.step.writes_maps() {
                self.refresh_maps();
                self.reload_results(ctx);
            }
            return;
        }
        self.queue_done += 1;
        match &job.step {
            Step::CropTemplate(m) => {
                let m = *m;
                self.tmpl_path.clear();
                if let Some(p) = self.picker.as_mut() {
                    p.state = PickState::Checking;
                    p.picture = 1;
                }
                self.queue.push_front(Step::Check(m, 1));
            }
            Step::Export { dest, .. } => {
                let n = self.log.iter().rev().find(|l| l.starts_with("Exporting ")).cloned().unwrap_or_default();
                self.say(&format!("{} Saved in {}", n.trim_end_matches(|c| c == '.' || c == ' '), dest.display()), false);
                open_path(dest);
            }
            Step::Learn if self.auto_learning => {
                // keep the list as it is (order, selection): only the ML numbers and fitted ends are new
                self.auto_learning = false;
                let sel_id = self.sel.map(|i| self.cands[i].id);
                let order: std::collections::HashMap<usize, usize> = self.cands.iter().enumerate().map(|(k, c)| (c.id, k)).collect();
                let mut new = load_candidates(&self.cfg.cmp_out());
                new.sort_by_key(|c| order.get(&c.id).copied().unwrap_or(usize::MAX));
                self.cands = new;
                self.sel = sel_id.and_then(|id| self.cands.iter().position(|c| c.id == id));
                self.update_visible();
                let n = self.log.iter().rev().find(|l| l.contains("likely GNRs first")).cloned().unwrap_or_default();
                if let Some(r) = self.refused_msg() {
                    self.say(&r, true);
                } else {
                    self.say(&format!("Model updated from your reviews{}. {} (new order: click the ML column)", if self.cfg.shared.trim().is_empty() { "" } else { " and those in the shared folder" }, n.trim()), false);
                }
            }
            Step::Learn => {
                self.cands = load_candidates(&self.cfg.cmp_out());
                self.sel = None;
                self.crop_tex = None;
        self.crops.clear();
                self.update_visible();
                let n = self.log.iter().rev().find(|l| l.contains("likely GNRs first")).cloned().unwrap_or_default();
                if let Some(r) = self.refused_msg() {
                    self.say(&r, true);
                } else {
                    self.say(&format!("Learned from your decisions. {}", n.trim()), false);
                }
            }
            Step::Refresh => {
                // keep the list as it is (order, selection); a line just added by hand is selected
                let sel_id = self.sel.map(|i| self.cands[i].id);
                let order: std::collections::HashMap<usize, usize> = self.cands.iter().enumerate().map(|(k, c)| (c.id, k)).collect();
                let mut new = load_candidates(&self.cfg.cmp_out());
                new.sort_by_key(|c| order.get(&c.id).copied().unwrap_or(usize::MAX));
                self.cands = new;
                self.sel = sel_id.and_then(|id| self.cands.iter().position(|c| c.id == id));
                self.update_visible();
                let added = self.pending_manual.take().and_then(|u| self.cands.iter().position(|c| c.manual == Some(u)));
                if let Some(k) = added {
                    self.select(Some(k));
                    self.update_visible();
                    let c = &self.cands[k];
                    let note = if c.in_flake { "" } else { " Note: it does not lie inside an hBN flake." };
                    self.say(
                        &format!("Added {}: near {} {:+.1} / {:+.1} \u{b5}m, {:.1} \u{b5}m long, marked as GNR.{note}", c.label(), c.marker, c.dx, c.dy, c.length_um),
                        false,
                    );
                } else {
                    let n = self.log.iter().rev().find(|l| l.contains("corrected by hand")).cloned().unwrap_or_default();
                    self.say(&format!("Measured again. {}", n.trim()), false);
                }
            }
            Step::Check(_, n) => {
                let dbg = Path::new(&self.cfg.script).with_file_name("debug_markers.png");
                let n = *n;
                if let Some(p) = self.picker.as_mut() {
                    p.review = load_color_texture(ctx, &dbg, "debug_markers");
                    p.state = PickState::Review;
                }
                let found = self.log.iter().rev().find(|l| l.contains("detection(s) with score")).cloned().unwrap_or_default();
                let found = found.split("):").nth(1).unwrap_or("").trim().to_string();
                self.say(&format!("Picture {n}: {found}. The red boxes must sit on real markers."), false);
            }
            _ => {}
        }
        if self.queue.is_empty() {
            let secs = job.started.elapsed().as_secs();
            if job.step.writes_maps() || matches!(job.step, Step::ViewCache(_)) {
                self.refresh_maps();
                self.reload_results(ctx);
                let msg = if !self.cands.is_empty() {
                    format!("Done. {} GNR candidates inside hBN flakes. Review them in the list on the right.", self.cands.len())
                } else {
                    format!("Done ({}:{:02} min for the last step).", secs / 60, secs % 60)
                };
                self.say(&msg, false);
            }
        } else {
            self.next_step(ctx);
        }
    }
    fn open_picker(&mut self, ctx: &Context, m: MapId) {
        let Some(first) = self.map(m).first.clone() else {
            return self.say("Choose the picture folder first.", true);
        };
        match load_gray_texture(ctx, &first, "pick", Some(900)) {
            Some(tex) => self.picker = Some(Picker { map: m, tex: Some(tex), drag_start: None, sel: None, state: PickState::Select, review: None, picture: 1 }),
            None => self.say("Cannot read picture 1.", true),
        }
    }

    // ---------------------------------------------------------------- UI parts
    fn path_row(ui: &mut Ui, val: &mut String, folder: bool, ext: &[&str], hint: &str) -> bool {
        let mut changed = false;
        // button first (right to left), the text field takes exactly the width that is left: a fixed guess for the
        // button width made the row a few pixels too wide, and the panel then grew wider every frame
        ui.horizontal(|ui| {
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if ui.add(Button::new("Browse").rounding(6.0).min_size(vec2(66.0, 28.0))).on_hover_text(if folder { "Choose folder" } else { "Choose file" }).clicked() {
                let mut d = rfd::FileDialog::new();
                if !val.is_empty() {
                    d = d.set_directory(Path::new(val.as_str()).parent().unwrap_or(Path::new(".")));
                }
                let r = if folder { d.pick_folder() } else { d.add_filter("file", ext).pick_file() };
                if let Some(p) = r {
                    *val = p.to_string_lossy().into();
                    changed = true;
                }
            }
            let w = (ui.available_width() - 18.0).max(60.0); // minus the text margins
            changed |= ui.add(TextEdit::singleline(val).hint_text(hint).desired_width(w).margin(vec2(8.0, 5.0))).changed();
        });
        });
        changed
    }
    /// (chip text, chip colour, detail line, detail colour) for a map folder.
    fn map_summary(info: &MapInfo, cfg: &Cfg) -> (String, Color32, String, Color32) {
        if info.folder.trim().is_empty() {
            return ("not set".into(), theme::MUTED, "Choose the folder with the map pictures".into(), theme::MUTED);
        }
        let (r, c) = info.grid(cfg);
        let pix = info.pix_um.map_or("pixel size unknown".into(), |p| format!("{:.0} nm/px", p * 1000.0));
        if !info.ok(cfg) {
            let detail = if info.n < (r * c) as usize && !info.missing.is_empty() {
                format!("{} of {} pictures ({c} \u{d7} {r}) - missing: {}", info.n, r * c, short_list(&info.missing, 4))
            } else {
                format!("{} pictures found - expected {c} \u{d7} {r} (see Advanced)", info.n)
            };
            return (format!("\u{26A0} {} / {}", info.n, r * c), theme::WARN, detail, theme::WARN);
        }
        let chip = match info.stitched_scale {
            Some(_) => ("\u{2714} saved map - reused".to_string(), theme::OK),
            None => ("not stitched yet".into(), theme::MUTED),
        };
        (chip.0, chip.1, format!("{} pictures \u{b7} {c} columns \u{d7} {r} rows \u{b7} {pix}", info.n), theme::MUTED)
    }
    fn map_block(ui: &mut Ui, label: &str, color: Color32, val: &mut String, s: &(String, Color32, String, Color32)) -> bool {
        ui.horizontal(|ui| {
            let (r, _) = ui.allocate_exact_size(vec2(10.0, 16.0), Sense::hover());
            ui.painter().circle_filled(r.center(), 4.5, color);
            ui.label(RichText::new(label).family(theme::sb()).color(theme::TEXT));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                theme::chip(ui, s.0.clone(), s.1);
            });
        });
        let ch = Self::path_row(ui, val, true, &[], "picture folder of this map");
        ui.label(RichText::new(s.2.clone()).color(s.3).size(12.5));
        ch
    }

    fn side(&mut self, ui: &mut Ui) {
        let busy = self.job.is_some();
        let mut open_earlier = false;
        let mut root_changed = false;
        let ctx = ui.ctx().clone();
        let s0 = Self::map_summary(&self.maps[0], &self.cfg);
        let s1 = Self::map_summary(&self.maps[1], &self.cfg);
        let before_set = !self.cfg.before.trim().is_empty();
        let maps_done = self.maps[1].stitched_scale.is_some() && (!before_set || self.maps[0].stitched_scale.is_some());
        theme::card(ui, |ui| {
            ui.add_enabled_ui(!busy, |ui| {
                theme::step_header(ui, 1, "Maps", maps_done);
                let mut ch = Self::map_block(ui, "Before growth", theme::BEFORE, &mut self.cfg.before, &s0);
                ui.add_space(8.0);
                ch |= Self::map_block(ui, "After growth", theme::AFTER, &mut self.cfg.after, &s1);
                ui.add_space(4.0);
                theme::help(
                    ui,
                    "Each map is stitched only once. The stitched map is saved next to its pictures (sub-folder \
                     \"_gnr_finder_map\") and is reused automatically the next time - also when you compare it with \
                     another map. Keep that sub-folder with the pictures.",
                );
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Results folder").family(theme::sb()).color(theme::TEXT));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui
                            .add(Button::new("Open earlier results").rounding(6.0))
                            .on_hover_text("Choose a results folder (e.g. result_ch84): its two maps are set and its comparison opens")
                            .clicked()
                        {
                            open_earlier = true;
                        }
                    });
                });
                let shown = if self.cfg.out.trim().is_empty() { "chosen by itself when the maps are set".to_string() } else { self.cfg.out.clone() };
                ui.label(RichText::new(shown).color(theme::TEXT).size(12.5));
                theme::help(
                    ui,
                    "Chosen by itself from the two maps: one folder per chip (result_ch84, ...), so the results of one chip \
                     never overwrite another. Earlier results of the same two maps open again by themselves. New folders \
                     are made in the folder under Advanced > Paths.",
                );
                if ch {
                    if let Some(m) = self.cfg.resolve_out() {
                        self.say(&m, false);
                    }
                    self.cfg.save();
                    self.refresh_maps();
                    self.reload_results(&ctx);
                }
            });
        });
        ui.add_space(10.0);
        theme::card(ui, |ui| {
            theme::step_header(ui, 2, "Run", !self.cands.is_empty() && !busy);
            let w = ui.available_width();
            let both = before_set && !self.cfg.after.trim().is_empty();
            if let Some(j) = &self.job {
                let el = j.started.elapsed().as_secs();
                let st = j.step.stages();
                let n = st.len();
                let i = j.stages.min(n - 1);
                let frac = ((j.stages.min(n) as f32 + j.sub) / n as f32).min(1.0);
                let head = if self.queue_total > 1 { format!("Step {} of {}  \u{b7}  ", self.queue_done + 1, self.queue_total) } else { String::new() };
                ui.horizontal(|ui| {
                    ui.add(Spinner::new().size(16.0).color(theme::ACCENT));
                    ui.label(RichText::new(format!("{head}{}", j.step.title())).family(theme::sb()).color(theme::TEXT));
                });
                ui.add(ProgressBar::new(frac).fill(Color32::from_rgb(116, 88, 164)).rounding(5.0).desired_height(20.0).text(
                    RichText::new(format!("{}  \u{b7}  {}:{:02}", st[i], el / 60, el % 60)).color(Color32::WHITE).size(12.5),
                ));
                let stop = Button::new(RichText::new("\u{25A0}  Stop").color(theme::ERR)).fill(Color32::TRANSPARENT).stroke(Stroke::new(1.0_f32, theme::ERR.gamma_multiply(0.6))).rounding(8.0).min_size(vec2(w, 32.0));
                if ui.add(stop).clicked() {
                    self.stop();
                }
            } else {
                let label = if both { "\u{25B6}  Find new GNRs" } else { "\u{25B6}  Stitch map" };
                if ui
                    .add(theme::primary(label, w))
                    .on_hover_text("Stitches the maps that have no saved stitching yet, aligns the two maps and searches for lines that are new after growth")
                    .clicked()
                {
                    self.run_all(&ctx, false);
                }
                theme::help(ui, "Saved maps are reused; with two saved maps only the comparison runs.");
                ui.add_space(8.0);
                ui.separator();
                ui.label(RichText::new("Only stitch the maps").family(theme::sb()).color(theme::TEXT));
                let mut r = if self.cfg.scale_idx >= 2 { 1 } else { 0 };
                if theme::segmented(ui, &mut r, &["Overview", "Full resolution"], None, true) {
                    self.cfg.scale_idx = if r == 1 { 2 } else { 0 };
                }
                if ui.add(Button::new("Stitch maps").rounding(8.0).min_size(vec2(w, 30.0))).clicked() {
                    self.stitch_only(&ctx);
                }
                theme::help(
                    ui,
                    "Stitches the maps without searching for GNRs. Overview: 4 SEM pixels -> 1 (~0.55 \u{b5}m per pixel), quick \
                     and small. Full resolution: every SEM pixel (~0.13 \u{b5}m), ~1-2 GB per map and a few minutes longer. A saved \
                     map is only drawn again at the new resolution, not stitched again. The GNR search always uses full resolution.",
                );
            }
            let (s, err) = self.status.clone();
            ui.horizontal_wrapped(|ui| {
                let (r, _) = ui.allocate_exact_size(vec2(8.0, 16.0), Sense::hover());
                ui.painter().circle_filled(r.center(), 3.5, if err { theme::ERR } else if busy { theme::ACCENT } else { theme::OK });
                ui.label(RichText::new(s).color(if err { theme::ERR } else { theme::MUTED }).size(13.0));
            });
        });
        ui.add_space(10.0);
        theme::card(ui, |ui| {
            ui.add_enabled_ui(!busy, |ui| {
                ui.spacing_mut().item_spacing.y = 6.0;
                CollapsingHeader::new(RichText::new("Detection settings").color(theme::TEXT)).show(ui, |ui| {
                    theme::help(ui, "Change these and press Run again: only the search is repeated (the maps and their alignment are kept).");
                    ui.add_space(4.0);
                    let row = |ui: &mut Ui, name: &str, w: &mut dyn FnMut(&mut Ui), help: &str| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(name).color(theme::TEXT));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| w(ui));
                        });
                        theme::help(ui, help);
                        ui.add_space(6.0);
                    };
                    row(ui, "Shortest GNR", &mut |ui| {
                        ui.add(DragValue::new(&mut self.cfg.min_len).range(1.0..=50.0).speed(0.1).suffix(" \u{b5}m"));
                    }, "Lines shorter than this (after joining their pieces) are not reported. Default 8 \u{b5}m: on chip 50, 9 of the 15 \
                        GNRs you drew as missed are 8-12 \u{b5}m long. 12 \u{b5}m gives a list ~3\u{d7} shorter but misses most of them.");
                    row(ui, "Line contrast", &mut |ui| {
                        ui.add(DragValue::new(&mut self.cfg.max_sig).range(5.0..=500.0).speed(0.5).prefix("to "));
                        ui.add(DragValue::new(&mut self.cfg.min_sig).range(0.0..=200.0).speed(0.5).prefix("from "));
                    }, "Average brightness of the whole line above the background, in units of the picture noise. Fainter lines are \
                        mostly noise or faint scratches; much brighter ones are thick flake rims and folds. Default 6 to 60 (your GNRs \
                        on chip 50: 7.5-43).");
                    row(ui, "Detection threshold", &mut |ui| {
                        ui.add(DragValue::new(&mut self.cfg.sens).range(2.5..=15.0).speed(0.05).suffix(" \u{d7} noise"));
                    }, "How much a line must stand out from the picture noise. Smaller = more sensitive: finds fainter GNRs, but also \
                        more false lines. Larger = only clear lines. Default 4.5 (a GNR in the test close-up was 3.4\u{d7} the noise \
                        per pixel, but the line filter averages along the line).");
                    row(ui, "GNR width", &mut |ui| {
                        ui.add(DragValue::new(&mut self.cfg.line_w).range(0.03..=2.0).speed(0.005).suffix(" \u{b5}m"));
                    }, "Typical width of a GNR line in the pictures; the line filter is tuned to it. Default 0.25 \u{b5}m.");
                    row(ui, "Already-there limit", &mut |ui| {
                        ui.add(DragValue::new(&mut self.cfg.max_persist).range(0.05..=1.0).speed(0.01));
                    }, "Every line found in the after map is looked up at the same place in the before map. If the before map already \
                        shows this fraction of its brightness, it was there before growth (crack, wrinkle, flake edge) and is dropped. \
                        Default 0.16 = dropped when \u{2265} 16 % is already visible (your GNRs on chip 50: 0-13 %, many lines you \
                        rejected: 15-25 %). Smaller = stricter, larger = also keeps lines that only got brighter. Lines where the \
                        before map has no picture cannot be checked and are not reported at all.");
                    if ui.small_button("Back to defaults").clicked() {
                        let d = Cfg::default();
                        (self.cfg.min_len, self.cfg.sens, self.cfg.line_w, self.cfg.max_persist) = (d.min_len, d.sens, d.line_w, d.max_persist);
                        (self.cfg.min_sig, self.cfg.max_sig) = (d.min_sig, d.max_sig);
                    }
                });
                CollapsingHeader::new(RichText::new("Single steps").color(theme::TEXT)).show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("Search again").on_hover_text("Search with the detection settings, keep the alignment of the maps").clicked() {
                            let reuse = self.cfg.cmp_out().join("alignment.csv").exists();
                            self.enqueue(&ctx, vec![Step::Compare { reuse }]);
                        }
                        if ui.button("Re-align + search").on_hover_text("Align the two maps again, then search").clicked() {
                            self.enqueue(&ctx, vec![Step::Compare { reuse: false }]);
                        }
                        if ui.button("Stitch both again").on_hover_text("Throw away the saved stitching (e.g. after picking a new marker template)").clicked() {
                            self.run_all(&ctx, true);
                        }
                    });
                });
                CollapsingHeader::new(RichText::new("Marker template").color(theme::TEXT)).show(ui, |ui| {
                    if self.tmpl_path != self.cfg.template {
                        self.tmpl_path = self.cfg.template.clone();
                        self.tmpl_tex = load_gray_texture(ui.ctx(), Path::new(&self.cfg.template), "tmpl", None);
                    }
                    theme::help(ui, "The markers (AA ... ZZ) put both maps into the same chip coordinates. Only the cross of the template is \
                        compared (the letters differ from marker to marker), so one template works for every marker and both maps.");
                    match self.tmpl_tex.clone() {
                        Some(t) => {
                            ui.horizontal(|ui| {
                                let s = t.size_vec2();
                                let f = (56.0 / s.x.max(s.y)).min(3.0);
                                ui.add(egui::Image::new(egui::load::SizedTexture::new(t.id(), s * f)).rounding(4.0));
                                theme::chip(ui, "\u{2714} template ready", theme::OK);
                            });
                        }
                        None => {
                            theme::chip(ui, "\u{26A0} no template yet", theme::WARN);
                        }
                    }
                    ui.horizontal(|ui| {
                        ComboBox::from_id_salt("chkmap").width(110.0).selected_text(format!("{} map", self.check_map.name())).show_ui(ui, |ui| {
                            ui.selectable_value(&mut self.check_map, MapId::Before, "before map");
                            ui.selectable_value(&mut self.check_map, MapId::After, "after map");
                        });
                        ui.label("picture");
                        let max_n = self.map(self.check_map).n.max(1);
                        ui.add(DragValue::new(&mut self.check_n).range(1..=max_n));
                        if ui.button("Check").on_hover_text("Show which markers the template finds in this picture").clicked() {
                            let (m, n) = (self.check_map, self.check_n);
                            self.picker = Some(Picker { map: m, tex: None, drag_start: None, sel: None, state: PickState::Checking, review: None, picture: n });
                            self.enqueue(&ctx, vec![Step::Check(m, n)]);
                            if self.job.is_none() {
                                self.picker = None;
                            }
                        }
                    });
                    if ui.button(format!("Pick a new marker in picture 1 of the {} map", self.check_map.name())).clicked() {
                        let m = self.check_map;
                        self.open_picker(&ctx, m);
                    }
                });
                CollapsingHeader::new(RichText::new("Advanced").color(theme::TEXT)).show(ui, |ui| {
                    theme::help(ui, "Normally nothing to change here. Settings marked \u{2731} need \"Stitch both again\" to take effect.");
                    ui.add_space(4.0);
                    let row = |ui: &mut Ui, name: &str, w: &mut dyn FnMut(&mut Ui), help: &str| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(name).color(theme::TEXT));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| w(ui));
                        });
                        theme::help(ui, help);
                        ui.add_space(6.0);
                    };
                    row(ui, "Stage step \u{2731}", &mut |ui| {
                        ui.add(DragValue::new(&mut self.cfg.step).range(10.0..=2000.0).suffix(" \u{b5}m"));
                    }, "Distance the stage moved between two neighbouring pictures of a row (200 \u{b5}m). Read from the SEM files when they have stage positions, also the (possibly smaller) spacing between rows.");
                    row(ui, "Field of view \u{2731}", &mut |ui| {
                        ui.add(DragValue::new(&mut self.cfg.fov).range(0.0..=2000.0).suffix(" \u{b5}m"));
                    }, "Width of one picture. 0 = read from the SEM file (recommended; it is then fine-calibrated on the 200 \u{b5}m marker spacing).");
                    row(ui, "Rows \u{d7} columns \u{2731}", &mut |ui| {
                        ui.add(DragValue::new(&mut self.cfg.cols).range(1..=100));
                        ui.add(DragValue::new(&mut self.cfg.rows).range(1..=100));
                    }, "Columns \u{d7} rows. Only used when the SEM files have no stage positions: normally the grid and the row spacing are read from the pictures. Default 26 \u{d7} 39; 676 pictures are taken as 26 \u{d7} 26 (older maps).");
                    row(ui, "Marker search \u{2731}", &mut |ui| {
                        ComboBox::from_id_salt("guided").selected_text(["off", "on (recommended)"][self.cfg.guided.min(1)]).show_ui(ui, |ui| {
                            for (i, n) in ["off", "on (recommended)"].iter().enumerate() {
                                ui.selectable_value(&mut self.cfg.guided, i, *n);
                            }
                        });
                    }, "After a first rough placement every picture is searched again where a marker must be (also markers cut by the \
                        picture border). Off = only the first, whole-picture search.");
                    row(ui, "Marker threshold \u{2731}", &mut |ui| {
                        ui.add(DragValue::new(&mut self.cfg.thr).range(0.2..=0.95).speed(0.01));
                    }, "How similar (0-1) a spot must be to the marker cross. Wrong matches are rejected anyway because they do not fit the \
                        stage movement; raise it only if the log reports many rejected markers. Default 0.35.");
                    row(ui, "Seam width \u{2731}", &mut |ui| {
                        ui.add(DragValue::new(&mut self.cfg.seam).range(0.5..=40.0).speed(0.1).suffix(" \u{b5}m"));
                    }, "Width of the soft blend where two neighbouring pictures overlap in the map view.");
                    ui.checkbox(&mut self.cfg.even, "Even brightness and contrast (recommended)");
                    theme::help(ui, "Every picture gets the same background brightness and contrast: the shading of the SEM scan \
                        (dark right edge) is removed at full resolution, brightness / contrast changes between pictures are evened out \
                        and neighbours are matched where they overlap. Only re-scales the brightness, the resolution is not touched. \
                        Applied when a map is stitched (new maps); for a stitched map: drop its folder on \"Even brightness - try.bat\".");
                    ui.add_enabled_ui(!self.cfg.even, |ui| {
                        ui.checkbox(&mut self.cfg.flatfield, "Remove shading common to all pictures \u{2731}");
                    });
                    theme::help(ui, "Use when every picture has the same bright / dark corner (detector shading). Included in \"Even brightness\".");
                    ui.checkbox(&mut self.cfg.no_crop, "Keep the ragged outer border of the maps \u{2731}");
                    theme::help(ui, "Off: the map view is cut to the area that every row and column covers.");
                    ui.add_space(4.0);
                    ui.label(RichText::new("Paths").color(theme::TEXT));
                    theme::help(ui, "Found automatically. Python with numpy, opencv-python and tifffile installed.");
                    ui.label(theme::muted("Python"));
                    Self::path_row(ui, &mut self.cfg.python, false, &["exe"], "python.exe");
                    ui.label(theme::muted("stitch_sem.py (gnr_compare.py must be next to it)"));
                    Self::path_row(ui, &mut self.cfg.script, false, &["py"], "stitch_sem.py");
                    ui.label(theme::muted("Marker template"));
                    Self::path_row(ui, &mut self.cfg.template, false, &["png", "tif", "jpg"], "marker_template.png");
                    ui.label(theme::muted("New results folders are made in"));
                    if Self::path_row(ui, &mut self.cfg.results_root, true, &[], "folder for result_<chip> folders") {
                        root_changed = true;
                    }
                });
            });
        });
        ui.add_space(10.0);
        theme::card(ui, |ui| {
            ui.label(RichText::new("Learning").family(theme::sb()).size(15.0).color(theme::TEXT));
            ui.label(theme::muted("Shared learning folder"));
            if Self::path_row(ui, &mut self.cfg.shared, true, &[], "empty = learn only on this computer") {
                self.cfg.save();
            }
            theme::help(
                ui,
                "A folder all users can reach (e.g. on the group drive). Everyone's G / X decisions and corrected ends are \
                 stored there (as measurements - no pictures) and the model is trained on all of them; every GNR Finder \
                 using the folder then uses the newest model.",
            );
            theme::toggle(ui, &mut self.cfg.auto_train, "Learn automatically", theme::ACCENT)
                .on_hover_text(format!("Retrain in the background after every {AUTO_TRAIN_EVERY} new decisions or corrected ends. The list keeps its order; click the ML column for the new order."));
        });
        // not while a step runs: it writes into the current results folder
        if open_earlier && self.job.is_none() {
            self.open_earlier_results(&ctx);
        }
        if root_changed && self.job.is_none() {
            if let Some(m) = self.cfg.resolve_out() {
                self.say(&m, false);
                self.reload_results(&ctx);
            }
            self.cfg.save();
        }
    }
    /// Open an earlier comparison: its results folder sets the two maps (from compare\maps.json / compare_info.json).
    fn open_earlier_results(&mut self, ctx: &Context) {
        let mut d = rfd::FileDialog::new();
        if let Some(p) = Path::new(self.cfg.out.trim()).parent().filter(|p| p.is_dir()) {
            d = d.set_directory(p);
        }
        let Some(mut p) = d.pick_folder() else { return };
        if recorded_maps(&p.join("compare")).is_none() && recorded_maps(&p).is_some() {
            p = p.parent().map(|q| q.to_path_buf()).unwrap_or(p); // the compare folder itself was chosen
        }
        let Some((b, a)) = recorded_maps(&p.join("compare")) else {
            return self.say("This folder has no comparison (no compare\\compare_info.json). Choose a results folder such as result_ch84.", true);
        };
        // picture folder of a map folder: map_info.json "folder", else the folder above _gnr_finder_map
        let pictures = |m: &str| -> String {
            json(&Path::new(m).join("map_info.json"))
                .and_then(|j| j["folder"].as_str().map(|s| s.to_string()))
                .filter(|f| Path::new(f).is_dir())
                .or_else(|| {
                    let q = Path::new(m);
                    q.file_name()
                        .filter(|n| n.to_string_lossy().eq_ignore_ascii_case(MAP_DIR))
                        .and_then(|_| q.parent())
                        .filter(|f| f.is_dir())
                        .map(|f| f.to_string_lossy().to_string())
                })
                .unwrap_or_default()
        };
        let (pb, pa) = (pictures(&b), pictures(&a));
        if pb.is_empty() || pa.is_empty() {
            let miss = if pb.is_empty() { &b } else { &a };
            return self.say(&format!("The pictures of these results were not found ({miss}). Choose the two map folders above instead."), true);
        }
        self.cfg.before = pb;
        self.cfg.after = pa;
        self.cfg.out = p.to_string_lossy().into();
        self.cfg.save();
        self.refresh_maps();
        self.reload_results(ctx);
        self.say(&format!("Opened {}", self.cfg.out), false);
    }

    fn candidates_panel(&mut self, ui: &mut Ui) {
        let n_fl = self.cands.iter().filter(|c| c.in_flake).count();
        let n_gnr = self.cands.iter().filter(|c| c.status == 1).count();
        ui.horizontal(|ui| {
            ui.label(RichText::new("GNR candidates").family(theme::sb()).size(18.0).color(theme::TEXT));
            theme::chip(ui, format!("{}", self.visible.len()), theme::ACCENT);
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if n_gnr > 0 {
                    theme::chip(ui, format!("\u{2714} {n_gnr} GNR"), theme::GNR);
                }
                let n_rev = self.cands.iter().filter(|c| c.status != 0).count();
                let n_uns = self.cands.iter().filter(|c| c.status == 2).count();
                let n_not = self.cands.iter().filter(|c| c.status < 0).count();
                theme::chip(ui, format!("{n_rev} / {} reviewed", self.cands.len()), theme::MUTED).on_hover_text(format!(
                    "Lines marked G, X or U, of all candidates of this search\n{n_gnr} GNR (G)  \u{b7}  {n_not} not a GNR (X)  \u{b7}  {n_uns} unsure (U, not used for learning)"
                ));
            });
        });
        let _ = n_fl;
        ui.label(theme::muted(if self.cands.iter().any(|c| c.ml.is_some()) {
            "Only inside hBN flakes  \u{b7}  new since the before map  \u{b7}  sorted by the ML check (likely GNRs first)"
        } else {
            "Only inside hBN flakes  \u{b7}  new since the before map  \u{b7}  best first"
        }));
        ui.horizontal(|ui| {
            let b = Button::new(RichText::new("\u{2B07}  Export list").color(theme::MARK)).fill(Color32::TRANSPARENT).stroke(Stroke::new(1.0_f32, theme::MARK.gamma_multiply(0.5))).rounding(8.0);
            if ui.add(b).on_hover_text("Save the GNRs you marked (list + pictures) to a folder").clicked() {
                self.export_open = !self.export_open;
            }
            let lb = Button::new(RichText::new("\u{2728}  Learn from my reviews").color(theme::ACCENT)).fill(Color32::TRANSPARENT).stroke(Stroke::new(1.0_f32, theme::ACCENT.gamma_multiply(0.5))).rounding(8.0);
            let n_rev = n_gnr.min(self.cands.iter().filter(|c| c.status < 0).count());
            if ui
                .add_enabled(n_rev >= 3, lb)
                .on_hover_text("Train the ML check on your G / X decisions (needs at least 3 of each), then sort the list: likely GNRs first. Train again after every 20-50 new decisions. Nothing is deleted.")
                .clicked()
            {
                let ctx = ui.ctx().clone();
                self.enqueue(&ctx, vec![Step::Learn]);
            }
        });
        ui.horizontal(|ui| {
            let on = self.viewer.draw_mode;
            let ab = Button::new(RichText::new("\u{271A}  Add GNR   L").color(if on { Color32::WHITE } else { theme::EDIT_TEXT }))
                .fill(if on { theme::EDIT_TEXT } else { Color32::TRANSPARENT })
                .stroke(Stroke::new(1.0_f32, theme::EDIT_TEXT.gamma_multiply(0.6)))
                .rounding(8.0);
            if ui
                .add(ab)
                .on_hover_text("A GNR the search did not find: press, then drag on the map from one end of the GNR to the other (zoom in first). It is measured (marker, length, contrast, ML) and listed as M1, M2 ... marked as GNR. Esc = cancel.")
                .clicked()
            {
                self.viewer.draw_mode = !on;
            }
            let n_stale = self.cands.iter().filter(|c| c.stale()).count();
            let busy = self.job.is_some();
            let t = if n_stale > 0 { format!("\u{27F3}  Refresh ({n_stale} changed)") } else { "\u{27F3}  Refresh".to_string() };
            let col = if n_stale > 0 { theme::EDIT_TEXT } else { theme::MUTED };
            let rb = Button::new(RichText::new(t).color(if n_stale > 0 { Color32::WHITE } else { col }))
                .fill(if n_stale > 0 { theme::EDIT_TEXT } else { Color32::TRANSPARENT })
                .stroke(Stroke::new(1.0_f32, col.gamma_multiply(0.6)))
                .rounding(8.0);
            if ui
                .add_enabled(!busy, rb)
                .on_hover_text("Measure the lines you changed again: nearest marker + offset at the corrected place, length, ML value (measured on the corrected line); lines added by hand are measured completely. Takes a few seconds.")
                .clicked()
            {
                let ctx = ui.ctx().clone();
                self.enqueue(&ctx, vec![Step::Refresh]);
            }
        });
        if self.export_open {
            let n_no = self.cands.iter().filter(|c| c.status < 0).count();
            theme::card(ui, |ui| {
                ui.label(RichText::new("Export").family(theme::sb()).color(theme::TEXT));
                ui.horizontal_wrapped(|ui| {
                    ui.radio_value(&mut self.export_which, 0, format!("GNRs ({n_gnr})"));
                    ui.radio_value(&mut self.export_which, 1, format!("GNRs + not GNRs ({})", n_gnr + n_no));
                    ui.radio_value(&mut self.export_which, 2, format!("all candidates ({})", self.cands.len()));
                });
                ui.checkbox(&mut self.export_pics, "Add pictures");
                ui.add_space(2.0);
                ui.label(RichText::new("The folder will contain").color(theme::TEXT).size(12.5));
                let item = |ui: &mut Ui, on: bool, name: &str, what: &str| {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        let c = if on { theme::TEXT } else { theme::MUTED };
                        ui.label(RichText::new("\u{2022}").color(c).size(12.5));
                        ui.label(RichText::new(name).family(theme::sb()).color(c).size(12.5));
                        ui.label(RichText::new(what).color(if on { theme::HELP } else { theme::MUTED }).size(12.0));
                    });
                };
                item(ui, true, "gnr_list.csv", "\u{2013} nearest marker, offset from it (\u{b5}m), chip position, length, picture number and file");
                let p = self.export_pics;
                item(ui, p, "before | after crop", "\u{2013} of every line");
                item(ui, p, "locator picture", "\u{2013} the whole after picture, line circled, markers labelled (to find it on the chip)");
                item(ui, p, "index.html", "\u{2013} to browse them");
                if !p {
                    theme::help(ui, "(the last three only with \"Add pictures\")");
                }
                let busy = self.job.is_some();
                let none = match self.export_which {
                    0 => n_gnr == 0,
                    1 => n_gnr + n_no == 0,
                    _ => self.cands.is_empty(),
                };
                if ui.add_enabled(!busy && !none, theme::primary("Export to a folder ...", ui.available_width())).clicked() {
                    let name = format!("GNR_export_{}", date_stamp());
                    let start = self.cfg.cmp_out();
                    if let Some(dir) = rfd::FileDialog::new().set_title("Folder for the export").set_directory(&start).pick_folder() {
                        let dest = dir.join(name);
                        let which = self.export_which;
                        let pictures = self.export_pics;
                        let ctx = ui.ctx().clone();
                        self.enqueue(&ctx, vec![Step::Export { which, pictures, dest }]);
                        self.export_open = false;
                    }
                }
                if none {
                    theme::help(ui, "Nothing to export yet: mark lines with G (GNR) or X (not a GNR) first.");
                }
            });
            ui.add_space(4.0);
        }
        ui.add_space(2.0);
        let mut ch = false;
        ui.horizontal_wrapped(|ui| {
            // lines this toggle hides: found where the before map has no picture (lines added by hand are always listed)
            let n_gap = self.cands.iter().filter(|c| !c.checked && c.manual.is_none()).count();
            let label = if self.only_verified && n_gap > 0 { format!("Before map only ({n_gap} hidden)") } else { "Before map only".to_string() };
            let tip = format!(
                "On: only lines that could be compared with the before map. A line that was already there before growth is never a GNR and is dropped; \
                 where the before map has no picture (gaps between its pictures) old and new cannot be told apart, so those lines are hidden. \
                 Off: show them too (marked 'gap').\n\n{}",
                if n_gap > 0 {
                    format!("This search has {n_gap} such line(s).")
                } else if self.cfg.keep_unchecked {
                    "This search found no such lines: the toggle changes nothing here.".to_string()
                } else {
                    "This search left such lines out already (Search again with them: switch this off), so the toggle changes nothing here.".to_string()
                }
            );
            ch |= theme::toggle(ui, &mut self.only_verified, &label, theme::ACCENT).on_hover_text(tip).clicked();
            ch |= theme::toggle(ui, &mut self.hide_rejected, "Hide rejected", theme::ACCENT).clicked();
            let was = self.only_reviewed;
            ch |= theme::toggle(ui, &mut self.only_reviewed, "Reviewed only", theme::ACCENT)
                .on_hover_text("Show only the lines you already marked (G, X or U), in the list and on the map")
                .clicked();
            if self.only_reviewed && !was {
                self.hide_reviewed = false; // the two exclude each other
            }
            let was = self.hide_reviewed;
            ch |= theme::toggle(ui, &mut self.hide_reviewed, "Hide reviewed", theme::ACCENT)
                .on_hover_text("Hide every line you already marked (G, X or U). After G / X / U the next line is selected automatically.")
                .clicked();
            if self.hide_reviewed && !was {
                self.only_reviewed = false;
            }
            theme::toggle(ui, &mut self.cfg.auto_next, "Next after G / X / U", theme::ACCENT)
                .on_hover_text("After G, X or U the next line in the list is selected automatically");
            ch |= theme::toggle(ui, &mut self.only_gnr, "Only GNRs", theme::GNR)
                .on_hover_text("Show only the lines you marked as GNR (G), in the list and on the map")
                .clicked();
            // the keys, on hover only (two lines of hints took room from the list)
            theme::chip(ui, "Keys ?", theme::MUTED).on_hover_text(
                "\u{2191} \u{2193}   previous / next line\nG   GNR      X   not a GNR      U   unsure\nSpace   before / after      B   blink\n\nW A S D   move the map (Shift: faster)\nQ / E   zoom out / in\nM   line mark on / off\nH   hide / show the side panels\nL   add a GNR by hand (drag on the map), Esc = cancel\n\nDrag the end marks of the selected line to correct its ends,\nthen \u{27F3} Refresh measures it again.",
            );
        });
        if ch {
            self.update_visible();
            self.scroll_to_sel = true; // rows came or went: keep the selected line in view
        }
        // "Checked only" off: the lines the before map cannot check are only in the list if the search kept them
        if !self.only_verified && !self.cands.iter().any(|c| !c.checked && c.manual.is_none()) {
            let busy = self.job.is_some();
            // one compact line (it used to be a large box that left little room for the list)
            ui.horizontal_wrapped(|ui| {
                if self.cfg.keep_unchecked && self.job.is_none() {
                    ui.label(theme::muted("No unchecked lines in this search."));
                } else {
                    ui.label(theme::muted("Lines without a before picture are not in this search."))
                        .on_hover_text("The search leaves out lines where the before map has no picture (they cannot be checked against it). Search again to keep them: they are marked 'gap' and stay hidden while \"Before map only\" is on; your G / X decisions are kept.");
                    if ui.add_enabled(!busy, Button::new(RichText::new("Search again with them").size(12.5)).small().rounding(6.0)).clicked() {
                        self.cfg.keep_unchecked = true;
                        self.cfg.save();
                        let ctx = ui.ctx().clone();
                        self.run_all(&ctx, false);
                    }
                }
            });
            ui.add_space(2.0);
        }
        ui.add_space(2.0);
        // selected line: full-resolution crop + decision
        if let Some(i) = self.sel {
            let c = self.cands[i].clone();
            // (the full-resolution crop pictures are no longer shown: the map itself is used to look at the line)
            theme::card(ui, |ui| {
                let (_, _, lang, llen) = c.line();
                let (pm, pdx, pdy, est) = c.place();
                ui.horizontal(|ui| {
                    ui.label(RichText::new(if c.manual.is_some() { c.label() } else { format!("#{}", c.id) }).family(theme::sb()).size(17.0).color(theme::TEXT));
                    ui.label(RichText::new(format!("near {pm}")).family(theme::sb()).size(15.0).color(theme::AFTER));
                    let off = ui.label(theme::muted(format!("{pdx:+.1} / {pdy:+.1} \u{b5}m{}", if est { " *" } else { "" })));
                    if est {
                        off.on_hover_text("Estimated: the line was changed and not measured again yet. Press \u{27F3} Refresh.");
                    }
                    if c.manual.is_some() {
                        theme::chip(ui, "added by hand", theme::EDIT_TEXT)
                            .on_hover_text("You added this GNR (Add GNR). Drag its end marks to move its ends; \"Delete line\" removes it.");
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    if c.adj.is_some() {
                        theme::chip(ui, format!("{:.1} \u{b5}m long  (found {:.1})", llen, c.length_um), theme::EDIT_TEXT)
                            .on_hover_text("You corrected the ends of this line on the map. Saved in review.csv; used for learning and in the export.");
                    } else if c.fit.is_some() && (llen - c.length_um).abs() > 0.05 {
                        theme::chip(ui, format!("{:.1} \u{b5}m long  (fitted, found {:.1})", llen, c.length_um), theme::TEXT)
                            .on_hover_text("The ends were fitted by the rule learned from the ends you (and your colleagues) corrected. Still wrong? Drag the end marks.");
                    } else {
                        theme::chip(ui, format!("{:.1} \u{b5}m long", c.length_um), theme::TEXT)
                            .on_hover_text("Wrong length or place? Drag the two end marks of the line on the map (zoom in first).");
                    }
                    theme::chip(ui, format!("{:.0}\u{b0}", lang), theme::TEXT);
                    theme::chip(ui, format!("{:.1}\u{3c3}", c.after_sigma), theme::TEXT);
                    match (c.checked, c.before_strength) {
                        (true, Some(b)) => theme::chip(ui, format!("before: {:.0} %", b * 100.0), if b < 0.15 { theme::OK } else { theme::WARN }),
                        _ => theme::chip(ui, "not imaged before", theme::UNCHECKED),
                    };
                    if let Some(p) = c.pair_with {
                        theme::chip(ui, format!("pair \u{2194} #{p}"), theme::AFTER);
                    }
                    if c.aligned {
                        theme::chip(ui, "\u{2225} aligned with a GNR", theme::OK);
                    }
                    if let Some(m) = c.ml {
                        if c.ml_unlikely {
                            theme::chip(ui, format!("ML {:.0} % \u{b7} unlikely", m * 100.0), theme::UNCHECKED);
                        } else {
                            theme::chip(ui, format!("ML {:.0} %", m * 100.0), theme::OK);
                        }
                    }
                });
                ui.horizontal(|ui| {
                    let w = (ui.available_width() - 24.0) / 4.0;
                    let mk = |t: &str, on: bool, col: Color32| {
                        Button::new(RichText::new(t).color(if on { Color32::BLACK } else { col }).family(theme::sb()))
                            .fill(if on { col } else { Color32::TRANSPARENT })
                            .stroke(Stroke::new(1.0_f32, col.gamma_multiply(0.6)))
                            .rounding(8.0)
                            .min_size(vec2(w, 30.0))
                    };
                    if ui.add(mk("\u{2714}  GNR   G", c.status == 1, theme::GNR)).clicked() {
                        self.set_status(1);
                    }
                    if ui.add(mk("\u{2716}  Not   X", c.status < 0, theme::MUTED)).clicked() {
                        self.set_status(-1);
                    }
                    if ui
                        .add(mk("?  Unsure   U", c.status == 2, theme::ACCENT))
                        .on_hover_text("Not sure yet: counts as reviewed (Hide reviewed hides it), but it is not used for learning.")
                        .clicked()
                    {
                        self.set_status(2);
                    }
                    let pair_btn = Button::new(RichText::new(c.pair_with.map_or("no pair".to_string(), |p| format!("\u{2192}  #{p}"))).color(theme::MUTED))
                        .fill(Color32::TRANSPARENT)
                        .stroke(Stroke::new(1.0_f32, theme::STROKE))
                        .rounding(8.0)
                        .min_size(vec2(w, 30.0));
                    if ui.add_enabled(c.pair_with.is_some(), pair_btn).on_hover_text("Go to the parallel partner GNR").clicked() {
                        if let Some(k) = c.pair_with.and_then(|p| self.cands.iter().position(|x| x.id == p)) {
                            self.select(Some(k));
                        }
                    }
                });
                if c.stale() {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Changed - not measured again yet.").color(theme::EDIT_TEXT).size(12.5));
                        if ui
                            .add_enabled(self.job.is_none(), Button::new(RichText::new("\u{27F3} Refresh").size(12.5)).small().rounding(6.0))
                            .on_hover_text("Measure the changed lines again (marker, offset, ML value)")
                            .clicked()
                        {
                            let ctx = ui.ctx().clone();
                            self.enqueue(&ctx, vec![Step::Refresh]);
                        }
                    });
                }
                if c.manual.is_some() {
                    ui.horizontal(|ui| {
                        ui.label(theme::muted("Ends not right? Drag the two end marks on the map."));
                        if ui.small_button("Delete line").on_hover_text("Remove this line added by hand").clicked() {
                            let ctx = ui.ctx().clone();
                            self.delete_manual(&ctx);
                        }
                    });
                } else if c.adj.is_some() {
                    ui.horizontal(|ui| {
                        ui.label(theme::muted("Line ends corrected by hand."));
                        if ui.small_button("Reset line").on_hover_text("Back to the line as the search found it").clicked() {
                            self.reset_edit();
                        }
                    });
                } else {
                    ui.label(theme::muted("Ends not right? Drag the two end marks on the map."));
                }
            });
            ui.add_space(6.0);
        }
        // table
        let row_h = 26.0;
        if self.sel.is_none() {
            theme::card(ui, |ui| {
                ui.label(RichText::new("Click a GNR candidate in the list or on the map").family(theme::sb()).color(theme::TEXT));
                ui.label(theme::muted("or press \u{2193} (\u{2191} \u{2193} go through the list). You get a full-resolution before | after crop and can mark it as GNR (G) or not (X)."));
            });
            ui.add_space(6.0);
        }
        let cols = [10.0_f32, 30.0, 78.0, 136.0, 254.0, 326.0, 376.0];
        let has_ml = self.cands.iter().any(|c| c.ml.is_some());
        // column headers: click to sort, click again to reverse
        {
            let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 22.0), Sense::hover());
            let heads: [(usize, &str, u8); 6] =
                [(1, "#", 1), (2, "Marker", 2), (3, "Offset (\u{b5}m)", 0), (4, "Length", 3), (5, if has_ml { "ML" } else { "Score" }, 4), (6, "", 0)];
            let mut clicked_key = None;
            for (k, (ci, t, key)) in heads.iter().enumerate() {
                let x0 = r.left() + cols[*ci];
                let x1 = if k + 1 < heads.len() { r.left() + cols[heads[k + 1].0] } else { r.right() };
                let mut col = theme::MUTED;
                let mut txt = t.to_string();
                if *key > 0 {
                    let cell = Rect::from_min_max(pos2(x0 - 4.0, r.top()), pos2(x1 - 4.0, r.bottom()));
                    let resp = ui.interact(cell, ui.id().with(("sort_head", k)), Sense::click()).on_hover_text("Click to sort, click again to reverse");
                    if resp.hovered() {
                        col = theme::ACCENT;
                    }
                    if resp.clicked() {
                        clicked_key = Some(*key);
                    }
                    if self.sort_key == *key {
                        txt += if self.sort_desc { " \u{2193}" } else { " \u{2191}" };
                        col = theme::ACCENT;
                    }
                }
                ui.painter().text(pos2(x0, r.center().y), Align2::LEFT_CENTER, txt, FontId::new(12.0, theme::sb()), col);
            }
            ui.painter().line_segment([r.left_bottom(), r.right_bottom()], Stroke::new(1.0_f32, theme::STROKE));
            if let Some(k) = clicked_key {
                if self.sort_key == k {
                    self.sort_desc = !self.sort_desc;
                } else {
                    self.sort_key = k;
                    self.sort_desc = k == 4; // ML / score: highest first; number, marker, length: ascending
                }
                self.update_visible();
                self.scroll_top = true; // new order: start at the top of the list
            }
        }
        let n = self.visible.len();
        let sel_pos = self.sel.and_then(|s| self.visible.iter().position(|&v| v == s));
        let mut scroll = ScrollArea::vertical().auto_shrink([false, false]).id_salt("cands");
        if self.scroll_top {
            scroll = scroll.vertical_scroll_offset(0.0);
            self.scroll_top = false;
            self.scroll_to_sel = false;
        } else if self.scroll_to_sel {
            // scroll only if the selected row is not visible (keyboard, map, G / X / U); one row of context
            if let Some(p) = sel_pos {
                let (off, h) = self.list_view;
                let top = p as f32 * row_h;
                if h <= 0.0 || top < off {
                    scroll = scroll.vertical_scroll_offset((top - row_h).max(0.0));
                } else if top + row_h > off + h {
                    scroll = scroll.vertical_scroll_offset((top + 2.0 * row_h - h).max(0.0));
                }
            }
            self.scroll_to_sel = false;
            self.scroll_to_sel_rows = true; // and fine-tune once the row is drawn
        }
        let mut clicked = None;
        // rows are exactly row_h apart: the scroll area must count with the same spacing (it used to add the normal
        // item spacing of 7 px per row, so it thought the rows were further down -> the list did not follow ↑ ↓)
        let sp_y = ui.spacing().item_spacing.y;
        ui.spacing_mut().item_spacing.y = 0.0;
        let sel_scroll = self.scroll_to_sel_rows;
        self.scroll_to_sel_rows = false;
        let out = scroll.show_rows(ui, row_h, n, |ui, range| {
            ui.spacing_mut().item_spacing.y = 0.0;
            for k in range {
                let i = self.visible[k];
                let c = &self.cands[i];
                let (r, resp) = ui.allocate_exact_size(vec2(ui.available_width(), row_h), Sense::click());
                let p = ui.painter();
                let selected = Some(i) == self.sel;
                if selected && sel_scroll {
                    // with one row of room above / below, so the next line is visible too
                    ui.scroll_to_rect(r.expand2(vec2(0.0, row_h)), None);
                }
                let bg = if selected {
                    Color32::from_rgba_unmultiplied(118, 84, 168, 62)
                } else if resp.hovered() {
                    theme::CARD_HI
                } else if k % 2 == 1 {
                    theme::ROW_ALT
                } else {
                    Color32::TRANSPARENT
                };
                p.rect_filled(r, 5.0, bg);
                if selected {
                    // the line shown on the map: tinted, outlined, thick bar on the left, bold text
                    p.rect_stroke(r.shrink(0.5), 5.0, Stroke::new(1.5_f32, theme::ACCENT));
                    p.rect_filled(Rect::from_min_size(r.min + vec2(0.0, 3.0), vec2(5.0, row_h - 6.0)), 2.5, theme::ACCENT);
                }
                let y = r.center().y;
                let dot = pos2(r.left() + cols[0] + 4.0, y);
                match c.status {
                    1 => {
                        p.circle_filled(dot, 4.5, theme::GNR);
                    }
                    -1 => {
                        p.line_segment([dot - vec2(3.5, 3.5), dot + vec2(3.5, 3.5)], Stroke::new(1.6_f32, theme::MUTED));
                        p.line_segment([dot + vec2(-3.5, 3.5), dot + vec2(3.5, -3.5)], Stroke::new(1.6_f32, theme::MUTED));
                    }
                    2 => {
                        p.text(dot, Align2::CENTER_CENTER, "?", FontId::new(13.0, theme::sb()), theme::ACCENT);
                    }
                    _ => {
                        p.circle_stroke(dot, 4.0, Stroke::new(1.4_f32, if c.checked { theme::ACCENT } else { theme::UNCHECKED }));
                    }
                }
                let dim = c.status < 0 && !selected;
                let tc = if dim { theme::MUTED } else { theme::TEXT };
                let mono = FontId::monospace(if selected { 13.0 } else { 12.5 });
                let idc = if c.manual.is_some() { theme::EDIT_TEXT } else if selected { theme::TEXT } else { theme::MUTED };
                p.text(pos2(r.left() + cols[1], y), Align2::LEFT_CENTER, c.label(), mono.clone(), idc);
                let (pm, pdx, pdy, est) = c.place();
                let pc = if est { theme::EDIT_TEXT } else { tc };
                p.text(pos2(r.left() + cols[2], y - 1.0), Align2::LEFT_CENTER, &pm, FontId::new(13.5, theme::sb()), pc);
                p.text(pos2(r.left() + cols[3], y), Align2::LEFT_CENTER, format!("{pdx:+6.1} {pdy:+6.1}"), mono.clone(), pc);
                match (c.adj, c.fit) {
                    (Some(a), _) => p.text(pos2(r.left() + cols[4], y), Align2::LEFT_CENTER, format!("{:5.1} \u{b5}m*", a[3]), mono.clone(), theme::EDIT_TEXT),
                    (None, Some(f)) => p.text(pos2(r.left() + cols[4], y), Align2::LEFT_CENTER, format!("{:5.1} \u{b5}m", f[3]), mono.clone(), tc),
                    _ => p.text(pos2(r.left() + cols[4], y), Align2::LEFT_CENTER, format!("{:5.1} \u{b5}m", c.length_um), mono.clone(), tc),
                };
                match c.ml {
                    Some(m) => p.text(pos2(r.left() + cols[5], y), Align2::LEFT_CENTER, format!("{:3.0} %", m * 100.0), mono, if c.ml_unlikely { theme::UNCHECKED } else { theme::OK }),
                    None => p.text(pos2(r.left() + cols[5], y), Align2::LEFT_CENTER, format!("{:5.0}", c.score), mono, theme::MUTED),
                };
                let mut x = r.left() + cols[6];
                for (t, col, on) in [
                    ("hand", theme::EDIT_TEXT, c.manual.is_some()),
                    ("changed", theme::EDIT_TEXT, c.stale()),
                    ("pair", theme::AFTER, c.pair_with.is_some()),
                    ("gap", theme::UNCHECKED, !c.checked),
                ] {
                    if on {
                        let g = p.layout_no_wrap(t.to_string(), FontId::proportional(11.5), col);
                        let br = Rect::from_min_size(pos2(x, y - 9.0), g.size() + vec2(10.0, 4.0));
                        p.rect_filled(br, 8.0, col.gamma_multiply(0.15));
                        p.galley(br.min + vec2(5.0, 2.0), g, col);
                        x += br.width() + 4.0;
                    }
                }
                if resp.clicked() {
                    clicked = Some(i);
                }
            }
        });
        ui.spacing_mut().item_spacing.y = sp_y;
        self.list_view = (out.state.offset.y, out.inner_rect.height());
        if let Some(i) = clicked {
            self.select(Some(i));
            self.scroll_to_sel = false; // clicked row is in view: the list stays where it is
        }
    }

    fn picker_ui(&mut self, ui: &mut Ui) {
        let busy = self.job.is_some();
        let mut close = false;
        let mut save = false;
        let mut again = false;
        let ctx = ui.ctx().clone();
        let Some(p) = self.picker.as_mut() else { return };
        match p.state {
            PickState::Select => {
                let Some(tex) = &p.tex else { return };
                ui.heading(format!("Draw a tight box around ONE marker (upper-left part of picture 1 of the {} map)", p.map.name()));
                ui.label("Click and drag. Choose a marker that is fully visible. Release, then press 'Save as template'.");
                let avail = ui.available_size() - vec2(0.0, 60.0);
                let n = tex.size_vec2();
                let f = (avail.x / n.x).min(avail.y / n.y).max(0.1);
                let (rect, resp) = ui.allocate_exact_size(n * f, Sense::drag());
                ui.painter().image(tex.id(), rect, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
                let to_img = |pt: Pos2| ((pt - rect.min) / f).to_pos2();
                if resp.drag_started() {
                    p.drag_start = resp.interact_pointer_pos().map(to_img);
                }
                if resp.dragged() {
                    if let (Some(a), Some(b)) = (p.drag_start, resp.interact_pointer_pos().map(to_img)) {
                        let r = Rect::from_two_pos(a, b);
                        p.sel = Some(Rect::from_min_max(pos2(r.min.x.max(0.0), r.min.y.max(0.0)), pos2(r.max.x.min(n.x), r.max.y.min(n.y))));
                    }
                }
                if let Some(s) = p.sel {
                    let sr = Rect::from_min_max(rect.min + s.min.to_vec2() * f, rect.min + s.max.to_vec2() * f);
                    ui.painter().rect_stroke(sr, 0.0, Stroke::new(2.0_f32, theme::AFTER));
                }
                ui.horizontal(|ui| {
                    let ok = p.sel.map_or(false, |s| s.width() >= 8.0 && s.height() >= 8.0);
                    if let Some(s) = p.sel {
                        ui.label(format!("Selection {:.0} x {:.0} px", s.width(), s.height()));
                    }
                    if ui.add_enabled(ok && !busy, Button::new(RichText::new("Save as template").strong())).clicked() {
                        save = true;
                    }
                    if ui.button("Cancel").clicked() {
                        close = true;
                    }
                });
            }
            PickState::Checking => {
                ui.add_space(40.0);
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.heading(format!("Checking marker detection in picture {} of the {} map ...", p.picture, p.map.name()));
                });
            }
            PickState::Review => {
                ui.heading(format!("Picture {} ({} map): do the red boxes sit on real markers?", p.picture, p.map.name()));
                ui.label("Red boxes = detections, number = match score. Every marker in the picture should be boxed, and nothing else.");
                if let Some(t) = &p.review {
                    let avail = ui.available_size() - vec2(0.0, 60.0);
                    let s = t.size_vec2();
                    let f = (avail.x / s.x).min(avail.y / s.y);
                    ui.add(egui::Image::new(egui::load::SizedTexture::new(t.id(), s * f)));
                } else {
                    ui.colored_label(theme::ERR, "debug_markers.png could not be read - see the log.");
                }
                ui.horizontal(|ui| {
                    let label = if p.tex.is_some() { "Looks right - use it" } else { "Close" };
                    if ui.add(Button::new(RichText::new(label).strong().color(theme::PRIMARY_TEXT)).fill(theme::PRIMARY)).clicked() {
                        close = true;
                    }
                    if ui.button("Pick marker again").clicked() {
                        again = true;
                    }
                });
            }
        }
        let map = p.map;
        if again {
            if p.tex.is_some() {
                p.state = PickState::Select;
                p.sel = None;
            } else {
                self.picker = None;
                self.open_picker(&ctx, map);
                return;
            }
        }
        if close {
            let was_pick = p.tex.is_some();
            self.picker = None;
            self.tmpl_path.clear();
            if was_pick {
                self.say("Template ready. If maps were stitched with the old template, use 'Stitch both again'.", false);
            }
        }
        if save {
            if let Some(p) = self.picker.as_mut() {
                p.state = PickState::Checking;
            }
            self.enqueue(&ctx, vec![Step::CropTemplate(map)]);
            if self.job.is_none() {
                if let Some(p) = self.picker.as_mut() {
                    p.state = PickState::Select;
                }
            }
        }
    }

    fn keyboard(&mut self, ctx: &Context) {
        if ctx.wants_keyboard_input() || self.picker.is_some() {
            self.viewer.set_keys(Vec2::ZERO, 0.0);
            return;
        }
        let (add, esc) = ctx.input_mut(|i| (i.consume_key(Modifiers::NONE, Key::L), i.consume_key(Modifiers::NONE, Key::Escape)));
        if add && !self.cands.is_empty() {
            self.viewer.draw_mode = !self.viewer.draw_mode;
        }
        if esc {
            self.viewer.draw_mode = false;
        }
        let (next, prev, g, x, u, space, b, h, m, pan, zoom) = ctx.input_mut(|i| {
            // arrow keys go through the list; they are taken here so no button or list grabs them
            let mut next = false;
            let mut prev = false;
            for k in [Key::ArrowDown, Key::ArrowRight, Key::PageDown, Key::N] {
                while i.consume_key(Modifiers::NONE, k) {
                    next = true;
                }
            }
            for k in [Key::ArrowUp, Key::ArrowLeft, Key::PageUp, Key::P] {
                while i.consume_key(Modifiers::NONE, k) {
                    prev = true;
                }
            }
            // W A S D (held) glide over the map, Shift = 3x faster; Q / E zoom out / in. Ctrl / Alt combinations
            // (Ctrl+S, Ctrl+A ...) are left alone.
            let mut pan = Vec2::ZERO;
            let mut zoom = 0.0;
            if !i.modifiers.ctrl && !i.modifiers.alt && !i.modifiers.command {
                if i.key_down(Key::A) {
                    pan.x -= 1.0;
                }
                if i.key_down(Key::D) {
                    pan.x += 1.0;
                }
                if i.key_down(Key::W) {
                    pan.y -= 1.0;
                }
                if i.key_down(Key::S) {
                    pan.y += 1.0;
                }
                if pan != Vec2::ZERO {
                    pan = pan.normalized() * if i.modifiers.shift { 3.0 } else { 1.0 };
                }
                if i.key_down(Key::E) {
                    zoom += 1.0;
                }
                if i.key_down(Key::Q) {
                    zoom -= 1.0;
                }
            }
            (
                next,
                prev,
                i.key_pressed(Key::G),
                i.key_pressed(Key::X),
                i.key_pressed(Key::U),
                i.consume_key(Modifiers::NONE, Key::Space), // taken, so a button clicked before is not pressed again
                i.key_pressed(Key::B),
                i.key_pressed(Key::H),
                i.key_pressed(Key::M),
                pan,
                zoom,
            )
        });
        self.viewer.set_keys(pan, zoom);
        if next {
            self.step_sel(1);
        }
        if prev {
            self.step_sel(-1);
        }
        if g {
            self.set_status(1);
        }
        if x {
            self.set_status(-1);
        }
        if u {
            self.set_status(2);
        }
        if space && self.viewer.n_layers() > 1 {
            self.blink = false;
            self.viewer.active = 1 - self.viewer.active.min(1);
        }
        if b && self.viewer.n_layers() > 1 {
            self.blink = !self.blink;
        }
        if m {
            self.viewer.show_sel_mark = !self.viewer.show_sel_mark;
        }
        if h {
            // both open -> hide both (map on the whole window); otherwise show both
            let show = !(self.cfg.left_open && self.cfg.right_open);
            self.cfg.left_open = show;
            self.cfg.right_open = show;
        }
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &Context, _f: &mut eframe::Frame) {
        std::env::set_var("GNR_FINDER_SHARED", self.cfg.shared.trim());
        if self.review_dirty && self.job.is_none() && self.queue.is_empty() {
            self.review_dirty = false;
            self.maybe_auto_train(ctx);
        }
        // fill the screen once the window exists (more reliable on Windows than only at creation)
        // (Windows shows the window only after the first frames: ask again until it is really maximized, at most ~2 s)
        if self.start_frames < 120 {
            self.start_frames += 1;
            let maxed = ctx.input(|i| i.viewport().maximized).unwrap_or(false);
            if maxed {
                self.start_frames = 120;
            } else {
                if self.start_frames % 10 == 3 {
                    ctx.send_viewport_cmd(ViewportCommand::Maximized(true));
                }
                ctx.request_repaint_after(Duration::from_millis(16));
            }
        }
        self.poll_job(ctx);
        self.refresh_if_changed();
        if self.job.is_some() {
            ctx.request_repaint_after(Duration::from_millis(150));
        }
        self.keyboard(ctx);
        if self.blink && self.viewer.n_layers() > 1 {
            if self.blink_t.elapsed() > Duration::from_millis(650) {
                self.viewer.active = 1 - self.viewer.active.min(1);
                self.blink_t = Instant::now();
            }
            ctx.request_repaint_after(Duration::from_millis(60));
        }
        // header bar
        TopBottomPanel::top("top")
            .frame(Frame::none().fill(theme::LOGO_BG).inner_margin(Margin::symmetric(14.0, 6.0)).stroke(Stroke::new(1.0_f32, theme::STROKE)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    theme::banner(ui, 46.0);
                    ui.add_space(10.0);
                    let (r, _) = ui.allocate_exact_size(vec2(1.0, 30.0), Sense::hover());
                    ui.painter().rect_filled(r, 0.0, theme::ACCENT.gamma_multiply(0.45));
                    ui.add_space(10.0);
                    ui.label(RichText::new("Stitch SEM maps  \u{b7}  find graphene nanoribbons").color(theme::MINT).size(13.5));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let lb = Button::new(RichText::new(if self.log_open { "Hide log" } else { "Log" }).color(theme::TEXT)).rounding(8.0);
                        if ui.add(lb).clicked() {
                            self.log_open = !self.log_open;
                        }
                        if ui.add(Button::new("Open results folder").rounding(8.0)).clicked() {
                            open_path(Path::new(&self.cfg.out));
                        }
                        ui.add_space(8.0);
                        // status pill
                        let (txt, col) = if let Some(j) = &self.job {
                            let st = j.step.stages();
                            let frac = ((j.stages.min(st.len()) as f32 + j.sub) / st.len() as f32).min(1.0);
                            let head = if self.queue_total > 1 { format!("{}/{}  ", self.queue_done + 1, self.queue_total) } else { String::new() };
                            (format!("{head}{}  {:.0} %", j.step.title(), frac * 100.0), Color32::from_rgb(214, 196, 240))
                        } else if self.status.1 {
                            ("Error - see the left panel / Log".to_string(), Color32::from_rgb(255, 160, 160))
                        } else {
                            ("Ready".to_string(), theme::MINT)
                        };
                        Frame::none().fill(col.gamma_multiply(0.18)).rounding(14.0).inner_margin(Margin::symmetric(12.0, 5.0)).show(ui, |ui| {
                            ui.horizontal(|ui| {
                                if self.job.is_some() {
                                    ui.add(Spinner::new().size(13.0).color(col));
                                } else {
                                    let (r, _) = ui.allocate_exact_size(vec2(8.0, 14.0), Sense::hover());
                                    ui.painter().circle_filled(r.center(), 3.5, col);
                                }
                                ui.label(RichText::new(txt).color(col).size(13.0));
                            });
                        });
                    });
                });
            });
        SidePanel::left("side")
            .frame(Frame::none().fill(theme::PANEL).inner_margin(Margin::same(12.0)))
            .resizable(true)
            .default_width(400.0)
            .width_range(340.0..=620.0)
            .show_animated(ctx, self.cfg.left_open, |ui| {
                ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| self.side(ui));
            });
        let has_list = !self.cands.is_empty() && self.picker.is_none();
        SidePanel::right("cands")
            .frame(Frame::none().fill(theme::PANEL).inner_margin(Margin::same(12.0)))
            .resizable(true)
            .default_width(500.0)
            .width_range(400.0..=760.0)
            .show_animated(ctx, has_list && self.cfg.right_open, |ui| self.candidates_panel(ui));
        TopBottomPanel::bottom("log")
            .frame(Frame::none().fill(theme::BG).inner_margin(Margin::symmetric(12.0, 8.0)).stroke(Stroke::new(1.0_f32, theme::STROKE)))
            .resizable(true)
            .default_height(150.0)
            .show_animated(ctx, self.log_open, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Log").family(theme::sb()).color(theme::TEXT));
                    if ui.small_button("Clear").clicked() {
                        self.log.clear();
                    }
                    if ui.small_button("Copy").clicked() {
                        ui.ctx().copy_text(self.log.join("\n"));
                    }
                });
                ScrollArea::vertical().stick_to_bottom(true).auto_shrink([false, false]).show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 1.0;
                    for l in &self.log {
                        let low = l.to_lowercase();
                        let c = if low.contains("error") || low.contains("traceback") || low.contains("!!") {
                            theme::ERR
                        } else if low.contains("warn") {
                            theme::WARN
                        } else if l.starts_with("> ") {
                            theme::ACCENT
                        } else {
                            theme::MUTED
                        };
                        ui.label(RichText::new(l).monospace().size(12.0).color(c));
                    }
                });
            });
        CentralPanel::default().frame(Frame::none().fill(theme::BG)).show(ctx, |ui| {
            if self.picker.is_some() {
                Frame::none().inner_margin(16.0).show(ui, |ui| self.picker_ui(ui));
                return;
            }
            let busy = self.job.is_some();
            // map toolbar
            Frame::none().fill(theme::PANEL).inner_margin(Margin::symmetric(12.0, 7.0)).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if !self.cands.is_empty() {
                        let (t, tip) = if self.cfg.right_open {
                            ("\u{bb}", "Hide the candidate list (H hides / shows both panels)")
                        } else {
                            ("Candidates  \u{ab}", "Show the candidate list (H)")
                        };
                        if ui.add(Button::new(RichText::new(t).color(theme::TEXT)).rounding(8.0)).on_hover_text(tip).clicked() {
                            self.cfg.right_open = !self.cfg.right_open;
                        }
                    }
                    // a narrow window: the toolbar scrolls sideways (Shift + wheel) instead of pushing the map wider than
                    // its space (the map then went on under the right panel)
                    ScrollArea::horizontal().id_salt("map_bar").scroll_bar_visibility(scroll_area::ScrollBarVisibility::AlwaysHidden).show(ui, |ui| {
                    ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    let (t, tip) = if self.cfg.left_open {
                        ("\u{ab}", "Hide the left panel (H hides / shows both panels)")
                    } else {
                        ("\u{bb}  Maps & settings", "Show the left panel (H)")
                    };
                    if ui.add(Button::new(RichText::new(t).color(theme::TEXT)).rounding(8.0)).on_hover_text(tip).clicked() {
                        self.cfg.left_open = !self.cfg.left_open;
                    }
                    ui.add_space(4.0);
                    if self.viewer.n_layers() > 1 {
                        let mut a = self.viewer.active.min(1);
                        // buttons in time order: Before | After (layer 0 of the viewer is the after map)
                        let mut k = 1 - a;
                        if theme::segmented(ui, &mut k, &["Before", "After"], Some(&[theme::BEFORE, theme::AFTER]), false) {
                            self.blink = false;
                            a = 1 - k;
                            self.viewer.active = a;
                        }
                        theme::toggle(ui, &mut self.blink, "Blink", theme::ACCENT).on_hover_text("Switch between before and after automatically (B). Space switches once.");
                        ui.add_space(4.0);
                    } else {
                        let bm = self.cfg.map_out(MapId::Before).join("mosaic.tif").exists();
                        let am = self.cfg.map_out(MapId::After).join("mosaic.tif").exists();
                        if bm && am {
                            let mut k = if self.solo_before { 0 } else { 1 };
                            if theme::segmented(ui, &mut k, &["Before", "After"], Some(&[theme::BEFORE, theme::AFTER]), false) {
                                self.show_single(ctx, k == 0);
                            }
                            ui.add_enabled_ui(false, |ui| {
                                let mut off = false;
                                theme::toggle(ui, &mut off, "Blink", theme::ACCENT);
                            })
                            .response
                            .on_hover_text("Blink needs the two maps exactly on top of each other: it works after \"Find new GNRs\" (the before map is then aligned onto the after map, pixel by pixel).");
                            ui.add_space(4.0);
                        }
                    }
                    if ui.add(Button::new("Fit").rounding(8.0)).on_hover_text("Whole map (or double-click the map)").clicked() {
                        self.viewer.fit();
                    }
                    if ui.add(Button::new("1:1").rounding(8.0)).on_hover_text("One map pixel = one screen pixel").clicked() {
                        self.viewer.actual_size();
                    }
                    ui.add_space(4.0);
                    if !self.cands.is_empty() {
                        theme::toggle(ui, &mut self.viewer.show_cands, "GNRs", theme::AFTER).on_hover_text("Show the GNR candidates on the map (the best 40 in view)");
                        theme::toggle(ui, &mut self.viewer.show_sel_mark, "Line mark", theme::AFTER)
                            .on_hover_text("Marks at the two ends of the selected line (M). Off: look at the line without any marking.");
                        theme::toggle(ui, &mut self.viewer.draw_mode, "\u{271A} Add GNR", theme::EDIT_TEXT)
                            .on_hover_text("Add a GNR the search did not find (L): drag on the map from one end to the other. Esc = cancel.");
                    }
                    theme::toggle(ui, &mut self.viewer.show_markers, "Labels", theme::OK).on_hover_text("Marker labels (AA ... ZZ)");
                    if !self.viewer.markers.is_empty() {
                        let r = ui.add(TextEdit::singleline(&mut self.goto).hint_text("Go to AB").desired_width(64.0).margin(vec2(6.0, 4.0)));
                        let r = r.on_hover_text("Type a marker (e.g. KM) and press Enter: the map goes there");
                        if r.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                            match self.viewer.marker_pos(&self.goto) {
                                Some(p) => {
                                    self.viewer.goto(p.x, p.y, 450.0);
                                    self.viewer.show_markers = true;
                                    self.goto.clear();
                                }
                                None => {
                                    let g = self.goto.trim().to_uppercase();
                                    self.say(&format!("No marker \"{g}\" on this map."), false);
                                }
                            }
                        }
                    }
                    let need = self.viewer.needs_cache();
                    if !need.is_empty() && ui.add_enabled(!busy, Button::new("Build zoom cache").rounding(8.0)).clicked() {
                        self.enqueue(ctx, need.into_iter().map(Step::ViewCache).collect());
                    }
                    });
                    });
                });
                });
            });
            self.viewer.ui(ui);
            if let Some((k, a, b)) = self.viewer.edit_done.take() {
                self.apply_edit(k, a, b);
            }
            if let Some((a, b)) = self.viewer.draw_done.take() {
                self.add_manual(ctx, a, b);
            }
            if self.cands.is_empty() {
                self.viewer.draw_mode = false; // lines can only be added to a comparison
            }
            if let Some(k) = self.viewer.clicked_cand {
                if let Some(&i) = self.visible.get(k) {
                    self.select(Some(i));
                }
            }
        });
    }
    fn clear_color(&self, _v: &egui::Visuals) -> [f32; 4] {
        egui::Rgba::from(theme::PANEL).to_array()
    }
    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.cfg.save();
        if self.job.is_some() {
            self.stop();
            std::thread::sleep(Duration::from_millis(300));
            for d in [self.cfg.map_out(MapId::Before), self.cfg.map_out(MapId::After), self.cfg.cmp_out()] {
                cleanup_raw(&d);
            }
        }
    }
}

fn main() -> eframe::Result {
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 3 && args[1] == "--selftest" {
        match viewer::selftest(Path::new(&args[2])) {
            Ok(s) => println!("OK {s}"),
            Err(e) => {
                println!("FAIL {e}");
                std::process::exit(1);
            }
        }
        return Ok(());
    }
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            // smaller than any laptop screen, then maximized (a 1500 x 900 start window was bigger than some
            // screens, and Windows does not always apply "maximized" at creation -> window larger than the screen)
            .with_inner_size([1200.0, 740.0])
            .with_position([30.0, 30.0])
            .with_min_inner_size([900.0, 600.0])
            .with_maximized(true)
            .with_icon(std::sync::Arc::new(theme::icon()))
            .with_title("GNR Finder"),
        ..Default::default()
    };
    eframe::run_native("GNR Finder", opts, Box::new(|cc| Ok(Box::new(App::new(cc)))))
}

#[cfg(test)]
mod results_folder_tests {
    use super::*;
    #[test]
    fn names() {
        assert_eq!(results_name("/x/Ch84_lineinteg8", "/x/Ch84_after_li8"), "result_ch84");
        assert_eq!(results_name("/x/Ch88_lineinteg8/", "/x/Ch88_after_li8"), "result_ch88");
        assert_eq!(results_name("/x/Ch84_lineinteg8", "/x/Ch86_after_li8"), "result_Ch84_lineinteg8 vs Ch86_after_li8");
        assert_eq!(results_name("/x/before", "/x/after"), "result_before vs after");
        assert_eq!(results_name("", "/x/Ch61_after"), "result_Ch61_after");
        assert_eq!(results_name("/x/chip 61 before", "/x/chip 61 after"), "result_chip 61");
    }
    #[test]
    fn maps() {
        assert!(same_map("/nowhere/Ch84_lineinteg8/_gnr_finder_map", Path::new("/moved/Ch84_lineinteg8/_gnr_finder_map")));
        assert!(!same_map("/nowhere/Ch84_lineinteg8/_gnr_finder_map", Path::new("/moved/Ch86_lineinteg8/_gnr_finder_map")));
    }
    fn mk(d: &Path, before: &str, after: &str, review: bool) {
        std::fs::create_dir_all(d.join("compare")).unwrap();
        let j = serde_json::json!({"before": before, "after": after});
        std::fs::write(d.join("compare").join("compare_info.json"), j.to_string()).unwrap();
        if review {
            std::fs::write(d.join("compare").join("review.csv"), "x").unwrap();
        }
    }
    #[test]
    fn resolve() {
        let t = std::env::temp_dir().join(format!("gnr_results_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&t);
        let pics = t.join("pics");
        for n in ["Ch84_lineinteg8", "Ch84_after_li8", "Ch86_lineinteg8", "Ch86_after_li8", "Ch61_lineinteg8", "Ch61_after_li8"] {
            std::fs::create_dir_all(pics.join(n)).unwrap();
        }
        let m = |n: &str| pics.join(n).join(MAP_DIR).to_string_lossy().to_string();
        let root = t.join("root");
        // legacy layout: Ch84 results in result_even_brightness, a Ch86 run sitting in result_ch84 by mistake
        mk(&root.join("result_even_brightness"), &m("Ch84_lineinteg8"), &m("Ch84_after_li8"), true);
        mk(&root.join("result_ch84"), &m("Ch86_lineinteg8"), &m("Ch86_after_li8"), false);
        let mut c = Cfg::default();
        c.script = String::new();
        c.results_root = root.to_string_lossy().into();
        c.out = root.join("result_ch88").to_string_lossy().into(); // last used: another chip
        c.before = pics.join("Ch84_lineinteg8").to_string_lossy().into();
        c.after = pics.join("Ch84_after_li8").to_string_lossy().into();
        c.resolve_out();
        assert_eq!(Path::new(&c.out), root.join("result_even_brightness"));
        // Ch86 is found in the misnamed folder
        c.before = pics.join("Ch86_lineinteg8").to_string_lossy().into();
        c.after = pics.join("Ch86_after_li8").to_string_lossy().into();
        c.resolve_out();
        assert_eq!(Path::new(&c.out), root.join("result_ch84"));
        // a new chip gets its own folder
        c.before = pics.join("Ch61_lineinteg8").to_string_lossy().into();
        c.after = pics.join("Ch61_after_li8").to_string_lossy().into();
        c.resolve_out();
        assert_eq!(Path::new(&c.out), root.join("result_ch61"));
        c.stamp_out();
        assert!(root.join("result_ch61").join("compare").join(MAPS_FILE).exists());
        // re-scanned Ch84 (new before folder, same chip name): result_ch84 is taken by Ch86 -> result_ch84 (2)
        std::fs::create_dir_all(pics.join("Ch84_lineinteg9")).unwrap();
        c.before = pics.join("Ch84_lineinteg9").to_string_lossy().into();
        c.after = pics.join("Ch84_after_li8").to_string_lossy().into();
        c.resolve_out();
        assert_eq!(Path::new(&c.out), root.join("result_ch84 (2)"));
        // the newest of two folders of the same maps wins
        std::thread::sleep(Duration::from_millis(20));
        mk(&root.join("result_copy"), &m("Ch84_lineinteg8"), &m("Ch84_after_li8"), true);
        c.before = pics.join("Ch84_lineinteg8").to_string_lossy().into();
        c.resolve_out();
        assert_eq!(Path::new(&c.out), root.join("result_copy"));
        // ... but the folder in use is kept while it belongs to these maps
        c.out = root.join("result_even_brightness").to_string_lossy().into();
        c.resolve_out();
        assert_eq!(Path::new(&c.out), root.join("result_even_brightness"));
        let _ = std::fs::remove_dir_all(&t);
    }
}
