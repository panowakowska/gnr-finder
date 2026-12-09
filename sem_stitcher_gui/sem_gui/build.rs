// Puts the app icon (assets/app.ico) into the .exe, so Explorer, the taskbar and shortcuts show it.
// windres cannot handle spaces in paths ("SEM stitch script"), so it runs in a temp folder.
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=assets/app.ico");
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") || std::env::var("CARGO_CFG_TARGET_ENV").as_deref() != Ok("gnu") {
        return;
    }
    let tmp: PathBuf = std::env::temp_dir().join("sem_gui_icon_res");
    let _ = std::fs::create_dir_all(&tmp);
    let ok = std::fs::copy("assets/app.ico", tmp.join("app.ico")).is_ok()
        && std::fs::write(tmp.join("app.rc"), "1 ICON \"app.ico\"\n").is_ok()
        && Command::new("windres")
            .current_dir(&tmp)
            .args(["app.rc", "-O", "coff", "-o", "app_res.o"])
            .status()
            .map_or(false, |s| s.success());
    if ok && !tmp.to_string_lossy().contains(' ') {
        println!("cargo:rustc-link-arg-bins={}", tmp.join("app_res.o").display());
    } else {
        println!("cargo:warning=app icon not embedded in the .exe (windres not found)");
    }
}
