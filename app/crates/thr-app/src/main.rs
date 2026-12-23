// No console window behind the app on Windows.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::PathBuf;
use thr_check::fit::Dial;
use thr_check::report::{self, Report};
use thr_check::{models, pc};

/// Looks at the PC and its models. Reads only. `async` keeps the window responsive meanwhile.
#[tauri::command(async)]
fn look(dial: Dial, folder: Option<PathBuf>) -> Result<Report, String> {
    let mut places = models::known_places();
    if let Some(f) = folder {
        if !f.exists() {
            return Err(format!("There is no folder at {}", f.display()));
        }
        places.push(("your folder".into(), f));
    }
    let engine = std::env::var_os("THR_ENGINE").map(PathBuf::from);
    let found = models::scan(&places);
    Ok(report::build(
        pc::look(),
        dial,
        &places,
        found,
        engine.as_deref(),
    ))
}

fn main() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![look])
        .run(tauri::generate_context!())
        .expect("the window could not open");
}
