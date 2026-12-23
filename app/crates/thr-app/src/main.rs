// No console window behind the app on Windows.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use tauri::ipc::Channel;
use tauri::{Manager, RunEvent, State};
use thr_check::fit::{self, Dial};
use thr_check::report::{self, Report};
use thr_check::{models, pc};
use thr_engine::{Engine, Message, Piece};

/// Our own instructions. Nothing that changes goes in here: a clock at the top would make the
/// model read the whole chat again every time (measured, see design/spikes/token-reread).
const PROMPT: &str = include_str!("prompt.md");

/// What the window remembers between starts. No chats.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
struct Saved {
    engine: Option<PathBuf>,
    folder: Option<PathBuf>,
}

#[derive(Default)]
struct App {
    saved: Mutex<Saved>,
    file: PathBuf,
    /// Runnable models from the last look. Only these can be loaded.
    known: Mutex<Vec<models::Model>>,
    loaded: Mutex<Option<Loaded>>,
    /// One at a time: loading and answering both hold this.
    busy: Mutex<()>,
    stop: AtomicBool,
}

struct Loaded {
    engine: Arc<Engine>,
    about: About,
}

#[derive(Debug, Clone, Serialize)]
struct About {
    name: String,
    path: PathBuf,
    dial: Dial,
    context: u64,
    /// How much more graphics memory was in use after loading. None when the system does not say.
    vram: Option<u64>,
}

#[derive(Serialize)]
struct Status {
    engine: Option<PathBuf>,
    folder: Option<PathBuf>,
    loaded: Option<About>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl App {
    fn open(file: PathBuf) -> App {
        let saved = std::fs::read(&file)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default();
        App {
            saved: Mutex::new(saved),
            file,
            ..Default::default()
        }
    }

    fn save(&self) -> Result<(), String> {
        let text = serde_json::to_string_pretty(&*lock(&self.saved)).expect("plain data");
        let dir = self.file.parent().unwrap_or(Path::new("."));
        std::fs::create_dir_all(dir)
            .and_then(|()| std::fs::write(&self.file, text))
            .map_err(|e| format!("Could not save the setting: {e}"))
    }

    /// The first place that has llama-server: the saved folder, THR_ENGINE, or `engine` beside the app.
    fn engine_dir(&self) -> Option<PathBuf> {
        let beside = std::env::current_exe()
            .ok()
            .and_then(|p| Some(p.parent()?.join("engine")));
        [
            lock(&self.saved).engine.clone(),
            std::env::var_os("THR_ENGINE").map(PathBuf::from),
            beside,
        ]
        .into_iter()
        .flatten()
        .find(|d| thr_engine::program(d).is_file())
    }

    fn unload(&self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(l) = lock(&self.loaded).take() {
            l.engine.end();
        }
    }
}

fn used_vram() -> Option<u64> {
    pc::look().gpu?.used
}

/// Looks at the PC and its models. Reads only. `async` keeps the window responsive meanwhile.
#[tauri::command(async)]
fn look(app: State<App>, dial: Dial, folder: Option<PathBuf>) -> Result<Report, String> {
    let mut places = models::known_places();
    if let Some(f) = &folder {
        if !f.exists() {
            return Err(format!("There is no folder at {}", f.display()));
        }
        places.push(("your folder".into(), f.clone()));
    }
    if lock(&app.saved).folder != folder {
        lock(&app.saved).folder = folder;
        app.save()?;
    }
    let found = models::scan(&places);
    let known: Vec<_> = found
        .models
        .iter()
        .filter(|m| m.runnable())
        .cloned()
        .collect();
    *lock(&app.known) = known;
    let engine = app.engine_dir();
    Ok(report::build(
        pc::look(),
        dial,
        &places,
        found,
        engine.as_deref(),
    ))
}

#[tauri::command(async)]
fn status(app: State<App>) -> Status {
    let mut loaded = lock(&app.loaded);
    if loaded.as_ref().is_some_and(|l| !l.engine.running()) {
        *loaded = None;
    }
    Status {
        engine: app.engine_dir(),
        folder: lock(&app.saved).folder.clone(),
        loaded: loaded.as_ref().map(|l| l.about.clone()),
    }
}

#[tauri::command(async)]
fn set_engine(app: State<App>, folder: PathBuf) -> Result<(), String> {
    if !thr_engine::program(&folder).is_file() {
        return Err(thr_engine::Error::NoEngine(folder).to_string());
    }
    lock(&app.saved).engine = Some(folder);
    app.save()
}

#[tauri::command(async)]
fn load(app: State<App>, path: PathBuf, dial: Dial) -> Result<About, String> {
    app.unload();
    let _one = lock(&app.busy);
    app.stop.store(false, Ordering::Relaxed);
    let engine_dir = app
        .engine_dir()
        .ok_or("Choose the llama.cpp folder first")?;
    let model = lock(&app.known).iter().find(|m| m.path == path).cloned();
    let model = model.ok_or("That model is not in the list any more. Look for models again")?;
    let pc = pc::look();
    let limits = dial.limits(&pc);
    let context = fit::context(&model.header);
    let need = fit::engine_need(&engine_dir, &model.path, context)
        .unwrap_or_else(|| fit::rough_need(&model.header, model.bytes));
    // Refuse only what cannot work. "Not sure" is allowed, because loading is how to find out.
    if need.least > limits.vram.saturating_add(limits.ram) {
        return Err(format!(
            "{} needs at least {}, more than {} allows. Turn the dial up or pick a smaller model",
            model.name,
            report::gb(need.least),
            dial.name()
        ));
    }
    let before = used_vram();
    let engine = Engine::start(
        &thr_engine::Settings {
            engine_dir,
            model: model.path.clone(),
            context,
            leave_free: pc.gpu.as_ref().map_or(0, |g| g.vram) - limits.vram,
            chat_cache: (limits.ram / 4).min(2_000_000_000),
            threads: dial.threads(&pc),
        },
        &app.stop,
    )
    .map_err(|e| e.to_string())?;
    let about = About {
        name: model.name,
        path,
        dial,
        context,
        vram: before.and_then(|b| used_vram()?.checked_sub(b)),
    };
    *lock(&app.loaded) = Some(Loaded {
        engine: Arc::new(engine),
        about: about.clone(),
    });
    Ok(about)
}

#[tauri::command(async)]
fn unload(app: State<App>) {
    app.unload();
}

#[tauri::command(async)]
fn stop(app: State<App>) {
    app.stop.store(true, Ordering::Relaxed);
}

/// Answers the chat. True when it finished, false when it was stopped.
#[tauri::command(async)]
fn send(app: State<App>, messages: Vec<Message>, pieces: Channel<Piece>) -> Result<bool, String> {
    let _one = lock(&app.busy);
    app.stop.store(false, Ordering::Relaxed);
    let engine = lock(&app.loaded).as_ref().map(|l| l.engine.clone());
    let engine = engine.ok_or("Load a model first")?;
    let mut all = vec![Message {
        role: "system".into(),
        content: PROMPT.trim().into(),
    }];
    all.extend(messages);
    match engine.chat(&all, &app.stop, |p| {
        let _ = pieces.send(p); // the window may have closed
    }) {
        Ok(()) => Ok(true),
        Err(thr_engine::Error::Stopped) => Ok(false),
        Err(e) => Err(e.to_string()),
    }
}

fn main() {
    tauri::Builder::default()
        .setup(|app| {
            let file = app.path().app_config_dir()?.join("settings.json");
            app.manage(App::open(file));
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            look, status, set_engine, load, unload, stop, send
        ])
        .build(tauri::generate_context!())
        .expect("the window could not open")
        .run(|app, event| {
            if let RunEvent::Exit = event {
                let app = app.state::<App>();
                app.unload();
                drop(lock(&app.busy)); // a model that is still loading ends too
            }
        });
}
