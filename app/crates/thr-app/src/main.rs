// No console window behind the app on Windows.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};
use tauri::ipc::Channel;
use tauri::{Manager, RunEvent, State};
use thr_check::fit::{self, Dial};
use thr_check::report::{self, Report};
use thr_check::{models, pc};
use thr_engine::{Engine, Message, Piece};
use thr_watch::programs::{Reader, Seen};
use thr_watch::rule::{self, Call, Choice, Priority, Program, Room};
use thr_watch::watch::{Verdict, Watch};

/// Our own instructions. Nothing that changes goes in here: a clock at the top would make the
/// model read the whole chat again every time (measured, see design/spikes/token-reread).
const PROMPT: &str = include_str!("prompt.md");

/// What the window remembers between starts. No chats.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
struct Saved {
    engine: Option<PathBuf>,
    folder: Option<PathBuf>,
    /// Unload by itself when another program needs the room.
    make_room: bool,
    /// Your own choice per program, by file name.
    programs: BTreeMap<String, Choice>,
}

impl Default for Saved {
    fn default() -> Self {
        Saved {
            engine: None,
            folder: None,
            make_room: true,
            programs: BTreeMap::new(),
        }
    }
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
    /// True while you wait for a model you chose.
    loading: AtomicBool,
    closing: AtomicBool,
    watch: Mutex<Watch>,
    /// The model we took out to make room. It comes back by itself.
    away: Mutex<Option<Away>>,
    /// Something is working hard, but the model stays.
    note: Mutex<Option<Verdict>>,
    /// The programs from the last look.
    open: Mutex<Vec<Program>>,
    last_used: Mutex<Option<Instant>>,
}

#[derive(Debug, Clone, Serialize)]
struct Away {
    model: About,
    /// The program we made room for.
    key: String,
    because: String,
    coming_back: bool,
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
    /// Read in small steps, to save memory.
    small_steps: bool,
    /// How much less RAM was free after loading.
    ram: u64,
    /// How much more graphics memory was in use after loading. None when the system does not say.
    vram: Option<u64>,
    /// Size of the file.
    bytes: u64,
}

impl About {
    /// Nearly all of the model is on the graphics card, so RAM is not our business.
    fn on_card(&self) -> bool {
        self.vram.is_some_and(|v| v / 9 >= self.bytes / 10)
    }

    /// What is free in the places this model uses.
    fn room(&self, seen: &Seen, card: bool) -> Room {
        Room {
            // A card that will not say how full it is counts as full: the other program goes first.
            vram: (card && self.vram != Some(0)).then(|| seen.vram_free.unwrap_or(0)),
            ram: (!self.on_card()).then_some(seen.ram_free),
        }
    }

    /// Is there enough free to come back without pushing anything out?
    fn fits_again(&self, seen: &Seen) -> bool {
        let vram = self.vram.unwrap_or(0);
        let ram = self.bytes.saturating_sub(vram);
        let card = vram == 0 || seen.vram_free.is_none_or(|f| f >= vram + rule::VRAM_SPARE);
        card && (self.on_card() || seen.ram_free >= ram + rule::RAM_SPARE)
    }
}

#[derive(Serialize)]
struct Status {
    engine: Option<PathBuf>,
    folder: Option<PathBuf>,
    loaded: Option<About>,
    away: Option<Away>,
    note: Option<Verdict>,
    make_room: bool,
}

#[derive(Serialize)]
struct Row {
    key: String,
    name: String,
    priority: Option<Priority>,
    /// Percent of the processor and the graphics chip, whichever is higher.
    load: Option<f32>,
    vram: u64,
    choice: Option<Choice>,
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
    let mut pc = pc::look();
    // The model in memory makes way when you load another, so what it holds counts as free.
    if let Some(l) = lock(&app.loaded).as_ref()
        && pc.ram_free > 0
    {
        pc.ram_free = (pc.ram_free + l.about.ram).min(pc.ram);
    }
    Ok(report::build(pc, dial, &places, found, engine.as_deref()))
}

/// `typing` means a message is being written, so the chat is not at a pause.
#[tauri::command(async)]
fn status(app: State<App>, typing: Option<bool>) -> Status {
    if typing == Some(true) {
        *lock(&app.last_used) = Some(Instant::now());
    }
    let mut loaded = lock(&app.loaded);
    if loaded.as_ref().is_some_and(|l| !l.engine.running()) {
        *loaded = None;
    }
    let engine = app.engine_dir();
    let saved = lock(&app.saved).clone(); // one lock at a time, or it would wait for itself
    Status {
        engine,
        folder: saved.folder,
        loaded: loaded.as_ref().map(|l| l.about.clone()),
        away: lock(&app.away).clone(),
        note: lock(&app.note).clone(),
        make_room: saved.make_room,
    }
}

/// The hardest working programs, and every program you made a choice for.
#[tauri::command(async)]
fn programs(app: State<App>) -> Vec<Row> {
    let choices = lock(&app.saved).programs.clone();
    let mut open = lock(&app.open).clone();
    let load = |p: &Program| p.cpu.max(p.gpu);
    let weight = |p: &Program| load(p) + p.vram as f32 / 1e8;
    open.sort_by(|a, b| weight(b).total_cmp(&weight(a)));
    let mut rows: Vec<Row> = Vec::new();
    for (i, p) in open.iter().enumerate() {
        let choice = choices.get(&p.key).copied();
        if choice.is_some() || (i < 8 && weight(p) >= 1.0) {
            rows.push(Row {
                key: p.key.clone(),
                name: p.description.clone(),
                priority: Some(p.priority()),
                load: Some(load(p)),
                vram: p.vram,
                choice,
            });
        }
    }
    for (key, choice) in choices {
        if !rows.iter().any(|r| r.key == key) {
            rows.push(Row {
                name: key.clone(),
                key,
                priority: None,
                load: None,
                vram: 0,
                choice: Some(choice),
            });
        }
    }
    rows
}

/// `None` lets the app decide by itself again.
#[tauri::command(async)]
fn choose(app: State<App>, key: String, choice: Option<Choice>) -> Result<(), String> {
    match choice {
        Some(c) => lock(&app.saved).programs.insert(key, c),
        None => lock(&app.saved).programs.remove(&key),
    };
    app.save()
}

#[tauri::command(async)]
fn make_room(app: State<App>, on: bool) -> Result<(), String> {
    lock(&app.saved).make_room = on;
    app.save()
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
    *lock(&app.away) = None;
    app.loading.store(true, Ordering::Relaxed);
    app.unload();
    let one = lock(&app.busy);
    app.unload(); // one that was coming back by itself may have slipped in
    app.stop.store(false, Ordering::Relaxed);
    let done = load_now(&app, path, dial, None);
    lock(&app.watch).you_loaded(Instant::now());
    app.loading.store(false, Ordering::Relaxed);
    drop(one);
    done
}

/// The caller holds `busy`. `before` is set when a model comes back, so that its chat still fits.
fn load_now(app: &App, path: PathBuf, dial: Dial, before: Option<&About>) -> Result<About, String> {
    let engine_dir = app
        .engine_dir()
        .ok_or("Choose the llama.cpp folder first")?;
    let model = lock(&app.known).iter().find(|m| m.path == path).cloned();
    let model = model.ok_or("That model is not in the list any more. Look for models again")?;
    let pc = pc::look();
    let limits = dial.limits(&pc);
    let (context, small_steps, need) = match before {
        None => {
            let p = fit::plan_model(Some(&engine_dir), &model, dial, &pc);
            (p.context, p.small_steps, p.need)
        }
        Some(b) => {
            let need = fit::model_need(Some(&engine_dir), &model, b.context, b.small_steps);
            (b.context, b.small_steps, need)
        }
    };
    // Refuse only what cannot work. "Not sure" is allowed, because loading is how to find out.
    if need.least > limits.vram.saturating_add(limits.ram) {
        return Err(format!(
            "{} needs at least {}, more than {} allows. Turn the dial up or pick a smaller model",
            model.name,
            report::gb(need.least),
            dial.name()
        ));
    }
    let vram_before = used_vram();
    // What is left of the RAM after the model may hold chats that are not on screen.
    let in_ram = need.least.saturating_sub(limits.vram);
    let spare = limits.ram.saturating_sub(in_ram);
    let engine = Engine::start(
        &thr_engine::Settings {
            engine_dir,
            model: model.path.clone(),
            context,
            step: small_steps.then_some(fit::SMALL_STEP),
            leave_free: pc.gpu.as_ref().map_or(0, |g| g.vram) - limits.vram,
            chat_cache: (spare / 4).min(2_000_000_000),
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
        small_steps,
        ram: pc.ram_free.saturating_sub(pc::ram_free()),
        vram: vram_before.and_then(|b| used_vram()?.checked_sub(b)),
        bytes: model.bytes,
    };
    *lock(&app.last_used) = Some(Instant::now());
    *lock(&app.loaded) = Some(Loaded {
        engine: Arc::new(engine),
        about: about.clone(),
    });
    Ok(about)
}

#[tauri::command(async)]
fn unload(app: State<App>) {
    *lock(&app.away) = None; // and it does not come back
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
    let done = engine.chat(&all, &app.stop, |p| {
        let _ = pieces.send(p); // the window may have closed
    });
    *lock(&app.last_used) = Some(Instant::now());
    match done {
        Ok(()) => Ok(true),
        Err(thr_engine::Error::Stopped) => Ok(false),
        Err(e) => Err(e.to_string()),
    }
}

/// A reply that is coming in gets this long to finish. With 5 seconds of watching first, the room is
/// free within 10.
const LAST_WORDS: Duration = Duration::from_secs(3);
/// A chat that has rested this long is at a pause.
const REST: Duration = Duration::from_secs(60);

/// Looks once a second while a model is in memory or waiting to come back. Otherwise it does nothing.
fn keep_room(handle: tauri::AppHandle) {
    let app = handle.state::<App>();
    let Some(mut reader) = Reader::new() else {
        return; // the system will not list its programs
    };
    let card = pc::look().gpu.is_some();
    while !app.closing.load(Ordering::Relaxed) {
        std::thread::sleep(Duration::from_secs(1));
        let loaded = lock(&app.loaded).as_ref().map(|l| l.about.clone());
        let away = lock(&app.away).clone();
        let needed = loaded.is_some() || away.is_some() || app.loading.load(Ordering::Relaxed);
        if !needed {
            lock(&app.open).clear();
            *lock(&app.note) = None;
            continue;
        }
        let seen = reader.look();
        let room = loaded
            .as_ref()
            .map_or(Room::default(), |m| m.room(&seen, card));
        let choices = lock(&app.saved).programs.clone();
        let now = Instant::now();
        let verdict = lock(&app.watch).step(now, &seen, room, |k| choices.get(k).copied());
        *lock(&app.open) = seen.programs.clone();
        if !lock(&app.saved).make_room {
            *lock(&app.note) = None;
            continue; // an absent model waits until you load it or switch this on again
        }
        *lock(&app.note) = verdict.clone().filter(|_| loaded.is_some());
        let call = verdict.as_ref().map_or(Call::Nothing, |v| v.call);
        if let (Some(m), Some(v)) = (loaded, verdict) {
            let rested = lock(&app.last_used).is_none_or(|l| now - l >= REST);
            if call == Call::Now || (call == Call::Pause && rested) {
                give_way(&app, m, v);
            }
        } else if let Some(a) = away {
            if a.coming_back && call == Call::Now {
                app.stop.store(true, Ordering::Relaxed); // something started while it was loading
            } else if !a.coming_back
                && call < Call::Pause
                && lock(&app.watch).quiet(now)
                && a.model.fits_again(&seen)
            {
                let handle = handle.clone();
                std::thread::spawn(move || come_back(&handle.state::<App>()));
            }
        }
    }
}

fn give_way(app: &App, model: About, v: Verdict) {
    let begun = Instant::now();
    while begun.elapsed() < LAST_WORDS && app.busy.try_lock().is_err() {
        std::thread::sleep(Duration::from_millis(50));
    }
    let mut loaded = lock(&app.loaded);
    if loaded.as_ref().is_none_or(|l| l.about.path != model.path) {
        return; // you unloaded it or chose another one meanwhile
    }
    *lock(&app.away) = Some(Away {
        model,
        key: v.key,
        because: v.name,
        coming_back: false,
    });
    *lock(&app.note) = None;
    lock(&app.watch).we_unloaded(Instant::now());
    app.stop.store(true, Ordering::Relaxed);
    if let Some(l) = loaded.take() {
        l.engine.end();
    }
}

fn come_back(app: &App) {
    let Ok(_one) = app.busy.try_lock() else {
        return;
    };
    let model = match &mut *lock(&app.away) {
        Some(a) if !a.coming_back => {
            a.coming_back = true;
            a.model.clone()
        }
        _ => return,
    };
    app.stop.store(false, Ordering::Relaxed);
    let done = load_now(app, model.path.clone(), model.dial, Some(&model));
    let still_wanted = lock(&app.away).is_some() && !app.closing.load(Ordering::Relaxed);
    if !still_wanted {
        app.unload(); // you closed the window or changed your mind while it was loading
    } else if done.is_ok() {
        *lock(&app.away) = None;
    } else {
        if let Some(a) = &mut *lock(&app.away) {
            a.coming_back = false;
        }
        lock(&app.watch).we_unloaded(Instant::now()); // try again later
    }
}

fn main() {
    tauri::Builder::default()
        .setup(|app| {
            let file = app.path().app_config_dir()?.join("settings.json");
            app.manage(App::open(file));
            let handle = app.handle().clone();
            std::thread::spawn(move || keep_room(handle));
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            look, status, programs, choose, make_room, set_engine, load, unload, stop, send
        ])
        .build(tauri::generate_context!())
        .expect("the window could not open")
        .run(|app, event| {
            if let RunEvent::Exit = event {
                let app = app.state::<App>();
                app.closing.store(true, Ordering::Relaxed);
                app.unload();
                drop(lock(&app.busy)); // a model that is still loading ends too
            }
        });
}
