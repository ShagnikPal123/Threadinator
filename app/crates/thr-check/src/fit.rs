//! Will this model fit at this dial setting? Every size here is predicted, never measured.
//! 1 GB is 1,000,000,000 bytes.
use crate::gguf::Header;
use crate::models::{Kind, Model};
use crate::pc::Pc;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const GB: u64 = 1_000_000_000;
/// Room for the engine's scratch work, from APP_DESIGN.md.
const WORK_ROOM: u64 = GB / 2;
/// RAM the engine takes on top of the sizes it reports. Measured with real memory limits on Linux:
/// with 0 to 80 MiB extra some models slowed down up to 20 times, with 120 none of the four did.
pub const ENGINE_ROOM: u64 = 150 << 20;
/// Coding needs a long context. Shorter only if the model cannot do more or the PC has no room.
pub const CONTEXT: u64 = 32_768;
/// What to try, best first: the length of the chat, and whether it is read in small steps. Small
/// steps save about 0.4 GB. On a processor they cost no speed we could measure.
const TRIES: [(u64, bool); 4] = [
    (CONTEXT, false),
    (CONTEXT, true),
    (16_384, true),
    (8_192, true),
];
/// Tokens read at once in small steps. The engine's own number is 512.
pub const SMALL_STEP: u64 = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Dial {
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

impl Dial {
    pub const ALL: [Dial; 5] = [Dial::Low, Dial::Medium, Dial::High, Dial::Xhigh, Dial::Max];

    pub fn name(self) -> &'static str {
        ["low", "medium", "high", "xhigh", "max"][self as usize]
    }
    pub fn parse(s: &str) -> Option<Dial> {
        Dial::ALL.into_iter().find(|d| d.name() == s)
    }
    /// Processor threads, from the same table, but never more than the PC has cores.
    pub fn threads(self, pc: &Pc) -> usize {
        [2, 4, 6, 8, 8][self as usize].min(pc.cores.max(1))
    }
    /// The starting dial table. The RAM part is a share of what is free right now, up to a fixed
    /// amount, so it already leaves the memory that other programs use.
    pub fn limits(self, pc: &Pc) -> Limits {
        let vram = pc.gpu.as_ref().map_or(0, |g| g.vram);
        let ram = match pc.ram_free {
            0 => pc.ram.saturating_sub(4 * GB), // the system would not say
            free => free.saturating_sub(ENGINE_ROOM) / 100 * [35, 60, 80, 90, 100][self as usize],
        };
        Limits {
            vram: match self {
                Dial::Low => vram / 100 * 35,
                Dial::Medium => vram / 100 * 60,
                Dial::High => vram / 100 * 80,
                Dial::Xhigh => vram / 100 * 90,
                Dial::Max => vram.saturating_sub(1 << 30),
            },
            ram: ([6, 10, 16, 20, 24][self as usize] * GB).min(ram),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct Limits {
    pub vram: u64,
    pub ram: u64,
}

/// The least and the most memory it could need. Equal when the engine worked it out.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Need {
    pub least: u64,
    pub most: Option<u64>,
    pub from_engine: bool,
}

/// From the file header alone. A range, because some models keep only a short window of the chat
/// in some layers, and the header does not always say in which.
pub fn rough_need(h: &Header, bytes: u64, context: u64) -> Need {
    let base = bytes.saturating_add(WORK_ROOM);
    let per_token = |ctx: u64| {
        let kv = if h.heads_kv == 0 { h.heads } else { h.heads_kv };
        let head = h.width.checked_div(h.heads).unwrap_or(0);
        let or = |v: u64| if v == 0 { head } else { v };
        let width = or(h.key_length).saturating_add(or(h.value_length));
        // Two bytes for each number kept.
        [h.layers, kv, width, ctx, 2]
            .into_iter()
            .fold(1u64, u64::saturating_mul)
    };
    let full = per_token(context);
    let least = match h.window {
        _ if h.mixed => 0,
        0 => full,
        w => per_token(w.min(context)),
    };
    Need {
        least: base.saturating_add(least),
        most: (full > 0).then(|| base.saturating_add(full)),
        from_engine: false,
    }
}

/// Asks llama.cpp's own `llama-fit-params`, which works the sizes out without loading the weights.
/// Remembers the answer until the app closes, because turning the dial does not change it.
pub fn engine_need(engine_dir: &Path, model: &Path, ctx: u64, small_steps: bool) -> Option<Need> {
    type Asked = (PathBuf, PathBuf, u64, u64, bool);
    static KNOWN: Mutex<BTreeMap<Asked, Option<Need>>> = Mutex::new(BTreeMap::new());
    let bytes = std::fs::metadata(model).map_or(0, |m| m.len());
    let asked = (engine_dir.into(), model.into(), bytes, ctx, small_steps);
    if let Some(n) = KNOWN.lock().unwrap().get(&asked) {
        return *n;
    }
    let need = ask_engine(engine_dir, model, ctx, small_steps);
    KNOWN.lock().unwrap().insert(asked, need);
    need
}

fn ask_engine(engine_dir: &Path, model: &Path, ctx: u64, small_steps: bool) -> Option<Need> {
    let tool = engine_dir.join(format!("llama-fit-params{}", std::env::consts::EXE_SUFFIX));
    let mut cmd = Command::new(tool);
    cmd.arg("-m")
        .arg(model)
        .args(["-c", &ctx.to_string(), "-ngl", "999", "--fit-print", "on"])
        // On a processor the engine copies 4-bit parts into its own memory, and the sizes leave
        // that copy out. This counts them where they are. Only here: loading like this is slower.
        .arg("--no-repack")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    if small_steps {
        cmd.args(["-ub", &SMALL_STEP.to_string()]);
    }
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut cmd, 0x0800_0000); // no console window
    let mut child = cmd.spawn().ok()?;
    let start = Instant::now();
    while child.try_wait().ok()?.is_none() {
        if start.elapsed() > Duration::from_secs(20) {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let out = child.wait_with_output().ok()?;
    out.status
        .success()
        .then(|| parse_engine(&String::from_utf8_lossy(&out.stdout)))?
}

/// Lines look like "CUDA0 9480 498 512": device, then model, context and scratch space in MiB.
pub fn parse_engine(text: &str) -> Option<Need> {
    let (mut gpu, mut host) = (0u64, 0u64);
    for line in text.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        let Some((nums, name)) = words.split_last_chunk::<3>().map(|(n, l)| (l, n)) else {
            continue;
        };
        let nums: Option<Vec<u64>> = nums.iter().map(|n| n.parse().ok()).collect();
        let (Some(nums), false) = (nums, name.is_empty()) else {
            continue;
        };
        let bytes = nums
            .into_iter()
            .fold(0u64, u64::saturating_add)
            .saturating_mul(1 << 20);
        let sum = if name[0] == "Host" {
            &mut host
        } else {
            &mut gpu
        };
        *sum = sum.saturating_add(bytes);
    }
    // An engine without graphics card support counts everything as "Host".
    let need = if gpu > 0 { gpu } else { host };
    (need > 0).then_some(Need {
        least: need,
        most: Some(need),
        from_engine: true,
    })
}

/// How a model will be loaded.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Plan {
    pub context: u64,
    pub small_steps: bool,
    pub need: Need,
    pub fit: Fit,
}

/// Tries to save memory before it says no. `need` gives the size for a chat length, with or without
/// small steps. `most` is the longest chat the model can hold, 0 when it does not say.
pub fn plan(most: u64, moe: bool, dial: Dial, pc: &Pc, need: impl Fn(u64, bool) -> Need) -> Plan {
    let mut plans = Vec::new();
    for (context, small_steps) in TRIES {
        let context = if most == 0 {
            context
        } else {
            context.min(most)
        };
        let need = need(context, small_steps);
        let fit = fit(&need, moe, dial, pc);
        let l = dial.limits(pc);
        let here = need.least <= l.vram.saturating_add(l.ram);
        plans.push(Plan {
            context,
            small_steps,
            need,
            fit,
        });
        if here {
            return plans.pop().expect("just added");
        }
    }
    // Not at this setting. The cheapest way may work at a higher one.
    let last = plans.pop().expect("four tries");
    match last.fit {
        Fit::NeedsHigher(_) => last,
        _ => plans.swap_remove(0),
    }
}

/// The size of one model file: from the engine, or roughly from the header without it.
pub fn model_need(engine: Option<&Path>, m: &Model, context: u64, small_steps: bool) -> Need {
    engine
        .and_then(|e| engine_need(e, &m.path, context, small_steps))
        .unwrap_or_else(|| rough_need(&m.header, m.bytes, context))
}

/// The plan for one model file.
pub fn plan_model(engine: Option<&Path>, m: &Model, dial: Dial, pc: &Pc) -> Plan {
    plan(
        m.header.context,
        m.kind == Kind::Moe,
        dial,
        pc,
        |c, small| model_need(engine, m, c, small),
    )
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum Fit {
    Fits,
    FitsWithRam,
    NeedsHigher(Dial),
    TooBig,
    NotSure,
}

pub fn fit(need: &Need, moe: bool, dial: Dial, pc: &Pc) -> Fit {
    let on_gpu = |d: Dial| need.most.is_some_and(|m| m <= d.limits(pc).vram);
    let with_ram = |d: Dial| {
        let l = d.limits(pc);
        need.most.is_some_and(|m| m <= l.vram.saturating_add(l.ram))
    };
    let above = || Dial::ALL.into_iter().filter(|d| *d > dial);
    if on_gpu(dial) {
        return Fit::Fits;
    }
    if need.least <= dial.limits(pc).vram {
        return Fit::NotSure;
    }
    // Leaving experts in RAM costs little. Leaving parts of a dense model there costs a lot,
    // so a dense model is better off with a higher setting, if one helps.
    if moe && with_ram(dial) {
        return Fit::FitsWithRam;
    }
    if let Some(d) = above().find(|d| on_gpu(*d)) {
        return Fit::NeedsHigher(d);
    }
    if with_ram(dial) {
        return Fit::FitsWithRam;
    }
    let l = dial.limits(pc);
    if need.least <= l.vram.saturating_add(l.ram) {
        return Fit::NotSure;
    }
    if let Some(d) = above().find(|d| with_ram(*d)) {
        return Fit::NeedsHigher(d);
    }
    match need.most {
        Some(_) => Fit::TooBig,
        None => Fit::NotSure,
    }
}
