//! Will this model fit at this dial setting? Every size here is predicted, never measured.
//! 1 GB is 1,000,000,000 bytes.
use crate::gguf::Header;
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
/// Coding needs a long context. Shorter only if the model cannot do more.
pub const CONTEXT: u64 = 32_768;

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
    /// The starting dial table. The RAM part always leaves 4 GB for everything else.
    pub fn limits(self, pc: &Pc) -> Limits {
        let vram = pc.gpu.as_ref().map_or(0, |g| g.vram);
        Limits {
            vram: match self {
                Dial::Low => vram / 100 * 35,
                Dial::Medium => vram / 100 * 60,
                Dial::High => vram / 100 * 80,
                Dial::Xhigh => vram / 100 * 90,
                Dial::Max => vram.saturating_sub(1 << 30),
            },
            ram: ([6, 10, 16, 20, 24][self as usize] * GB).min(pc.ram.saturating_sub(4 * GB)),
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

pub fn context(h: &Header) -> u64 {
    if h.context == 0 {
        CONTEXT
    } else {
        h.context.min(CONTEXT)
    }
}

/// From the file header alone. A range, because some models keep only a short window of the chat
/// in some layers, and the header does not always say in which.
pub fn rough_need(h: &Header, bytes: u64) -> Need {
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
    let full = per_token(context(h));
    let least = match h.window {
        0 => full,
        w => per_token(w.min(context(h))),
    };
    Need {
        least: base.saturating_add(least),
        most: (full > 0).then(|| base.saturating_add(full)),
        from_engine: false,
    }
}

/// Asks llama.cpp's own `llama-fit-params`, which works the sizes out without loading the weights.
/// Remembers the answer until the app closes, because turning the dial does not change it.
pub fn engine_need(engine_dir: &Path, model: &Path, ctx: u64) -> Option<Need> {
    type Asked = (PathBuf, PathBuf, u64, u64);
    static KNOWN: Mutex<BTreeMap<Asked, Option<Need>>> = Mutex::new(BTreeMap::new());
    let bytes = std::fs::metadata(model).map_or(0, |m| m.len());
    let asked = (engine_dir.into(), model.into(), bytes, ctx);
    if let Some(n) = KNOWN.lock().unwrap().get(&asked) {
        return *n;
    }
    let need = ask_engine(engine_dir, model, ctx);
    KNOWN.lock().unwrap().insert(asked, need);
    need
}

fn ask_engine(engine_dir: &Path, model: &Path, ctx: u64) -> Option<Need> {
    let tool = engine_dir.join(format!("llama-fit-params{}", std::env::consts::EXE_SUFFIX));
    let mut cmd = Command::new(tool);
    cmd.arg("-m")
        .arg(model)
        .args(["-c", &ctx.to_string(), "-ngl", "999", "--fit-print", "on"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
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
    if let Some(d) = above().find(|d| with_ram(*d)) {
        return Fit::NeedsHigher(d);
    }
    match need.most {
        Some(_) => Fit::TooBig,
        None => Fit::NotSure,
    }
}
