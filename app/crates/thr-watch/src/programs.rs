//! Which programs are open and how hard each one works, with all its processes added up.
use crate::rule::Program;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use sysinfo::{MemoryRefreshKind, Pid, ProcessRefreshKind, ProcessesToUpdate, System, UpdateKind};

/// Parts of the system itself. They draw every window, so their load belongs to other programs.
const SYSTEM: [&str; 8] = [
    "",
    "system",
    "system idle process",
    "registry",
    "memory compression",
    "memcompression",
    "csrss.exe",
    "dwm.exe",
];

pub struct Reader {
    sys: System,
    cards: Cards,
    me: Pid,
    /// Processors as Windows counts them, because loads are given per processor.
    processors: f32,
    described: HashMap<PathBuf, Option<String>>,
}

#[derive(Debug, Clone, Default)]
pub struct Seen {
    pub programs: Vec<Program>,
    /// Free graphics memory. None without a card, or when the system does not say.
    pub vram_free: Option<u64>,
    pub ram_free: u64,
}

impl Reader {
    /// Leaves out our own program and everything it started, such as the engine.
    pub fn new() -> Option<Reader> {
        Some(Reader {
            sys: System::new().ok()?,
            cards: Cards::open(),
            me: sysinfo::get_current_pid().ok()?,
            processors: std::thread::available_parallelism().map_or(1, |n| n.get()) as f32,
            described: HashMap::new(),
        })
    }

    /// Loads are measured since the last look, so the first look says 0.
    pub fn look(&mut self) -> Seen {
        self.sys
            .refresh_memory_specifics(MemoryRefreshKind::nothing().with_ram());
        self.sys.refresh_processes_specifics(
            ProcessesToUpdate::All,
            true,
            self.cards
                .kind(ProcessRefreshKind::nothing().with_cpu())
                .with_exe(UpdateKind::OnlyIfNotSet),
        );
        let (vram_free, by_pid) = self.cards.look(&self.sys);
        let mut all: HashMap<String, Program> = HashMap::new();
        let (mut our_cpu, mut our_gpu) = (0.0, 0.0);
        for (pid, process) in self.sys.processes() {
            if process.thread_kind().is_some() {
                continue; // Linux lists threads too, and their work is already in the process
            }
            let key = file(process).to_lowercase();
            let cpu = process.cpu_usage() / self.processors;
            let (gpu, vram) = by_pid.get(&pid.as_u32()).copied().unwrap_or_default();
            if self.ours(*pid) {
                our_cpu += cpu;
                our_gpu += gpu;
                continue;
            }
            if SYSTEM.contains(&key.as_str()) {
                continue;
            }
            let p = all.entry(key.clone()).or_insert_with(|| {
                let exe = process.exe().unwrap_or(Path::new(""));
                let known = self.described.entry(exe.into());
                let text = known.or_insert_with(|| describe(exe)).clone();
                Program {
                    key,
                    description: text.unwrap_or_else(|| file(process)),
                    folder: exe.parent().unwrap_or(Path::new("")).display().to_string(),
                    ..Default::default()
                }
            });
            p.cpu += cpu;
            p.gpu += gpu;
            p.vram += vram;
        }
        for p in all.values_mut() {
            p.cpu = without_us(p.cpu, our_cpu);
            p.gpu = without_us(p.gpu, our_gpu);
        }
        Seen {
            programs: all.into_values().collect(),
            vram_free,
            ram_free: self.sys.available_memory(),
        }
    }

    fn ours(&self, pid: Pid) -> bool {
        let mut next = Some(pid);
        for _ in 0..32 {
            match next {
                Some(p) if p == self.me => return true,
                Some(p) => next = self.sys.process(p).and_then(|p| p.parent()),
                None => return false,
            }
        }
        false
    }
}

/// While the model answers, it takes part of what the other program wants, so that program looks
/// lighter than it is (measured: 35% instead of 50%). This is a careful guess at its real load.
fn without_us(load: f32, ours: f32) -> f32 {
    (load / (1.0 - ours.clamp(0.0, 100.0) / 200.0)).min(100.0)
}

fn file(p: &sysinfo::Process) -> String {
    let name = p.exe().and_then(|e| e.file_name());
    name.unwrap_or(p.name()).to_string_lossy().into() // no path for another user's program
}

type ByPid = HashMap<u32, (f32, u64)>;

#[cfg(windows)]
struct Cards {
    counters: Option<thr_check::counters::Counters>,
    total: u64,
}

#[cfg(windows)]
impl Cards {
    fn open() -> Cards {
        Cards {
            counters: thr_check::counters::Counters::open(),
            total: thr_check::pc::look().gpu.map_or(0, |g| g.vram),
        }
    }
    fn kind(&self, k: ProcessRefreshKind) -> ProcessRefreshKind {
        k
    }
    fn look(&mut self, _: &System) -> (Option<u64>, ByPid) {
        let Some(s) = self.counters.as_mut().and_then(|c| c.sample()) else {
            return Default::default();
        };
        let free = s.used.filter(|_| self.total > 0);
        let by_pid = s.by_pid.into_iter().map(|(p, u)| (p, (u.busy, u.memory)));
        (free.map(|u| self.total.saturating_sub(u)), by_pid.collect())
    }
}

#[cfg(not(windows))]
struct Cards;

#[cfg(not(windows))]
impl Cards {
    fn open() -> Cards {
        Cards
    }
    fn kind(&self, k: ProcessRefreshKind) -> ProcessRefreshKind {
        k.with_gpu_usage().with_gpu_memory()
    }
    fn look(&mut self, sys: &System) -> (Option<u64>, ByPid) {
        let card = thr_check::pc::look().gpu;
        let free = card.and_then(|g| Some(g.vram.saturating_sub(g.used?)));
        let one =
            |p: &sysinfo::Process| (p.gpu_usage().unwrap_or(0.0), p.gpu_memory().unwrap_or(0));
        let by_pid = sys
            .processes()
            .iter()
            .map(|(pid, p)| (pid.as_u32(), one(p)));
        (free, by_pid.collect())
    }
}

/// The description the maker put in the file: what Task Manager shows as the program's name.
#[cfg(windows)]
pub fn describe(exe: &Path) -> Option<String> {
    use windows::Win32::Storage::FileSystem::*;
    use windows::core::HSTRING;
    if exe.as_os_str().is_empty() {
        return None;
    }
    let file = HSTRING::from(exe);
    // SAFETY: the block has the size Windows asked for. Each pointer VerQueryValueW hands out points
    // into that block, with the length it gives, and is read before the block is freed.
    unsafe {
        let size = GetFileVersionInfoSizeW(&file, None);
        if size == 0 {
            return None;
        }
        let mut block = vec![0u32; (size as usize).div_ceil(4)]; // u32 for alignment
        GetFileVersionInfoW(&file, None, size, block.as_mut_ptr().cast()).ok()?;
        let value = |path: &str| {
            let (mut at, mut len) = (std::ptr::null_mut(), 0u32);
            let found = VerQueryValueW(
                block.as_ptr().cast(),
                &HSTRING::from(path),
                &mut at,
                &mut len,
            );
            (found.as_bool() && !at.is_null() && len > 0)
                .then_some((at.cast::<u16>(), len as usize))
        };
        let mut tables = Vec::new();
        if let Some((at, bytes)) = value(r"\VarFileInfo\Translation") {
            let pairs = std::slice::from_raw_parts(at, bytes / 2);
            tables.extend(
                pairs
                    .chunks_exact(2)
                    .map(|p| format!("{:04x}{:04x}", p[0], p[1])),
            );
        }
        // Some files name no language. These are the usual ones.
        tables.extend(["040904b0", "040904e4", "000004b0"].map(String::from));
        tables.iter().find_map(|t| {
            let (at, len) = value(&format!(r"\StringFileInfo\{t}\FileDescription"))?;
            let text = String::from_utf16_lossy(std::slice::from_raw_parts(at, len));
            let text = text
                .trim_matches(['\0', ' '])
                .chars()
                .take(120)
                .collect::<String>();
            (!text.is_empty()).then_some(text)
        })
    }
}

/// Other systems have no such description, so the file name has to do.
#[cfg(not(windows))]
pub fn describe(_: &Path) -> Option<String> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sees_a_busy_program_but_not_our_own_family() {
        let mut r = Reader::new().unwrap();
        r.look();
        std::thread::sleep(std::time::Duration::from_millis(500));
        let seen = r.look();
        assert!(seen.ram_free > 0);
        let me = std::env::current_exe().unwrap();
        let me = me.file_name().unwrap().to_string_lossy().to_lowercase();
        assert!(seen.programs.iter().all(|p| p.key != me));
        assert!(seen.programs.iter().all(|p| (0.0..=101.0).contains(&p.cpu)));
    }

    #[cfg(unix)]
    #[test]
    fn one_busy_thread_counts_once() {
        let mut busy = std::process::Command::new("sh")
            .args(["-c", "exec setsid sh -c 'while :; do :; done'"])
            .spawn()
            .unwrap();
        let mut r = Reader::new().unwrap();
        r.me = Pid::from_u32(u32::MAX); // so that our own child counts here
        r.look();
        std::thread::sleep(std::time::Duration::from_secs(1));
        let seen = r.look();
        busy.kill().unwrap();
        busy.wait().unwrap();
        let most = 100.0 / r.processors * 1.3;
        let shells = seen.programs.iter().filter(|p| p.key.ends_with("sh"));
        let load = shells.map(|p| p.cpu).fold(0.0, f32::max);
        assert!(load > 1.0 && load <= most, "{load}, at most {most}");
    }

    #[test]
    fn a_program_beside_a_busy_model_counts_for_more() {
        assert_eq!(without_us(33.0, 0.0), 33.0);
        assert!(without_us(33.0, 66.0) > 45.0);
        assert!(without_us(5.0, 95.0) < 10.0); // a light one stays light
        assert_eq!(without_us(90.0, 100.0), 100.0);
    }

    #[cfg(windows)]
    #[test]
    fn reads_the_makers_description() {
        let windows = std::env::var("SystemRoot").unwrap();
        let text = describe(&Path::new(&windows).join("explorer.exe"));
        println!("explorer.exe says: {text:?}");
        assert!(text.is_some_and(|t| t.to_lowercase().contains("explorer")));
    }
}
