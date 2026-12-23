//! What this PC has, and what is free right now.
use serde::Serialize;
use sysinfo::{CpuRefreshKind, Gpus, MemoryRefreshKind, RefreshKind, System};

#[derive(Debug, Clone, Default, Serialize)]
pub struct Pc {
    pub cpu: String,
    pub cores: usize,
    pub ram: u64,
    pub ram_free: u64,
    /// The graphics card with the most memory of its own. Several cards are not added together.
    pub gpu: Option<Gpu>,
    pub other_gpus: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Gpu {
    pub name: String,
    pub vram: u64,
    /// None when the system does not say.
    pub used: Option<u64>,
}

pub fn look() -> Pc {
    let sys = System::new_with_specifics(
        RefreshKind::nothing()
            .with_memory(MemoryRefreshKind::nothing().with_ram())
            .with_cpu(CpuRefreshKind::nothing()),
    )
    .ok(); // 0 below means the system would not say
    let mut gpus: Vec<Gpu> = Gpus::new_with_refreshed_list()
        .map(|list| {
            list.iter()
                .map(|g| Gpu {
                    name: g.model().unwrap_or("unnamed graphics card").into(),
                    vram: g.total_memory().unwrap_or(0),
                    used: g.used_memory(),
                })
                .collect()
        })
        .unwrap_or_default();
    gpus.sort_by_key(|g| std::cmp::Reverse(g.vram));
    // Chips built into the processor report little or no memory of their own.
    let best = gpus.first().is_some_and(|g| g.vram >= 2_000_000_000);
    let mut gpu = best.then(|| gpus.remove(0));
    if let Some(g) = &mut gpu {
        g.used = used(g.used);
    }
    Pc {
        cpu: sys
            .as_ref()
            .and_then(|s| s.cpus().first())
            .map_or(String::new(), |c| c.brand().trim().into()),
        cores: cores(),
        ram: sys.as_ref().map_or(0, |s| s.total_memory()),
        ram_free: sys.as_ref().map_or(0, |s| s.available_memory()),
        gpu,
        other_gpus: gpus.into_iter().map(|g| g.name).collect(),
    }
}

/// Just the free RAM. Much quicker than `look`. 0 means the system would not say.
pub fn ram_free() -> u64 {
    let ram = MemoryRefreshKind::nothing().with_ram();
    System::new_with_specifics(RefreshKind::nothing().with_memory(ram))
        .map_or(0, |s| s.available_memory())
}

pub fn cores() -> usize {
    System::physical_core_count().unwrap_or(0)
}

/// On Windows `sysinfo` counts only our own program, so ask the counter for all programs.
#[cfg(windows)]
fn used(_ours: Option<u64>) -> Option<u64> {
    crate::counters::Counters::open()?.sample()?.used
}
#[cfg(not(windows))]
fn used(all: Option<u64>) -> Option<u64> {
    all
}
