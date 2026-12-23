//! Windows' own counters for graphics cards, the ones Task Manager shows. They cover every program.
//! (`sysinfo` reports only the memory our own program uses on Windows.)
use std::collections::HashMap;

/// What one program uses on one graphics card.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Use {
    /// Percent of the busiest part of the chip, as Task Manager counts it.
    pub busy: f32,
    pub memory: u64,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Sample {
    /// Memory in use on the card, by all programs together.
    pub used: Option<u64>,
    pub by_pid: HashMap<u32, Use>,
}

/// Names look like `pid_1234_luid_0x00000000_0x0000D3B5_phys_0_eng_0_engtype_3D`.
#[cfg_attr(not(windows), allow(dead_code))]
fn pid(name: &str) -> Option<u32> {
    name.strip_prefix("pid_")?.split('_').next()?.parse().ok()
}

/// `card` is the `luid_...` part that names the card.
#[cfg_attr(not(windows), allow(dead_code))]
fn add_up(
    card: &str,
    engines: &[(String, f64)],
    programs: &[(String, f64)],
    cards: &[(String, f64)],
) -> Sample {
    let on_card = |n: &str| n.to_lowercase().contains(card);
    let mut by_pid: HashMap<u32, Use> = HashMap::new();
    for (name, v) in engines.iter().filter(|(n, _)| on_card(n)) {
        if let Some(pid) = pid(name) {
            let u = by_pid.entry(pid).or_default();
            u.busy = u.busy.max(*v as f32);
        }
    }
    for (name, v) in programs.iter().filter(|(n, _)| on_card(n)) {
        if let Some(pid) = pid(name) {
            by_pid.entry(pid).or_default().memory += *v as u64;
        }
    }
    let mut used = cards.iter().filter(|(n, _)| on_card(n)).peekable();
    Sample {
        used: used
            .peek()
            .is_some()
            .then(|| used.map(|(_, v)| *v as u64).sum()),
        by_pid,
    }
}

#[cfg(windows)]
pub use win::Counters;

#[cfg(windows)]
mod win {
    use super::*;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};
    use windows::Win32::System::Performance::*;
    use windows::core::{HSTRING, PCWSTR};

    /// PDH_FMT_NOCAP100 from pdhmsg.h: do not cut values off at 100.
    const NO_CAP: u32 = 0x8000;

    pub struct Counters {
        query: PDH_HQUERY,
        engines: PDH_HCOUNTER,
        programs: PDH_HCOUNTER,
        cards: PDH_HCOUNTER,
        card: String,
    }

    // The handles are only used through &mut self or Drop, one thread at a time.
    unsafe impl Send for Counters {}

    impl Counters {
        /// None when the PC has no graphics card or Windows does not offer the counters.
        pub fn open() -> Option<Counters> {
            let card = biggest_card()?;
            let mut query = PDH_HQUERY::default();
            // SAFETY: plain calls. Every pointer is to a local that outlives the call.
            if unsafe { PdhOpenQueryW(PCWSTR::null(), 0, &mut query) } != 0 {
                return None;
            }
            let mut c = Counters {
                query,
                engines: PDH_HCOUNTER::default(),
                programs: PDH_HCOUNTER::default(),
                cards: PDH_HCOUNTER::default(),
                card,
            };
            let add = |path: &str, to: &mut PDH_HCOUNTER| unsafe {
                PdhAddEnglishCounterW(query, &HSTRING::from(path), 0, to) == 0
            };
            let ok = add(r"\GPU Engine(*)\Utilization Percentage", &mut c.engines)
                && add(r"\GPU Process Memory(*)\Dedicated Usage", &mut c.programs)
                && add(r"\GPU Adapter Memory(*)\Dedicated Usage", &mut c.cards);
            ok.then_some(c) // dropping it closes the query
        }

        /// How busy the chip is needs two samples, so the first one says 0 for that.
        pub fn sample(&mut self) -> Option<Sample> {
            // SAFETY: the query is open until drop.
            if unsafe { PdhCollectQueryData(self.query) } != 0 {
                return None;
            }
            Some(add_up(
                &self.card,
                &read(self.engines),
                &read(self.programs),
                &read(self.cards),
            ))
        }
    }

    impl Drop for Counters {
        fn drop(&mut self) {
            // SAFETY: closes the query and its counters once.
            unsafe { PdhCloseQuery(self.query) };
        }
    }

    fn read(counter: PDH_HCOUNTER) -> Vec<(String, f64)> {
        let format = PDH_FMT(PDH_FMT_DOUBLE.0 | NO_CAP);
        let (mut bytes, mut count) = (0u32, 0u32);
        // SAFETY: the first call only asks for the size. The second gets a buffer of that size,
        // aligned for the items, and the names in it are read before the buffer is freed.
        unsafe {
            PdhGetFormattedCounterArrayW(counter, format, &mut bytes, &mut count, None);
            if bytes == 0 {
                return Vec::new();
            }
            let size = std::mem::size_of::<PDH_FMT_COUNTERVALUE_ITEM_W>();
            let mut items: Vec<PDH_FMT_COUNTERVALUE_ITEM_W> =
                Vec::with_capacity((bytes as usize).div_ceil(size));
            let at = items.as_mut_ptr();
            if PdhGetFormattedCounterArrayW(counter, format, &mut bytes, &mut count, Some(at)) != 0
            {
                return Vec::new();
            }
            std::slice::from_raw_parts(at, count as usize)
                .iter()
                .filter(|i| i.FmtValue.CStatus <= 1) // 0 and 1 mean the value is good
                .filter_map(|i| {
                    Some((i.szName.to_string().ok()?, i.FmtValue.Anonymous.doubleValue))
                })
                .collect()
        }
    }

    /// The card with the most memory of its own, named the way the counters name it.
    fn biggest_card() -> Option<String> {
        // SAFETY: plain DXGI calls that only read.
        unsafe {
            let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
            let cards = (0..).map_while(|i| factory.EnumAdapters1(i).ok());
            let best = cards
                .filter_map(|a| a.GetDesc1().ok())
                .max_by_key(|d| d.DedicatedVideoMemory)?;
            let luid = best.AdapterLuid;
            Some(format!(
                "luid_0x{:08x}_0x{:08x}_",
                luid.HighPart, luid.LowPart
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adds_up_only_the_right_card() {
        let row = |n: &str, v: f64| (n.to_string(), v);
        let s = add_up(
            "luid_0x00000000_0x0000d3b5_",
            &[
                row(
                    "pid_12_luid_0x00000000_0x0000D3B5_phys_0_eng_0_engtype_3D",
                    40.0,
                ),
                row(
                    "pid_12_luid_0x00000000_0x0000D3B5_phys_0_eng_5_engtype_VideoEncode",
                    55.5,
                ),
                row(
                    "pid_12_luid_0x00000000_0x0000AAAA_phys_0_eng_0_engtype_3D",
                    99.0,
                ),
                row("something else", 1.0),
            ],
            &[row("pid_7_luid_0x00000000_0x0000D3B5_phys_0", 2e9)],
            &[
                row("luid_0x00000000_0x0000D3B5_phys_0", 5e9),
                row("luid_0x00000000_0x0000AAAA_phys_0", 1e9),
            ],
        );
        assert_eq!(s.used, Some(5_000_000_000));
        assert_eq!(
            s.by_pid[&12],
            Use {
                busy: 55.5,
                memory: 0
            }
        );
        assert_eq!(
            s.by_pid[&7],
            Use {
                busy: 0.0,
                memory: 2_000_000_000
            }
        );
        assert_eq!(s.by_pid.len(), 2);
        assert_eq!(add_up("luid_none", &[], &[], &[]).used, None);
    }
}
