//! `thr-watch [SECONDS]` shows what the watcher sees, once a second. It changes nothing.
use std::time::{Duration, Instant};
use thr_watch::programs::Reader;
use thr_watch::rule::Room;
use thr_watch::watch::Watch;

fn main() {
    let seconds = std::env::args().nth(1).map_or(Some(10), |a| a.parse().ok());
    let Some(seconds) = seconds else {
        eprintln!("Usage: thr-watch [SECONDS]");
        std::process::exit(2);
    };
    let Some(mut reader) = Reader::new() else {
        eprintln!("The system would not list its programs");
        std::process::exit(1);
    };
    let mut watch = Watch::default();
    reader.look(); // loads are measured between two looks
    for second in 1..=seconds {
        std::thread::sleep(Duration::from_secs(1));
        let begun = Instant::now();
        let mut seen = reader.look();
        let took = begun.elapsed();
        let room = Room {
            vram: seen.vram_free,
            ram: Some(seen.ram_free),
        };
        let verdict = watch.step(Instant::now(), &seen, room, |_| None);
        let gb = |b: u64| b as f64 / 1e9;
        println!(
            "\n{second} s: {} programs, free: {} of graphics memory, {:.1} GB of RAM. The look took {} ms",
            seen.programs.len(),
            seen.vram_free
                .map_or("unknown".into(), |v| format!("{:.1} GB", gb(v))),
            gb(seen.ram_free),
            took.as_millis()
        );
        let weight = |p: &thr_watch::rule::Program| p.cpu + p.gpu + gb(p.vram) as f32 * 10.0;
        seen.programs
            .sort_by(|a, b| weight(b).total_cmp(&weight(a)));
        for p in seen.programs.iter().take(6) {
            println!(
                "  {:<28} {:<36} {:<7} processor {:>3.0}%  graphics {:>3.0}%  {:.1} GB",
                p.key,
                p.description.chars().take(36).collect::<String>(),
                format!("{:?}", p.priority()),
                p.cpu,
                p.gpu,
                gb(p.vram)
            );
        }
        if let Some(v) = verdict {
            println!("  Call: {:?}, because of {}", v.call, v.name);
        }
    }
}
