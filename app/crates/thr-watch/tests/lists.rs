//! 20 made-up program lists, written by a helper who had the rules but never saw the code.
//! First and only unseen run, 2026-12-23: 18 right, pass mark 18. The two misses (a Chinese meeting
//! app, model training in Python) were then fixed, so today's score is no longer an unseen one.
use serde::Deserialize;
use std::collections::BTreeMap;
use thr_watch::rule::{Call, Choice, Program, Room};

#[derive(Deserialize)]
struct List {
    name: String,
    vram_free_gb: Option<f64>,
    ram_free_gb: f64,
    choices: BTreeMap<String, Choice>,
    programs: Vec<Row>,
    expected: String,
    because: String,
}

#[derive(Deserialize)]
struct Row {
    file: String,
    description: String,
    folder: String,
    cpu: f32,
    gpu: f32,
    vram_gb: f64,
}

#[test]
fn all_20_lists_get_the_right_call() {
    let lists: Vec<List> = serde_json::from_str(include_str!("lists.json")).unwrap();
    assert_eq!(lists.len(), 20);
    let bytes = |gb: f64| (gb * 1e9) as u64;
    let mut right = 0;
    for l in &lists {
        let room = Room {
            vram: l.vram_free_gb.map(bytes),
            ram: Some(bytes(l.ram_free_gb)),
        };
        let choice = |file: &str| {
            let mut all = l.choices.iter();
            all.find(|(k, _)| k.eq_ignore_ascii_case(file))
                .map(|c| *c.1)
        };
        let calls = l.programs.iter().map(|r| {
            let p = Program {
                key: r.file.to_lowercase(),
                description: r.description.clone(),
                folder: r.folder.clone(),
                cpu: r.cpu,
                gpu: r.gpu,
                vram: bytes(r.vram_gb),
            };
            p.call(room, choice(&r.file))
        });
        let got = calls.max().unwrap_or(Call::Nothing);
        if format!("{got:?}").eq_ignore_ascii_case(&l.expected) {
            right += 1;
        } else {
            println!(
                "WRONG {}: got {got:?}, expected {} ({})",
                l.name, l.expected, l.because
            );
        }
    }
    println!("{right} of 20");
    assert_eq!(right, 20);
}
