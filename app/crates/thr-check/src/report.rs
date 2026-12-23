//! Everything the Models page and the command line show.
use crate::fit::{self, Dial, Fit, Limits, Need, Plan};
use crate::models::{Kind, Model, Scan};
use crate::pc::Pc;
use serde::Serialize;
use std::path::{Path, PathBuf};

#[derive(Debug, Serialize)]
pub struct Report {
    pub pc: Pc,
    pub dial: Dial,
    pub limits: Limits,
    pub models: Vec<Row>,
    pub skipped: Vec<Skipped>,
    pub places: Vec<Place>,
}

#[derive(Debug, Serialize)]
pub struct Row {
    pub name: String,
    pub what: String,
    pub from: String,
    pub path: PathBuf,
    pub bytes: u64,
    pub bits: f64,
    pub context: u64,
    pub tools: bool,
    pub need: Option<Need>,
    pub label: String,
    pub why: String,
}

#[derive(Debug, Serialize)]
pub struct Skipped {
    pub path: PathBuf,
    pub why: String,
}

#[derive(Debug, Serialize)]
pub struct Place {
    pub app: String,
    pub path: PathBuf,
    pub there: bool,
}

/// 1 GB is 1,000,000,000 bytes, as on the box of a disk.
pub fn gb(bytes: u64) -> String {
    if bytes > 0 && bytes < 100_000_000 {
        return format!("{:.0} MB", (bytes as f64 / 1e6).max(1.0));
    }
    format!("{:.1} GB", bytes as f64 / 1e9)
}

pub fn build(
    pc: Pc,
    dial: Dial,
    places: &[(String, PathBuf)],
    scan: Scan,
    engine: Option<&Path>,
) -> Report {
    Report {
        limits: dial.limits(&pc),
        models: rows(&scan.models, dial, &pc, engine),
        skipped: scan
            .skipped
            .into_iter()
            .map(|(path, why)| Skipped { path, why })
            .collect(),
        places: places
            .iter()
            .map(|(app, path)| Place {
                app: app.clone(),
                there: path.exists(),
                path: path.clone(),
            })
            .collect(),
        pc,
        dial,
    }
}

/// Four at a time, because the engine may need a second for each big file.
fn rows(models: &[Model], dial: Dial, pc: &Pc, engine: Option<&Path>) -> Vec<Row> {
    let mut out = Vec::new();
    for four in models.chunks(4) {
        std::thread::scope(|s| {
            let jobs: Vec<_> = four
                .iter()
                .map(|m| s.spawn(move || row(m, dial, pc, engine)))
                .collect();
            out.extend(jobs.into_iter().map(|j| j.join().expect("row")));
        });
    }
    out
}

fn row(m: &Model, dial: Dial, pc: &Pc, engine: Option<&Path>) -> Row {
    let plan = m.runnable().then(|| fit::plan_model(engine, m, dial, pc));
    let (label, why) = match &plan {
        Some(p) => words(p, m, dial, pc),
        None => match &m.kind {
            Kind::Projector | Kind::Drafter => {
                ("Add-on".into(), "Works with a bigger model".into())
            }
            Kind::Search => (
                "Search helper".into(),
                "Finds texts by meaning. Cannot chat".into(),
            ),
            Kind::NotRunnable(why) => ("Cannot run".into(), why.clone()),
            _ => ("Cannot run".into(), m.what()),
        },
    };
    Row {
        name: m.name.clone(),
        what: m.what(),
        from: m.found_in.clone(),
        path: m.path.clone(),
        bytes: m.bytes,
        bits: m.bits_per_weight(),
        context: m.header.context,
        tools: m.header.template_mentions_tools,
        need: plan.map(|p| p.need),
        label,
        why,
    }
}

fn words(plan: &Plan, m: &Model, dial: Dial, pc: &Pc) -> (String, String) {
    let (need, moe) = (&plan.need, m.kind == Kind::Moe);
    let l = dial.limits(pc);
    let size = match need.most {
        Some(m) if m == need.least => format!("about {}", gb(m)),
        Some(m) => format!("{} to {}", gb(need.least), gb(m)),
        None => format!("at least {}", gb(need.least)),
    };
    let (label, mut why) = match plan.fit {
        Fit::Fits => (
            "Fits".to_string(),
            format!("Needs {size} of {}", gb(l.vram)),
        ),
        Fit::FitsWithRam if pc.gpu.is_none() => (
            "Fits in RAM".into(),
            format!("Needs {size}. Slow: no graphics card with its own memory was found"),
        ),
        Fit::FitsWithRam => (
            "Fits with RAM".into(),
            format!(
                "Needs {size}, more than {} on the graphics card. {}",
                gb(l.vram),
                if moe {
                    "Slower: some experts stay in RAM"
                } else {
                    "Much slower: part of it stays in RAM"
                }
            ),
        ),
        Fit::NeedsHigher(d) => (
            "Needs a higher setting".into(),
            format!(
                "Needs {size}. Works at {}{}",
                d.name(),
                if pc.gpu.is_none() || need.most.is_some_and(|m| m <= d.limits(pc).vram) {
                    ""
                } else {
                    ", with part of it in RAM"
                }
            ),
        ),
        Fit::TooBig => (
            "Too big".into(),
            if need.least > pc.ram.saturating_add(l.vram) {
                format!("Needs {size}, more than this PC has")
            } else {
                format!("Needs {size}, more than is free now. Close other programs first")
            },
        ),
        Fit::NotSure => (
            "Not sure".into(),
            format!(
                "Needs {size}, and the limit is {}. The first load will tell",
                gb(if pc.gpu.is_none() { l.ram } else { l.vram })
            ),
        ),
    };
    let longest = match m.header.context {
        0 => fit::CONTEXT,
        c => c.min(fit::CONTEXT),
    };
    if plan.context < longest {
        why += &format!(
            ". To fit, a chat holds {} tokens instead of {longest}",
            plan.context
        );
    }
    // Windows does not fail when the card is full, it gets slow, so say it before loading.
    if label == "Fits"
        && let Some((vram, used)) = pc.gpu.as_ref().and_then(|g| Some((g.vram, g.used?)))
    {
        let free = vram.saturating_sub(used).saturating_sub(1_100_000_000);
        if need.most.is_some_and(|m| m > free) {
            why += &format!(
                ". Close something first: other programs use {} now",
                gb(used)
            );
        }
    }
    (label, why)
}
