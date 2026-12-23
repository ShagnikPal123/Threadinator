use std::path::PathBuf;
use std::process::ExitCode;
use thr_check::fit::Dial;
use thr_check::models::{known_places, preset, scan};
use thr_check::{pc, report};

const HELP: &str = "thr-check [options] [FOLDER...]
  Shows what this PC has, the models on it, and which fit. Only reads: nothing is moved or changed.
  No folder: looks where Ollama, LM Studio, Hugging Face, llama.cpp and Jan keep models.
  --dial low|medium|high|xhigh|max   how much of the PC the AI may use (default: high)
  --engine DIR                       llama.cpp folder, for exact sizes (or set THR_ENGINE)
  --json                             the same report for other programs
  --preset [--pictures]              a llama.cpp router preset for the models found";

fn main() -> ExitCode {
    let mut dial = Dial::High;
    let mut engine = std::env::var_os("THR_ENGINE").map(PathBuf::from);
    let (mut json, mut write_preset, mut pictures) = (false, false, false);
    let mut folders = Vec::new();
    let mut args = std::env::args_os().skip(1);
    while let Some(a) = args.next() {
        match a.to_str() {
            Some("--dial") => match args.next().and_then(|v| Dial::parse(v.to_str()?)) {
                Some(d) => dial = d,
                None => return usage("--dial needs low, medium, high, xhigh or max"),
            },
            Some("--engine") => match args.next() {
                Some(d) => engine = Some(d.into()),
                None => return usage("--engine needs a folder"),
            },
            Some("--json") => json = true,
            Some("--preset") => write_preset = true,
            Some("--pictures") => pictures = true,
            Some("-h" | "--help") => {
                println!("{HELP}");
                return ExitCode::SUCCESS;
            }
            Some(s) if s.starts_with("--") => return usage(&format!("unknown option {s}")),
            _ => folders.push(("your folder".to_string(), PathBuf::from(a))),
        }
    }
    let places = if folders.is_empty() {
        known_places()
    } else {
        folders
    };
    let found = scan(&places);
    if write_preset {
        let (text, left_out) = preset(&found.models, pictures);
        print!("{text}");
        for (p, why) in left_out {
            eprintln!("left out {}: {why}", p.display());
        }
        return ExitCode::SUCCESS;
    }
    let r = report::build(pc::look(), dial, &places, found, engine.as_deref());
    if json {
        println!("{}", serde_json::to_string_pretty(&r).expect("plain data"));
    } else {
        print(&r);
    }
    ExitCode::SUCCESS
}

fn usage(why: &str) -> ExitCode {
    eprintln!("{why}\n\n{HELP}");
    ExitCode::from(2)
}

fn print(r: &report::Report) {
    use report::gb;
    println!("This PC");
    println!("  Processor      {}, {} cores", r.pc.cpu, r.pc.cores);
    println!(
        "  Memory         {}, {} free",
        gb(r.pc.ram),
        gb(r.pc.ram_free)
    );
    match &r.pc.gpu {
        Some(g) => println!(
            "  Graphics card  {}, {}, {}",
            g.name,
            gb(g.vram),
            g.used
                .map_or("use unknown".into(), |u| format!("{} in use", gb(u)))
        ),
        None => println!("  Graphics card  none with its own memory was found"),
    }
    let card = match &r.pc.gpu {
        Some(_) => format!("{} on the graphics card and ", gb(r.limits.vram)),
        None => String::new(),
    };
    println!(
        "\nDial: {}. The AI may use {card}{} of RAM.\n",
        r.dial.name(),
        gb(r.limits.ram)
    );
    for m in &r.models {
        let predicted = if m.need.is_some() { " (predicted)" } else { "" };
        println!("{}\n  {}. {}{predicted}", m.name, m.label, m.why);
        if m.need.is_none() {
            println!("  from {}", m.from);
            continue;
        }
        println!(
            "  {} | {} | {:.2} bits | context {} | tools: {} | from {}",
            m.what,
            gb(m.bytes),
            m.bits,
            m.context,
            if m.tools { "yes" } else { "no" },
            m.from
        );
    }
    for s in &r.skipped {
        println!("skipped {}: {}", s.path.display(), s.why);
    }
    println!("{} models, {} skipped", r.models.len(), r.skipped.len());
}
