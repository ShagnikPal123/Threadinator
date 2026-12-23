//! thr-mem-proto test SET_FOLDER [MEANING_FOLDER]   runs the questions and the secret filter
//! thr-mem-proto speed SET_FOLDER [MEANING_FOLDER]  times search on many copies of the notes
//! thr-mem-proto ask MEMORY_FOLDER "question"       |  thr-mem-proto clean < text
mod filter; mod search;
use search::*;
use serde_json::Value;
use std::{env, fs, io::Read, path::Path, time::Instant};

fn rows(p: &Path) -> Vec<Value> { fs::read_to_string(p).unwrap().lines().filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(l).unwrap()).collect() }

fn test(dir: &Path, md: Option<&str>) {
    let mem = dir.join("memory");
    if mem.is_dir() { search_test(dir, &mem, md) }
    let (mut kept, s) = (0, rows(&dir.join("secrets.jsonl")));
    for r in &s {
        let (out, _) = filter::clean(r["text"].as_str().unwrap());
        let left: Vec<&str> = r["secret"].as_array().unwrap().iter().map(|x| x.as_str().unwrap()).filter(|p| out.contains(p)).collect();
        if !left.is_empty() { kept += 1; println!("    LEAK {} {} -> {out:?}", r["id"], r["type"]) }
        if filter::clean(&out).0 != out { println!("    UNSTABLE {} {out:?} -> {:?}", r["id"], filter::clean(&out).0) }
    }
    println!("filter: {}/{} secrets removed", s.len() - kept, s.len());
    let (mut hurt, h) = (0, rows(&dir.join("harmless.jsonl")));
    for r in &h { let t = r["text"].as_str().unwrap(); let (out, _) = filter::clean(t); if out != t { hurt += 1; println!("    FALSE ALARM {} {out:?}", r["id"]) } }
    println!("filter: {}/{} harmless lines left alone", h.len() - hurt, h.len());
}

fn speed(dir: &Path, md: Option<&str>) {
    let qs = rows(&dir.join("questions.jsonl"));
    let src = Index::build(&dir.join("memory")).unwrap().files;
    for copies in [1usize, 50] {
        let tmp = env::temp_dir().join(format!("thr-mem-speed-{}-{copies}", std::process::id()));
        for c in 0..copies { for f in &src { let p = tmp.join(format!("c{c}")).join(f); fs::create_dir_all(p.parent().unwrap()).unwrap(); fs::copy(dir.join("memory").join(f), p).unwrap(); } }
        let t = Instant::now(); let ix = Index::build(&tmp).unwrap(); let tb = t.elapsed();
        let t = Instant::now(); let m = md.and_then(Embedder::open); let tl = t.elapsed();
        let t = Instant::now(); let mi = m.as_ref().map(|m| { let one = MeaningIndex::build(&dir.join("memory"), &Index::build(&dir.join("memory")).unwrap(), m); let nf = src.len(); MeaningIndex { parts: (0..copies).flat_map(|c| one.parts.iter().map(move |(i, v)| (c * nf + i, v.clone())).collect::<Vec<_>>()).collect() } }); let tm = t.elapsed();
        let mut ms = vec![];
        for _ in 0..5 { for q in &qs {
            let text = q["q"].as_str().unwrap(); let t = Instant::now();
            let a = ix.by_words(text).unwrap();
            if let (Some(m), Some(mi)) = (&m, &mi) { std::hint::black_box(blend(&a, &mi.find(text, m, ix.files.len()), 2.0)); }
            ms.push(t.elapsed().as_secs_f64() * 1e3);
        } }
        ms.sort_by(f64::total_cmp);
        println!("{} files: middle {:.2} ms, slowest {:.2} ms (index built in {:.0} ms, meaning table loaded in {:.0} ms, meaning numbers for one copy in {:.0} ms)", ix.files.len(), ms[ms.len() / 2], ms[ms.len() - 1], tb.as_secs_f64() * 1e3, tl.as_secs_f64() * 1e3, tm.as_secs_f64() * 1e3);
        fs::remove_dir_all(&tmp).unwrap();
    }
}

fn main() {
    let a: Vec<String> = env::args().collect();
    let p = |i: usize| a.get(i).map(Path::new);
    match a.get(1).map(String::as_str) {
        Some("test") => test(p(2).expect("folder"), a.get(3).map(String::as_str)),
        Some("speed") => speed(p(2).expect("folder"), a.get(3).map(String::as_str)),
        Some("ask") => { let ix = Index::build(p(2).expect("folder")).unwrap(); for (i, s) in ix.by_words(&a[3]).unwrap().iter().take(3) { println!("{s:.2}  {}", ix.files[*i]) } }
        Some("clean") => { let mut t = String::new(); std::io::stdin().read_to_string(&mut t).unwrap(); print!("{}", filter::clean(&t).0) }
        // Shows what the filter would take out of real files, with a little text around it.
        Some("scan") => { let (mut n, mut b) = (0, 0); for f in &a[2..] { let Ok(t) = fs::read_to_string(f) else { continue }; n += 1; b += t.len(); for h in filter::find(&t) {
            let s = t[..h.start].char_indices().rev().nth(50).map_or(0, |x| x.0); println!("{f}: [{}] ...{} >>{}<<", h.kind, t[s..h.start].replace('\n', " / "), &t[h.start..h.end]) } } println!("{n} files, {b} bytes") }
        _ => eprintln!("use: test | speed | ask | clean"),
    }
}

fn search_test(dir: &Path, mem: &Path, md: Option<&str>) {
    let ix = Index::build(mem).unwrap();
    let m = md.and_then(Embedder::open);
    let mi = m.as_ref().map(|m| MeaningIndex::build(mem, &ix, m));
    let qs = rows(&dir.join("questions.jsonl"));
    let mut ways: Vec<(String, f64)> = vec![("words only".into(), 0.0)];
    if m.is_some() { ways.push(("meaning only".into(), -1.0)); for w in [0.5, 1.0, 2.0, 4.0] { ways.push((format!("words + {w} meaning"), w)) } }
    for (name, w) in ways {
        let (mut t1, mut t3, mut same, mut miss) = (0, 0, 0, vec![]);
        for q in &qs {
            let text = q["q"].as_str().unwrap();
            let good: Vec<&str> = q["files"].as_array().unwrap().iter().map(|x| x.as_str().unwrap()).collect();
            let a = ix.by_words(text).unwrap();
            let r = match (&m, &mi) { (Some(m), Some(mi)) if w != 0.0 => { let b = mi.find(text, m, ix.files.len()); if w < 0.0 { b } else { blend(&a, &b, w) } } _ => a };
            let pos = r.iter().position(|(i, _)| good.contains(&ix.files[*i].as_str()));
            if pos == Some(0) { t1 += 1; if q["kind"] == "same-words" { same += 1 } } else { miss.push(format!("    MISS {text:?} want {} rank {:?} got {}", good[0], pos.map(|p| p + 1), r.first().map_or("nothing", |x| &ix.files[x.0]))) }
            if pos.is_some_and(|p| p < 3) { t3 += 1 }
        }
        println!("search [{name}]: first place {t1}/{} (same words {same}, different words {}), in top 3 {t3}", qs.len(), t1 - same);
        for l in miss { println!("{l}") }
    }
}
