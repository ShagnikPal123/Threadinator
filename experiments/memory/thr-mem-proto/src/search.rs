//! Search over plain Markdown files. The files are the truth; the index is rebuilt from them.
use rusqlite::{params, Connection};
use std::{collections::HashMap, fs, path::Path};

const STOP: &str = " a an the i me my we our us you your it its is are was were be been do did does done to of in on at for from by with and or but if so as that this these those what which who whom how when where why can could should would will shall may might have has had not no yes there their they them he she his her about into out up down over again any some all just get got go goes went say said tell me please thing things stuff again ";

pub struct Index { db: Connection, pub files: Vec<String> }

fn walk(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() { walk(&p, out) } else if p.extension().is_some_and(|x| x == "md") { out.push(p) }
    }
}

pub fn words(q: &str) -> Vec<String> {
    let mut v: Vec<String> = q.to_lowercase().replace(['\'', '’'], "").split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty() && !STOP.contains(&format!(" {w} "))).map(String::from).collect();
    v.dedup(); v
}

impl Index {
    pub fn build(root: &Path) -> rusqlite::Result<Self> {
        let mut paths = vec![]; walk(root, &mut paths); paths.sort();
        let db = Connection::open_in_memory()?;
        db.execute_batch("create virtual table f using fts5(path, title, body, tokenize='porter unicode61'); begin")?;
        // INDEX.md describes the other files, so its lines help find them. It is never an answer itself.
        let idx = fs::read_to_string(root.join("INDEX.md")).unwrap_or_default();
        let mut files = vec![];
        for p in paths {
            let rel = p.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/");
            if rel == "INDEX.md" { continue }
            let body = fs::read_to_string(&p).unwrap_or_default();
            let title = body.lines().find(|l| l.starts_with('#')).unwrap_or("").trim_start_matches('#').to_string();
            let about: String = idx.lines().filter(|l| l.contains(&rel)).collect::<Vec<_>>().join(" ").replace(&rel, " ");
            db.execute("insert into f(rowid,path,title,body) values(?,?,?,?)", params![files.len() as i64 + 1, rel.replace(['/', '-', '.'], " "), format!("{title} {about}"), body])?;
            files.push(rel);
        }
        db.execute_batch("commit")?;
        Ok(Index { db, files })
    }

    /// Word search. Any word may match; rare words count more (BM25).
    pub fn by_words(&self, q: &str) -> rusqlite::Result<Vec<(usize, f64)>> {
        let w = words(q);
        if w.is_empty() { return Ok(vec![]) }
        let m = w.iter().map(|x| format!("\"{x}\"")).collect::<Vec<_>>().join(" OR ");
        // How much of the question do the notes cover at all? One weak common word must not look like a sure hit.
        let n = self.files.len() as f64;
        let (mut all, mut sets) = (0.0, vec![]);
        for x in &w {
            let mut s = self.db.prepare_cached("select rowid from f where f match ?")?;
            let ids: Vec<i64> = s.query_map([format!("\"{x}\"")], |r| r.get(0))?.collect::<Result<_, _>>()?;
            let idf = (1.0 + (n - ids.len() as f64 + 0.5) / (ids.len() as f64 + 0.5)).ln();
            all += idf; sets.push((ids, idf));
        }
        let mut s = self.db.prepare_cached("select rowid, bm25(f, 2.0, 3.0, 1.0) r from f where f match ? order by r limit 50")?;
        let r: Vec<(usize, f64)> = s.query_map([m], |r| Ok((r.get::<_, i64>(0)? as usize - 1, -r.get::<_, f64>(1)?)))?.collect::<Result<_, _>>()?;
        let Some(&(first, top)) = r.first() else { return Ok(r) };
        let cover: f64 = sets.iter().filter(|(ids, _)| ids.contains(&(first as i64 + 1))).map(|x| x.1).sum::<f64>() / all;
        Ok(r.into_iter().map(|(i, x)| (i, x / top.max(1e-9) * cover)).collect())
    }
}

/// Small table of word meanings (a "static embedding"): one row of numbers per word piece, averaged.
pub struct Meaning { vocab: HashMap<String, usize>, dim: usize, data: Vec<f32>, unk: usize }
impl Meaning {
    pub fn load(dir: &Path) -> Option<Self> {
        let t: serde_json::Value = serde_json::from_slice(&fs::read(dir.join("tokenizer.json")).ok()?).ok()?;
        let vocab: HashMap<String, usize> = t["model"]["vocab"].as_object()?.iter().map(|(k, v)| (k.clone(), v.as_u64().unwrap() as usize)).collect();
        let b = fs::read(dir.join("model.safetensors")).ok()?;
        let n = u64::from_le_bytes(b[..8].try_into().ok()?) as usize;
        let head: serde_json::Value = serde_json::from_slice(&b[8..8 + n]).ok()?;
        let e = &head["embeddings"];
        if e["dtype"] != "F32" { return None }
        let dim = e["shape"][1].as_u64()? as usize;
        let (s, z) = (e["data_offsets"][0].as_u64()? as usize, e["data_offsets"][1].as_u64()? as usize);
        let data = b[8 + n + s..8 + n + z].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let unk = *vocab.get("[UNK]").unwrap_or(&usize::MAX);
        Some(Meaning { vocab, dim, data, unk })
    }
    fn pieces(&self, text: &str) -> Vec<usize> {
        let mut out = vec![];
        for w in text.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()) {
            let c: Vec<char> = w.chars().collect(); let (mut i, mut got) = (0, vec![]);
            while i < c.len() {
                let mut j = c.len(); let mut hit = None;
                while j > i {
                    let s: String = (if i > 0 { "##" } else { "" }).to_string() + &c[i..j].iter().collect::<String>();
                    if let Some(k) = self.vocab.get(&s) { hit = Some(*k); break }
                    j -= 1;
                }
                match hit { Some(k) => { got.push(k); i = j } None => { got = vec![]; break } }
            }
            out.extend(got.into_iter().filter(|k| *k != self.unk));
        }
        out
    }
    pub fn vec(&self, text: &str) -> Vec<f32> {
        let mut v = vec![0f32; self.dim];
        for k in self.pieces(text) { for (a, b) in v.iter_mut().zip(&self.data[k * self.dim..(k + 1) * self.dim]) { *a += b } }
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
        v.iter_mut().for_each(|x| *x /= n); v
    }
}

/// Where meaning numbers come from: the small table above, or a small model in llama-server on this PC.
pub enum Embedder { Table(Meaning), Server { addr: String, query: &'static str, passage: &'static str } }
impl Embedder {
    /// `FOLDER` holding a table, or `127.0.0.1:PORT,bge|gemma|qwen` (each model wants its own wording).
    pub fn open(s: &str) -> Option<Self> {
        let Some((addr, kind)) = s.split_once(',') else { return Meaning::load(Path::new(s)).map(Embedder::Table) };
        let (query, passage) = match kind {
            "bge" => ("Represent this sentence for searching relevant passages: ", ""),
            "gemma" => ("task: search result | query: ", "title: none | text: "),
            "qwen" => ("Instruct: Given a question, find the personal note that answers it\nQuery:", ""),
            _ => return None,
        };
        Some(Embedder::Server { addr: addr.into(), query, passage })
    }
    fn post(addr: &str, texts: &[String]) -> Vec<Vec<f32>> {
        use std::io::{Read, Write};
        let body = serde_json::json!({ "input": texts }).to_string();
        let mut c = std::net::TcpStream::connect(addr).expect("embedding server is not running");
        c.set_nodelay(true).unwrap();
        write!(c, "POST /v1/embeddings HTTP/1.0\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        let mut r = String::new(); c.read_to_string(&mut r).unwrap();
        let j: serde_json::Value = serde_json::from_str(&r[r.find("\r\n\r\n").unwrap() + 4..]).expect("bad answer");
        let d = j["data"].as_array().unwrap_or_else(|| panic!("{j}"));
        let mut out = vec![vec![]; d.len()];
        for x in d {
            let mut v: Vec<f32> = x["embedding"].as_array().unwrap().iter().map(|n| n.as_f64().unwrap() as f32).collect();
            let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9); v.iter_mut().for_each(|x| *x /= n);
            out[x["index"].as_u64().unwrap() as usize] = v;
        }
        out
    }
    pub fn passages(&self, t: &[String]) -> Vec<Vec<f32>> {
        match self {
            Embedder::Table(m) => t.iter().map(|x| m.vec(x)).collect(),
            Embedder::Server { addr, passage, .. } => t.chunks(16).flat_map(|c| Self::post(addr, &c.iter().map(|x| format!("{passage}{x}")).collect::<Vec<_>>())).collect(),
        }
    }
    pub fn question(&self, q: &str) -> Vec<f32> {
        match self { Embedder::Table(m) => m.vec(&words(q).join(" ")), Embedder::Server { addr, query, .. } => Self::post(addr, &[format!("{query}{q}")]).remove(0) }
    }
}

/// Meaning vectors for each heading section or bullet, so one line can match on its own.
pub struct MeaningIndex { pub parts: Vec<(usize, Vec<f32>)> }
impl MeaningIndex {
    pub fn build(root: &Path, ix: &Index, m: &Embedder) -> Self {
        let (mut who, mut texts) = (vec![], vec![]);
        for (i, f) in ix.files.iter().enumerate() {
            let body = fs::read_to_string(root.join(f)).unwrap_or_default();
            let title = body.lines().next().unwrap_or("").to_string();
            who.push(i); texts.push(body.chars().take(1500).collect());
            for l in body.lines().skip(1).filter(|l| l.len() > 20) { who.push(i); texts.push(format!("{title} {l}")) }
        }
        MeaningIndex { parts: who.into_iter().zip(m.passages(&texts)).collect() }
    }
    pub fn find(&self, q: &str, m: &Embedder, n: usize) -> Vec<(usize, f64)> {
        let v = m.question(q);
        let mut best = vec![-1f32; n];
        for (i, p) in &self.parts { let d: f32 = p.iter().zip(&v).map(|(a, b)| a * b).sum(); if d > best[*i] { best[*i] = d } }
        let mut r: Vec<_> = best.into_iter().enumerate().map(|(i, s)| (i, s as f64)).collect();
        r.sort_by(|a, b| b.1.total_cmp(&a.1)); r
    }
}

/// Word score (0 to 1, how much of the question's words are covered) plus `w` times the meaning score.
pub fn blend(a: &[(usize, f64)], b: &[(usize, f64)], w: f64) -> Vec<(usize, f64)> {
    let mut s: HashMap<usize, f64> = b.iter().map(|(i, x)| (*i, w * x)).collect();
    for (i, x) in a { *s.entry(*i).or_default() += x }
    let mut r: Vec<_> = s.into_iter().collect();
    r.sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0))); r
}
