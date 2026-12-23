//! Finds models already on this PC, so nothing has to be downloaded twice.
use crate::gguf;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::{env, fs, io};

const MAX_DEPTH: u8 = 8;

#[derive(Debug, Clone, PartialEq)]
pub enum Kind {
    Dense,
    Moe,
    /// A picture or sound add-on, not a model by itself.
    Projector,
    /// A small helper that guesses words ahead for one bigger model.
    Drafter,
    /// Finds texts by meaning. It cannot chat.
    Search,
    /// Needs a different engine, named here.
    OtherEngine(String),
    /// A word list or an adapter: listed as not runnable.
    NotRunnable(String),
}

#[derive(Debug, Clone)]
pub struct Model {
    pub name: String,
    pub found_in: String,
    pub path: PathBuf,
    pub bytes: u64,
    pub header: gguf::Header,
    pub kind: Kind,
    pub projector: Option<PathBuf>,
}

impl Model {
    pub fn bits_per_weight(&self) -> f64 {
        self.bytes.saturating_sub(self.header.header_bytes) as f64 * 8.0
            / self.header.params.max(1) as f64
    }
    /// What it is, in plain words.
    pub fn what(&self) -> String {
        match &self.kind {
            Kind::Dense => "dense".into(),
            Kind::Moe => format!(
                "experts, {} of {} used per word",
                self.header.experts_used, self.header.experts
            ),
            Kind::Projector => "picture add-on".into(),
            Kind::Drafter => "helper that guesses words ahead (drafter)".into(),
            Kind::Search => "helper that finds texts by meaning".into(),
            Kind::OtherEngine(e) => format!("needs the {e} engine"),
            Kind::NotRunnable(why) => format!("cannot run: {why}"),
        }
    }
    pub fn runnable(&self) -> bool {
        matches!(self.kind, Kind::Dense | Kind::Moe)
    }
}

#[derive(Debug, Default)]
pub struct Scan {
    pub models: Vec<Model>,
    /// Files we could not use, with the reason in plain words.
    pub skipped: Vec<(PathBuf, String)>,
}

/// Folders where well-known apps keep models. Missing ones are ignored. Never scans the whole disk.
pub fn known_places() -> Vec<(String, PathBuf)> {
    let var = |k: &str| env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    let home = var("USERPROFILE")
        .or_else(|| var("HOME"))
        .unwrap_or_default();
    let mut out = vec![
        (
            "Ollama",
            var("OLLAMA_MODELS").unwrap_or(home.join(".ollama/models")),
        ),
        ("LM Studio", home.join(".lmstudio/models")),
        (
            "LM Studio (old folder)",
            home.join(".cache/lm-studio/models"),
        ),
        (
            "Hugging Face",
            var("HF_HUB_CACHE")
                .or_else(|| var("HF_HOME").map(|p| p.join("hub")))
                .unwrap_or(home.join(".cache/huggingface/hub")),
        ),
        (
            "llama.cpp",
            var("LLAMA_CACHE").unwrap_or(home.join(".cache/llama.cpp")),
        ),
    ];
    if let Some(local) = var("LOCALAPPDATA") {
        out.push(("llama.cpp", local.join("llama.cpp")));
    }
    if let Some(roaming) = var("APPDATA") {
        out.push(("Jan", roaming.join("Jan/data/llamacpp/models")));
    }
    out.into_iter().map(|(n, p)| (n.to_string(), p)).collect()
}

pub fn scan(places: &[(String, PathBuf)]) -> Scan {
    let mut found = Scan::default();
    let mut seen = HashSet::new();
    for (app, root) in places {
        let mut files = Vec::new();
        if root.join("manifests").is_dir() && root.join("blobs").is_dir() {
            ollama_files(root, &mut files, &mut found.skipped);
        } else {
            gguf_files(root, 0, &mut files);
        }
        files.sort();
        for (path, label) in files {
            // The same file can be reachable twice, for example through a Hugging Face link.
            let real = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
            if !seen.insert(real) {
                continue;
            }
            match inspect(&path, label, app) {
                Ok(Some(m)) => found.models.push(m),
                Ok(None) => {}
                Err(e) => found.skipped.push((path, e.to_string())),
            }
        }
    }
    attach_projectors(&mut found.models);
    found
}

fn gguf_files(dir: &Path, depth: u8, out: &mut Vec<(PathBuf, Option<String>)>) {
    if dir.is_file() {
        return out.push((dir.into(), None)); // the owner picked one file
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for path in entries.flatten().map(|e| e.path()) {
        let is_link = fs::symlink_metadata(&path)
            .map(|m| m.is_symlink())
            .unwrap_or(true);
        if path.is_dir() {
            // Following folder links could loop or leave the model folder.
            if !is_link && depth < MAX_DEPTH {
                gguf_files(&path, depth + 1, out);
            }
        } else if path
            .extension()
            .is_some_and(|x| ["gguf", "basalt"].iter().any(|k| x.eq_ignore_ascii_case(k)))
        {
            out.push((path, None));
        }
    }
}

/// Ollama hides models as blobs named by checksum. Its manifests say which is which.
fn ollama_files(
    root: &Path,
    out: &mut Vec<(PathBuf, Option<String>)>,
    skipped: &mut Vec<(PathBuf, String)>,
) {
    fn walk(dir: &Path, depth: u8, out: &mut Vec<PathBuf>) {
        for path in fs::read_dir(dir)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
        {
            if path.is_dir() && depth < MAX_DEPTH {
                walk(&path, depth + 1, out);
            } else if path.is_file() {
                out.push(path);
            }
        }
    }
    let manifests = root.join("manifests");
    let mut list = Vec::new();
    walk(&manifests, 0, &mut list);
    for file in list {
        let json: Option<serde_json::Value> = fs::read(&file)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok());
        let blob = json.as_ref().and_then(|j| {
            j["layers"].as_array()?.iter().find_map(|l| {
                (l["mediaType"] == "application/vnd.ollama.image.model").then_some(())?;
                let hash = l["digest"].as_str()?.strip_prefix("sha256:")?;
                // The checksum becomes part of a path, so accept nothing but hex.
                (hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()))
                    .then(|| root.join("blobs").join(format!("sha256-{hash}")))
            })
        });
        let parts: Vec<_> = file
            .strip_prefix(&manifests)
            .unwrap_or(&file)
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .filter(|p| p != "registry.ollama.ai" && p != "library")
            .collect();
        let label = match parts.split_last() {
            Some((tag, rest)) if !rest.is_empty() => format!("{}:{tag}", rest.join("/")),
            _ => parts.join("/"),
        };
        match blob {
            Some(b) if b.is_file() => out.push((b, Some(label))),
            _ => skipped.push((
                file,
                format!("Ollama model {label} has no usable model file"),
            )),
        }
    }
}

/// "name-00002-of-00005.gguf" gives ("name", 2, 5).
fn split_part(stem: &str) -> Option<(&str, u32, u32)> {
    let (rest, total) = stem.rsplit_once("-of-")?;
    let (base, part) = rest.rsplit_once('-')?;
    (part.len() == 5 && total.len() == 5).then_some(())?;
    Some((base, part.parse().ok()?, total.parse().ok()?))
}

fn inspect(path: &Path, label: Option<String>, app: &str) -> io::Result<Option<Model>> {
    let stem = path
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let mut name = label.unwrap_or_else(|| stem.clone());
    if path
        .extension()
        .is_some_and(|x| x.eq_ignore_ascii_case("basalt"))
    {
        return Ok(Some(Model {
            name,
            found_in: app.into(),
            path: path.into(),
            bytes: fs::metadata(path)?.len(),
            header: Default::default(),
            kind: Kind::OtherEngine("Basalt".into()),
            projector: None,
        }));
    }
    let mut header;
    let mut bytes;
    if let Some((base, part, total)) = split_part(&stem) {
        if part != 1 {
            return Ok(None); // counted with part 1
        }
        name = base.to_string();
        header = gguf::read(path)?;
        bytes = fs::metadata(path)?.len();
        for n in 2..=total {
            let next = path.with_file_name(format!("{base}-{n:05}-of-{total:05}.gguf"));
            if !next.is_file() {
                return Err(io::Error::other(format!("part {n} of {total} is missing")));
            }
            let h = gguf::read(&next)?;
            header.params = header.params.saturating_add(h.params);
            header.tensors += h.tensors;
            header.header_bytes += h.header_bytes;
            bytes += fs::metadata(&next)?.len();
        }
    } else {
        header = gguf::read(path)?;
        bytes = fs::metadata(path)?.len();
    }
    let kind = if stem.starts_with("mmproj") || header.kind == "mmproj" || header.arch == "clip" {
        Kind::Projector
    } else if is_drafter(&stem, &header.arch) {
        Kind::Drafter
    } else if header.kind == "adapter" {
        Kind::NotRunnable("adapter".into())
    } else if header.tensors == 0 {
        Kind::NotRunnable("word list only".into())
    } else if header.compares {
        Kind::Search
    } else if header.experts > 1 {
        Kind::Moe
    } else {
        Kind::Dense
    };
    Ok(Some(Model {
        name,
        found_in: app.into(),
        path: path.into(),
        bytes,
        header,
        kind,
        projector: None,
    }))
}

/// Published drafters are named after their method, for example "dflash-Muse-Glimmer-1.5-30B-Q4_K".
fn is_drafter(stem: &str, arch: &str) -> bool {
    let (stem, arch) = (stem.to_lowercase(), arch.to_lowercase());
    ["dflash", "dspark", "eagle", "mtp", "draft"]
        .iter()
        .any(|d| {
            arch.contains(d)
                || stem.starts_with(&format!("{d}-"))
                || stem.starts_with(&format!("{d}2-"))
                || stem.starts_with(&format!("{d}3-"))
        })
}

/// The words in a file name that say which model it is, without the compression part.
fn family(stem: &str) -> HashSet<String> {
    stem.to_lowercase()
        .split(['-', '_', '.', ' '])
        .filter(|w| !w.is_empty() && *w != "mmproj")
        .take_while(|w| !is_format(w))
        .map(String::from)
        .collect()
}

fn is_format(w: &str) -> bool {
    let rest = w
        .strip_prefix("iq")
        .or(w.strip_prefix("bf"))
        .or(w.strip_prefix(['q', 'f']));
    rest.is_some_and(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()))
}

/// A picture add-on goes to the models its name fits. One with no name goes to the only model beside it.
fn attach_projectors(models: &mut [Model]) {
    let stem = |p: &Path| {
        p.file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned()
    };
    let add_ons: Vec<_> = models
        .iter()
        .filter(|m| m.kind == Kind::Projector)
        .map(|m| (m.path.clone(), family(&stem(&m.path))))
        .collect();
    let mut per_folder: HashMap<PathBuf, usize> = HashMap::new();
    for m in models.iter().filter(|m| m.runnable()) {
        *per_folder.entry(m.path.with_file_name("")).or_default() += 1;
    }
    for m in models.iter_mut().filter(|m| m.runnable()) {
        let mine = family(&stem(&m.path));
        let alone = per_folder[&m.path.with_file_name("")] == 1;
        m.projector = add_ons
            .iter()
            .filter(|(p, _)| p.parent() == m.path.parent())
            .find(|(_, f)| {
                if f.is_empty() {
                    alone
                } else {
                    f.is_subset(&mine)
                }
            })
            .map(|(p, _)| p.clone());
    }
}

/// Text for `llama-server --models-preset`, and the models that had to be left out, with the reason.
/// Names are made unique and safe: llama-server rewrites what follows a colon
/// ("tiny:latest" became "tiny:LATEST"), so colons go too.
/// Picture add-ons cost VRAM, so they are off unless asked for.
pub fn preset(models: &[Model], pictures: bool) -> (String, Vec<(PathBuf, String)>) {
    let mut used = HashSet::new();
    let mut out = String::from("version = 1\n");
    let mut left_out = Vec::new();
    for m in models.iter().filter(|m| m.runnable()) {
        let Some(path) = ini_path(&m.path) else {
            let why =
                "llama.cpp cannot read this path from a preset: rename the folder without # or ;";
            left_out.push((m.path.clone(), why.to_string()));
            continue;
        };
        let base: String = m
            .name
            .chars()
            .map(|c| {
                if c.is_alphanumeric() || "-_./+ ".contains(c) {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let mut name = base.clone();
        let mut n = 2;
        while !used.insert(name.to_lowercase()) {
            name = format!("{base} {n}");
            n += 1;
        }
        out += &format!("\n[{name}]\nmodel = {path}\n");
        if let Some(p) = m
            .projector
            .as_deref()
            .and_then(ini_path)
            .filter(|_| pictures)
        {
            out += &format!("mmproj = {p}\n");
        }
    }
    (out, left_out)
}

/// A line break could add settings of its own, and # or ; starts a comment, so all are refused.
fn ini_path(p: &Path) -> Option<&str> {
    p.to_str().filter(|s| !s.contains(['\n', '\r', '#', ';']))
}
