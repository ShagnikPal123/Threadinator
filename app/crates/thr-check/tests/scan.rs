//! Self-contained tests: they build their own small files, no downloads.
use std::fs;
use std::path::{Path, PathBuf};
use thr_check::gguf;
use thr_check::models::{self, Kind, preset, scan};

fn text(s: &str) -> Vec<u8> {
    [&(s.len() as u64).to_le_bytes()[..], s.as_bytes()].concat()
}
fn kv_text(k: &str, v: &str) -> Vec<u8> {
    [text(k), 8u32.to_le_bytes().to_vec(), text(v)].concat()
}
fn kv_num(k: &str, v: u32) -> Vec<u8> {
    [
        text(k),
        4u32.to_le_bytes().to_vec(),
        v.to_le_bytes().to_vec(),
    ]
    .concat()
}
/// One 10 x 20 tensor plus the given settings.
fn model(kvs: &[Vec<u8>]) -> Vec<u8> {
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend(1u64.to_le_bytes());
    b.extend((kvs.len() as u64).to_le_bytes());
    kvs.iter().for_each(|k| b.extend(k));
    b.extend(text("w"));
    b.extend(2u32.to_le_bytes());
    b.extend(10u64.to_le_bytes());
    b.extend(20u64.to_le_bytes());
    b.extend(2u32.to_le_bytes()); // type 2 is Q4_0: 32 weights in 18 bytes
    b.extend(0u64.to_le_bytes());
    b
}
/// A model file with 126 bytes of weights.
fn whole() -> Vec<u8> {
    let mut b = model(&[]);
    b.extend([0; 126]);
    b
}
fn dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("model-scan-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}
fn look(d: &Path) -> models::Scan {
    scan(&[("test".into(), d.into())])
}

#[test]
fn reads_moe_header() {
    let b = model(&[
        kv_text("general.architecture", "qwen4moe"),
        kv_num("qwen4moe.block_count", 48),
        kv_num("qwen4moe.expert_count", 64),
        kv_num("qwen4moe.expert_used_count", 4),
        kv_text("tokenizer.chat_template", "{% if tools %}"),
    ]);
    let h = gguf::parse(&b[..]).unwrap();
    assert_eq!(
        (h.layers, h.experts, h.experts_used, h.params),
        (48, 64, 4, 200)
    );
    assert!(h.template_mentions_tools);
}

#[test]
fn every_cut_off_header_is_an_error_not_a_crash() {
    let b = model(&[
        kv_text("general.architecture", "llama"),
        kv_num("llama.block_count", 2),
    ]);
    for n in 0..b.len() {
        assert!(gguf::parse(&b[..n]).is_err(), "length {n}");
    }
}

#[test]
fn split_models_count_once_and_missing_parts_are_reported() {
    let d = dir("split");
    for n in [
        "ok-00001-of-00002",
        "ok-00002-of-00002",
        "half-00001-of-00002",
    ] {
        fs::write(d.join(format!("{n}.gguf")), whole()).unwrap();
    }
    let s = look(&d);
    assert_eq!(s.models.len(), 1);
    assert_eq!(
        (s.models[0].name.as_str(), s.models[0].header.params),
        ("ok", 400)
    );
    assert!(s.skipped[0].1.contains("part 2 of 2 is missing"));
}

#[test]
fn projector_is_attached_and_names_stay_unique() {
    let d = dir("names");
    for sub in ["a", "b"] {
        fs::create_dir_all(d.join(sub)).unwrap();
        fs::write(d.join(sub).join("same.gguf"), whole()).unwrap();
    }
    fs::write(d.join("a/mmproj-F16.gguf"), whole()).unwrap();
    let s = look(&d);
    assert_eq!(
        s.models
            .iter()
            .filter(|m| m.kind == Kind::Projector)
            .count(),
        1
    );
    let (p, _) = preset(&s.models, true);
    assert!(p.contains("[same]") && p.contains("[same 2]"), "{p}");
    assert_eq!(p.matches("mmproj = ").count(), 1);
}

#[test]
fn ollama_manifest_cannot_point_outside_its_folder() {
    let d = dir("ollama");
    fs::create_dir_all(d.join("blobs")).unwrap();
    let lib = d.join("manifests/registry.ollama.ai/library/tiny");
    fs::create_dir_all(&lib).unwrap();
    let hash = "a".repeat(64);
    fs::write(d.join(format!("blobs/sha256-{hash}")), whole()).unwrap();
    let manifest = |h: &str| {
        format!(
            r#"{{"layers":[{{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:{h}"}}]}}"#
        )
    };
    fs::write(lib.join("latest"), manifest(&hash)).unwrap();
    fs::write(lib.join("evil"), manifest("../../secret")).unwrap();
    let s = look(&d);
    assert_eq!(s.models.len(), 1);
    assert_eq!(s.models[0].name, "tiny:latest");
    assert_eq!(s.skipped.len(), 1);
    assert!(preset(&s.models, false).0.contains("[tiny_latest]"));
}

#[test]
fn unfinished_download_is_reported_and_bits_ignore_the_header() {
    let d = dir("unfinished");
    fs::write(d.join("a-done.gguf"), whole()).unwrap();
    fs::write(d.join("b-stopped.gguf"), {
        let mut b = whole();
        b.pop();
        b
    })
    .unwrap();
    let s = look(&d);
    assert_eq!(s.models.len(), 1);
    assert_eq!(s.models[0].bits_per_weight(), 126.0 * 8.0 / 200.0);
    assert!(s.skipped[0].1.contains("cut off"));
}

#[test]
fn real_glimmer_file_names_are_understood() {
    let d = dir("glimmer");
    for n in [
        "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf",
        "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf",
        "Other-Model-7B-Q4_K_M.gguf",
        "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf",
        "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
        "Muse-Glimmer-1.5-30B-NVFP4.basalt",
    ] {
        fs::write(d.join(n), whole()).unwrap();
    }
    let s = look(&d);
    let with_pictures: Vec<_> = s
        .models
        .iter()
        .filter(|m| m.projector.is_some())
        .map(|m| &m.name[..12])
        .collect();
    assert_eq!(with_pictures, ["Muse-Glimmer", "Muse-Glimmer"]);
    assert_eq!(s.models.iter().filter(|m| m.runnable()).count(), 3);
    assert_eq!(
        s.models.iter().filter(|m| m.kind == Kind::Drafter).count(),
        1
    );
    assert!(
        s.models
            .iter()
            .any(|m| m.kind == Kind::OtherEngine("Basalt".into()))
    );
    assert!(!preset(&s.models, false).0.contains("mmproj"));
}

#[test]
fn a_search_model_is_not_offered_for_chat() {
    let d = dir("search");
    let mut b = model(&[
        kv_text("general.architecture", "gemma-embedding"),
        kv_num("gemma-embedding.pooling_type", 1),
    ]);
    b.extend([0; 126]);
    fs::write(d.join("embeddinggemma.gguf"), b).unwrap();
    let s = look(&d);
    assert_eq!(s.models[0].kind, Kind::Search);
    assert!(!s.models[0].runnable());
    let _ = fs::remove_dir_all(d);
}

#[test]
fn a_path_llama_cpp_would_cut_short_is_left_out_and_reported() {
    let d = dir("sharp").join("C#");
    fs::create_dir_all(&d).unwrap();
    fs::write(d.join("a.gguf"), whole()).unwrap();
    let (text, left_out) = preset(&look(&d).models, false);
    assert!(!text.contains("model ="));
    assert_eq!(left_out.len(), 1);
}
