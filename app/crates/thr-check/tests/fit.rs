use thr_check::fit::{Dial, Fit, Need, engine_need, fit, parse_engine, rough_need};
use thr_check::gguf::Header;
use thr_check::pc::{Gpu, Pc};

fn pc(vram_gib: u64, ram_gib: u64) -> Pc {
    Pc {
        ram: ram_gib << 30,
        gpu: (vram_gib > 0).then(|| Gpu {
            vram: vram_gib << 30,
            ..Default::default()
        }),
        ..Default::default()
    }
}
fn need(gb: f64) -> Need {
    let b = (gb * 1e9) as u64;
    Need {
        least: b,
        most: Some(b),
        from_engine: true,
    }
}

#[test]
fn dial_limits_match_the_design() {
    let got: Vec<String> = Dial::ALL
        .iter()
        .map(|d| format!("{:.1}", d.limits(&pc(16, 32)).vram as f64 / 1e9))
        .collect();
    assert_eq!(got, ["6.0", "10.3", "13.7", "15.5", "16.1"]);
}

#[test]
fn ram_limit_leaves_room_on_a_small_pc() {
    assert_eq!(Dial::Max.limits(&pc(0, 8)).ram, (8 << 30) - 4_000_000_000);
    assert_eq!(Dial::Max.limits(&pc(0, 2)).ram, 0);
}

#[test]
fn threads_never_pass_the_core_count() {
    let mut p = pc(16, 32);
    p.cores = 8;
    assert_eq!(Dial::ALL.map(|d| d.threads(&p)), [2, 4, 6, 8, 8]);
    p.cores = 4;
    assert_eq!(Dial::Max.threads(&p), 4);
    p.cores = 0; // the system would not say
    assert_eq!(Dial::Max.threads(&p), 1);
}

#[test]
fn labels_on_the_main_pc() {
    let p = pc(16, 32);
    let label = |gb, moe, dial| fit(&need(gb), moe, dial, &p);
    assert_eq!(label(11.0, false, Dial::High), Fit::Fits);
    assert_eq!(
        label(11.0, false, Dial::Medium),
        Fit::NeedsHigher(Dial::High)
    );
    assert_eq!(label(15.0, true, Dial::High), Fit::FitsWithRam);
    assert_eq!(label(25.0, false, Dial::Low), Fit::NeedsHigher(Dial::High));
    assert_eq!(label(25.0, false, Dial::High), Fit::FitsWithRam);
    assert_eq!(label(60.0, true, Dial::Max), Fit::TooBig);
}

#[test]
fn a_range_across_the_limit_is_not_sure() {
    let n = Need {
        least: 11_000_000_000,
        most: Some(17_000_000_000),
        from_engine: false,
    };
    assert_eq!(fit(&n, false, Dial::High, &pc(16, 32)), Fit::NotSure);
    let unknown = Need { most: None, ..n };
    assert_eq!(fit(&unknown, false, Dial::High, &pc(16, 32)), Fit::NotSure);
    assert_eq!(fit(&unknown, false, Dial::Low, &pc(16, 32)), Fit::NotSure);
}

#[test]
fn no_graphics_card_still_works() {
    assert_eq!(
        fit(&need(3.0), false, Dial::High, &pc(0, 16)),
        Fit::FitsWithRam
    );
}

#[test]
fn chat_memory_from_the_header() {
    let mut h = Header {
        layers: 2,
        width: 64,
        heads: 4,
        heads_kv: 4,
        context: 8192,
        ..Default::default()
    };
    // llama.cpp says 4 MiB for this one at 8,192 (checked with build 12939).
    let n = rough_need(&h, 0);
    assert_eq!(n.least - 500_000_000, 4 << 20);
    assert_eq!(n.most, Some(n.least));
    h.window = 1024;
    let n = rough_need(&h, 0);
    assert!(n.least < n.most.unwrap());
    // Wild numbers in a file must not crash it, and missing ones mean "not known".
    h = Header {
        layers: u64::MAX,
        width: u64::MAX,
        heads: 1,
        ..Default::default()
    };
    rough_need(&h, u64::MAX);
    assert_eq!(rough_need(&Header::default(), 1).most, None);
}

#[test]
fn reads_the_engine_answer() {
    let n = parse_engine("noise\nCUDA0 9480 498 512\nHost 100 0 20\n").unwrap();
    assert_eq!(n.least, (9480 + 498 + 512) << 20);
    assert_eq!(parse_engine("Host 24 4 106").unwrap().least, 134 << 20);
    assert_eq!(parse_engine(""), None);
    assert_eq!(parse_engine("Host 0 0 0\n1 2 3"), None);
}

#[test]
fn a_missing_engine_is_not_an_error() {
    let nowhere = std::path::Path::new("/no/such/folder");
    assert_eq!(engine_need(nowhere, nowhere, 4096), None);
}
