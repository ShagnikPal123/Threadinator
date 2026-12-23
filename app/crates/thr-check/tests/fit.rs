use thr_check::fit::{
    Dial, ENGINE_ROOM, Fit, Need, Plan, engine_need, fit, parse_engine, plan, rough_need,
};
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
fn ram_limit_goes_by_what_is_free() {
    // Free RAM was read from the system, so other programs are already counted.
    let free = |ram_gib, free_gb: f64| Pc {
        ram_free: (free_gb * 1e9) as u64 + ENGINE_ROOM,
        ..pc(0, ram_gib)
    };
    let gb = |p: &Pc| Dial::ALL.map(|d| (d.limits(p).ram as f64 / 1e8).round() / 10.0);
    assert_eq!(gb(&free(4, 1.7)), [0.6, 1.0, 1.4, 1.5, 1.7]);
    assert_eq!(gb(&free(8, 3.1)), [1.1, 1.9, 2.5, 2.8, 3.1]);
    assert_eq!(gb(&free(32, 25.0)), [6.0, 10.0, 16.0, 20.0, 24.0]); // the design's table
    // The system would not say: leave 4 GB, as before.
    assert_eq!(Dial::Max.limits(&pc(0, 8)).ram, (8 << 30) - 4_000_000_000);
    assert_eq!(Dial::Max.limits(&pc(0, 2)).ram, 0);
}

/// Sizes of Qwen3.5 2B Q4_K_M from llama.cpp b13598, in MiB.
fn qwen35_2b(context: u64, small_steps: bool) -> Need {
    let chat = 19 + context * 3 / 256;
    let work = if small_steps { 129 } else { 530 };
    let b = (1211 + chat + work) << 20;
    Need {
        least: b,
        most: Some(b),
        from_engine: true,
    }
}

#[test]
fn on_a_weak_pc_it_saves_memory_before_it_gives_up() {
    let on = |free_mib: u64, dial| {
        let p = Pc {
            ram_free: (free_mib << 20) + ENGINE_ROOM,
            ..pc(0, 4)
        };
        let Plan {
            context,
            small_steps,
            fit,
            ..
        } = plan(262_144, false, dial, &p, qwen35_2b);
        (context, small_steps, fit)
    };
    let fits = Fit::FitsWithRam;
    assert_eq!(on(2300, Dial::Max), (32_768, false, fits.clone()));
    // The chat stays long as long as it can.
    assert_eq!(on(1800, Dial::Max), (32_768, true, fits.clone()));
    assert_eq!(on(1600, Dial::Max), (16_384, true, fits.clone()));
    assert_eq!(on(1500, Dial::Max), (8_192, true, fits));
    // It would work at a higher setting, so say which.
    let higher = Fit::NeedsHigher(Dial::Max);
    assert_eq!(on(1500, Dial::High), (8_192, true, higher));
    assert_eq!(on(1000, Dial::Max), (32_768, false, Fit::TooBig));
}

#[test]
fn a_good_pc_keeps_the_long_chat() {
    let p = Pc {
        ram_free: 20_000_000_000,
        ..pc(16, 32)
    };
    let ask = |_, _| need(15.0);
    let got = plan(262_144, false, Dial::High, &p, ask);
    assert_eq!((got.context, got.small_steps), (32_768, false));
    assert_eq!(got.fit, Fit::NeedsHigher(Dial::Xhigh));
    // A model made for short chats is never asked for more.
    let got = plan(4096, false, Dial::High, &p, ask);
    assert_eq!(got.context, 4096);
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
fn a_rough_size_on_a_weak_pc_is_not_a_no() {
    let p = Pc {
        ram_free: 4_000_000_000,
        ..pc(0, 8)
    };
    let n = Need {
        least: 3_200_000_000,
        most: Some(7_500_000_000),
        from_engine: false,
    };
    assert_eq!(fit(&n, false, Dial::Max, &p), Fit::NotSure);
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
    let n = rough_need(&h, 0, 8192);
    assert_eq!(n.least - 500_000_000, 4 << 20);
    assert_eq!(n.most, Some(n.least));
    h.window = 1024;
    let n = rough_need(&h, 0, 8192);
    assert!(n.least < n.most.unwrap());
    // Some layers keep no growing chat memory. The header does not say how much that saves.
    let mixed = Header {
        mixed: true,
        ..h.clone()
    };
    let n = rough_need(&mixed, 7, 8192);
    assert_eq!(n.least, 500_000_007);
    assert!(n.most.unwrap() > n.least);
    // Wild numbers in a file must not crash it, and missing ones mean "not known".
    h = Header {
        layers: u64::MAX,
        width: u64::MAX,
        heads: 1,
        ..Default::default()
    };
    rough_need(&h, u64::MAX, 32_768);
    assert_eq!(rough_need(&Header::default(), 1, 32_768).most, None);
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
    assert_eq!(engine_need(nowhere, nowhere, 4096, false), None);
}
