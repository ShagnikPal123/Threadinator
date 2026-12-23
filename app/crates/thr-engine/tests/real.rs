//! With a real engine and a small model:
//!   THR_ENGINE=folder THR_MODEL=file.gguf cargo test -p thr-engine
//! Without those two, only the first test does anything.
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use thr_engine::{Engine, Error, Message, Piece, Settings};

fn settings() -> Option<Settings> {
    Some(Settings {
        engine_dir: std::env::var_os("THR_ENGINE")?.into(),
        model: std::env::var_os("THR_MODEL")?.into(),
        context: 4096,
        leave_free: 1 << 30,
        chat_cache: 64 << 20,
        threads: 4,
    })
}
fn say(text: &str) -> Vec<Message> {
    vec![Message {
        role: "user".into(),
        content: text.into(),
    }]
}
static GO: AtomicBool = AtomicBool::new(false);

#[test]
fn a_missing_engine_is_named() {
    let s = Settings {
        engine_dir: PathBuf::from("/no/such/folder"),
        model: PathBuf::new(),
        context: 1024,
        leave_free: 0,
        chat_cache: 0,
        threads: 1,
    };
    assert!(matches!(Engine::start(&s, &GO), Err(Error::NoEngine(_))));
}

#[test]
fn chats_stops_and_goes_away() {
    let Some(s) = settings() else { return };
    let e = Engine::start(&s, &GO).unwrap();

    let (mut text, mut speed) = (String::new(), 0.0);
    e.chat(&say("Say hello in one short sentence."), &GO, |p| match p {
        Piece::Text(t) | Piece::Thinking(t) => text += &t,
        Piece::Speed(_, s) => speed = s,
        _ => {}
    })
    .unwrap();
    assert!(!text.trim().is_empty() && speed > 0.0, "{text:?} {speed}");

    // Stop after the third piece, then check that the next chat still works.
    let (stop, mut n) = (AtomicBool::new(false), 0);
    let long = say("Count from 1 to 500, one number per line.");
    let r = e.chat(&long, &stop, |p| {
        if matches!(p, Piece::Text(_) | Piece::Thinking(_)) {
            n += 1;
            stop.store(n >= 3, Ordering::Relaxed);
        }
    });
    assert_eq!((r, n), (Err(Error::Stopped), 3));
    e.chat(&say("Hi"), &GO, |_| {}).unwrap();

    assert_eq!(
        e.chat(&say(&"word ".repeat(9000)), &GO, |_| {}),
        Err(Error::ChatTooLong)
    );

    // The engine goes away in the middle of an answer.
    let stop = AtomicBool::new(false);
    let r = e.chat(&long, &stop, |p| {
        if matches!(p, Piece::Text(_) | Piece::Thinking(_)) {
            e.end();
        }
    });
    assert_eq!(r, Err(Error::Ended));
    assert!(!e.running());
    drop(e);

    let e = Engine::start(&s, &GO).unwrap();
    let port = e.port();
    drop(e);
    assert!(std::net::TcpStream::connect(("127.0.0.1", port)).is_err());
}

#[test]
fn a_broken_model_says_why_and_loading_can_be_stopped() {
    let Some(mut s) = settings() else { return };
    assert_eq!(
        Engine::start(&s, &AtomicBool::new(true)).err(),
        Some(Error::Stopped)
    );
    let bad = std::env::temp_dir().join(format!("thr-engine-{}.gguf", std::process::id()));
    std::fs::write(&bad, "not a model").unwrap();
    s.model = bad.clone();
    let r = Engine::start(&s, &GO).err();
    std::fs::remove_file(bad).unwrap();
    let Some(Error::Failed(why)) = r else {
        panic!("{r:?}")
    };
    assert!(why.contains("magic"), "{why}");
}
