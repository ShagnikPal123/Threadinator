//! Most of these need a real engine and small models, so a plain `cargo test` shows them as ignored:
//!   THR_ENGINE=folder THR_MODEL=file.gguf THR_SEARCH_MODEL=file.gguf \
//!     cargo test -p thr-engine -- --include-ignored
//! THR_SEARCH_MODEL is EmbeddingGemma 300M.
use serde_json::json;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use thr_engine::{Engine, Error, Message, Piece, Settings};

fn from_env(name: &str) -> PathBuf {
    let value = std::env::var_os(name);
    value
        .unwrap_or_else(|| panic!("set {name}, see the top of this file"))
        .into()
}
fn settings() -> Settings {
    Settings {
        engine_dir: from_env("THR_ENGINE"),
        model: from_env("THR_MODEL"),
        context: 4096,
        step: Some(128),
        leave_free: 1 << 30,
        chat_cache: 64 << 20,
        threads: 4,
    }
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
        step: None,
        leave_free: 0,
        chat_cache: 0,
        threads: 1,
    };
    assert!(matches!(Engine::start(&s, &GO), Err(Error::NoEngine(_))));
}

#[test]
#[ignore = "needs THR_ENGINE and THR_MODEL"]
fn chats_stops_and_goes_away() {
    let s = settings();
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
#[ignore = "needs THR_ENGINE and THR_MODEL"]
fn a_broken_model_says_why_and_loading_can_be_stopped() {
    let mut s = settings();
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

#[test]
#[ignore = "needs THR_ENGINE and THR_MODEL"]
fn answers_one_request_and_names_what_went_wrong() {
    let s = settings();
    let e = Engine::start(&s, &GO).unwrap();
    let chat = "/v1/chat/completions";
    let body = json!({"messages": say("Say hello."), "max_tokens": 8, "temperature": 0});
    let v = e.ask(chat, &body).unwrap();
    let text = v["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(!text.trim().is_empty(), "{v}");

    let long = json!({"messages": say(&"word ".repeat(9000))});
    assert_eq!(e.ask(chat, &long), Err(Error::ChatTooLong.to_string()));
    assert!(e.ask("/no/such/path", &body).is_err());
    // The key must not leave this computer.
    assert!(
        e.ask("@example.com/", &body)
            .unwrap_err()
            .contains("not a path")
    );

    // The engine goes away while a question is being answered.
    let endless =
        json!({"messages": say("Count from 1 to 500."), "ignore_eos": true, "max_tokens": 3000});
    std::thread::scope(|t| {
        let waiting = t.spawn(|| e.ask(chat, &endless));
        std::thread::sleep(std::time::Duration::from_millis(500));
        e.end();
        assert_eq!(waiting.join().unwrap(), Err(Error::Ended.to_string()));
    });
}

#[test]
#[ignore = "needs THR_ENGINE, THR_MODEL and THR_SEARCH_MODEL"]
fn a_second_small_engine_compares_meaning() {
    let (s, model) = (settings(), from_env("THR_SEARCH_MODEL"));
    let chat = Engine::start(&s, &GO).unwrap();
    let search = Engine::start_search(&s.engine_dir, &model, 4, &GO).unwrap();
    // Close to the 2,048 tokens it promises, to see that long notes fit.
    let long = "The cat sat on the mat. ".repeat(250);
    let body = json!({"input": [
        "task: search result | query: which graphics card do I have",
        "title: none | text: The desktop has an RTX 5070 Ti.",
        "title: none | text: Bread needs flour, water, salt and yeast.",
        long,
    ]});
    let v = search.ask("/v1/embeddings", &body).unwrap();
    let row = |i: usize| -> Vec<f64> {
        let row = v["data"][i]["embedding"].as_array().unwrap();
        row.iter().map(|x| x.as_f64().unwrap()).collect()
    };
    let alike = |a: usize, b: usize| row(a).iter().zip(row(b)).map(|(x, y)| x * y).sum::<f64>();
    assert_eq!(v["data"].as_array().unwrap().len(), 4);
    assert!(
        alike(0, 1) > alike(0, 2) + 0.1,
        "{} {}",
        alike(0, 1),
        alike(0, 2)
    );
    assert!(
        search
            .ask("/v1/chat/completions", &json!({"messages": say("Hi")}))
            .is_err()
    );

    // Both work side by side, and ending one leaves the other alone.
    chat.chat(&say("Hi"), &GO, |_| {}).unwrap();
    drop(chat);
    assert!(search.running() && search.ask("/v1/embeddings", &body).is_ok());
}
