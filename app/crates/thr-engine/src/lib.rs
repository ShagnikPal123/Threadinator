//! One `llama-server` process per loaded model. It listens on 127.0.0.1 only, on a free port, with a
//! new key each time. Unloading ends the process, so its memory is always given back.
mod stream;

pub use stream::{Message, Piece};

use serde_json::{Value, json};
use std::collections::VecDeque;
use std::fmt;
use std::io::{BufRead, BufReader};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// How long a model may take to load. A big one from a slow disk takes minutes.
const LOAD_LIMIT: Duration = Duration::from_secs(600);
/// How long one whole answer to `ask` may take.
const ASK_LIMIT: Duration = Duration::from_secs(300);
/// The longest answer `ask` reads.
const ASK_BYTES: u64 = 64 << 20;

#[derive(Debug, Clone)]
pub struct Settings {
    /// The folder with llama-server in it.
    pub engine_dir: PathBuf,
    pub model: PathBuf,
    pub context: u64,
    /// Tokens read at once. None leaves it to the engine. Fewer need less memory.
    pub step: Option<u64>,
    /// Bytes of graphics memory to leave free. The engine puts the rest of the model in RAM.
    pub leave_free: u64,
    /// Bytes of RAM for chats that are not on screen.
    pub chat_cache: u64,
    pub threads: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// llama-server is not in the folder.
    NoEngine(PathBuf),
    /// It stopped while loading. Holds its last lines.
    Failed(String),
    TooSlow,
    Stopped,
    /// The engine crashed or was closed from outside.
    Ended,
    /// The chat no longer fits in the model's context.
    ChatTooLong,
    /// Anything else the engine said.
    Engine(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NoEngine(p) => write!(f, "llama-server was not found in {}", p.display()),
            Error::Failed(why) => write!(f, "The model could not load. The engine said: {why}"),
            Error::TooSlow => write!(f, "Loading took over 10 minutes, so it was stopped"),
            Error::Stopped => write!(f, "Stopped"),
            Error::Ended => write!(f, "The engine stopped by itself. Load the model again"),
            Error::ChatTooLong => write!(
                f,
                "This chat is longer than the model can hold. Start a new chat"
            ),
            Error::Engine(why) => write!(f, "The engine said: {why}"),
        }
    }
}
impl std::error::Error for Error {}

/// llama-server's file name on this system.
pub fn program(dir: &Path) -> PathBuf {
    dir.join(format!("llama-server{}", std::env::consts::EXE_SUFFIX))
}

pub struct Engine {
    child: Mutex<Child>,
    port: u16,
    key: String,
    agent: ureq::Agent,
    log: Arc<Mutex<VecDeque<String>>>,
    #[cfg(windows)]
    _job: Option<win32job::Job>,
}

impl Engine {
    /// Starts the engine and waits until the model answers. `stop` gives up early.
    pub fn start(s: &Settings, stop: &AtomicBool) -> Result<Engine, Error> {
        let mib = |bytes: u64| (bytes >> 20).to_string();
        let mut args = Command::new(program(&s.engine_dir));
        args.arg("-m")
            .arg(&s.model)
            .args(["-c", &s.context.to_string()])
            .args(["--fit", "on", "--fit-target", &mib(s.leave_free)])
            .args(["--cache-ram", &mib(s.chat_cache)])
            .args(["--threads", &s.threads.max(1).to_string()]);
        if let Some(step) = s.step {
            args.args(["-ub", &step.to_string()]);
        }
        Engine::launch(args, stop)
    }

    /// Starts a small model that turns text into numbers, so memory can be searched by meaning.
    /// It runs on the processor only and leaves the graphics card to the chat model. It answers
    /// `ask("/v1/embeddings", ..)` and cannot chat. One text may be up to 2,048 tokens long.
    pub fn start_search(
        engine_dir: &Path,
        model: &Path,
        threads: usize,
        stop: &AtomicBool,
    ) -> Result<Engine, Error> {
        let mut args = Command::new(program(engine_dir));
        args.arg("-m")
            .arg(model)
            .args(["--embedding", "--pooling", "mean"])
            .args(["-c", "2048", "-b", "2048", "-ub", "2048"])
            .args(["--device", "none", "--gpu-layers", "0"])
            .args(["--threads", &threads.max(1).to_string()]);
        Engine::launch(args, stop)
    }

    /// Adds what every engine needs, starts it and waits until it answers.
    fn launch(mut cmd: Command, stop: &AtomicBool) -> Result<Engine, Error> {
        let program = Path::new(cmd.get_program());
        if !program.is_file() {
            let dir = program.parent().unwrap_or(program);
            return Err(Error::NoEngine(dir.to_path_buf()));
        }
        let port = TcpListener::bind(("127.0.0.1", 0))
            .and_then(|l| l.local_addr())
            .map_err(|e| Error::Engine(e.to_string()))?
            .port();
        let mut raw = [0u8; 16];
        getrandom::fill(&mut raw).map_err(|e| Error::Engine(e.to_string()))?;
        let key: String = raw.iter().map(|b| format!("{b:02x}")).collect();

        cmd.args(["--host", "127.0.0.1", "--port", &port.to_string()])
            .args(["--parallel", "1"])
            .args(["--no-ui", "--offline", "--no-slots", "--log-colors", "off"])
            // In the environment, because other programs can read a command line.
            .env("LLAMA_API_KEY", &key)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        std::os::windows::process::CommandExt::creation_flags(&mut cmd, 0x0800_0000); // no console window
        let mut child = cmd.spawn().map_err(|e| Error::Failed(e.to_string()))?;
        #[cfg(windows)]
        let _job = tie_to_us(&child);

        // Someone has to keep reading, or the engine stops when the pipe is full.
        let log = Arc::new(Mutex::new(VecDeque::new()));
        if let Some(err) = child.stderr.take() {
            let log = log.clone();
            std::thread::spawn(move || {
                let mut lines = BufReader::new(err);
                let mut line = Vec::new();
                while matches!(lines.read_until(b'\n', &mut line), Ok(n) if n > 0) {
                    let mut log = log.lock().unwrap();
                    log.push_back(String::from_utf8_lossy(&line).trim().to_string());
                    if log.len() > 200 {
                        log.pop_front();
                    }
                    line.clear();
                }
            });
        }
        let agent = ureq::Agent::config_builder()
            .proxy(None) // a proxy setting must never see chats or the key
            .http_status_as_error(false)
            .max_redirects(0)
            .timeout_connect(Some(Duration::from_secs(5)))
            .build()
            .into();
        let engine = Engine {
            child: Mutex::new(child),
            port,
            key,
            agent,
            log,
            #[cfg(windows)]
            _job,
        };
        let begun = Instant::now();
        // From here on, leaving early drops the engine, which ends the process.
        while !engine.healthy() {
            if stop.load(Ordering::Relaxed) {
                return Err(Error::Stopped);
            }
            if !engine.running() || engine.gave_up() {
                std::thread::sleep(Duration::from_millis(100)); // let the last lines arrive
                return Err(Error::Failed(engine.why_it_failed()));
            }
            if begun.elapsed() > LOAD_LIMIT {
                return Err(Error::TooSlow);
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        Ok(engine)
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    /// False once the process has ended, for example after a crash.
    pub fn running(&self) -> bool {
        matches!(self.child.lock().unwrap().try_wait(), Ok(None))
    }

    fn healthy(&self) -> bool {
        // Asks for something that needs the key, so another program on the port cannot pass for ours.
        self.agent
            .get(self.url("/v1/models"))
            .header("Authorization", format!("Bearer {}", self.key))
            .config()
            .timeout_global(Some(Duration::from_secs(2)))
            .build()
            .call()
            .is_ok_and(|r| r.status() == 200)
            && self.running()
    }

    /// The engine says so when a model cannot load. It should exit then, but it hung under Wine.
    fn gave_up(&self) -> bool {
        let log = self.log.lock().unwrap();
        log.iter().any(|l| l.contains("load_model: failed"))
    }

    fn url(&self, path: &str) -> String {
        format!("http://127.0.0.1:{}{path}", self.port)
    }

    fn why_it_failed(&self) -> String {
        let log = self.log.lock().unwrap();
        // Lines look like "0.00.011.039 E gguf_init_from_reader: what went wrong".
        let error = log.iter().find_map(|l| l.split_once(" E "));
        match error {
            Some((_, why)) => why.trim().chars().take(300).collect(),
            None => match self.child.lock().unwrap().try_wait() {
                Ok(Some(code)) => format!("nothing. It crashed ({code})"),
                _ => "nothing".into(),
            },
        }
    }

    /// Sends one request and returns the whole answer, for work outside a chat, such as
    /// `ask("/v1/embeddings", ..)`. The key stays in here. It waits its turn behind a running chat,
    /// and gives up after 5 minutes.
    pub fn ask(&self, path: &str, body: &Value) -> Result<Value, String> {
        // Without this, a "path" such as "@elsewhere.com/" would send the key to another computer.
        if !path.starts_with('/') {
            return Err(format!("{path} is not a path on the engine"));
        }
        let gone = |e: ureq::Error| {
            if self.running() {
                Error::Engine(e.to_string()).to_string()
            } else {
                Error::Ended.to_string()
            }
        };
        let mut reply = self
            .agent
            .post(self.url(path))
            .header("Authorization", format!("Bearer {}", self.key))
            .header("Content-Type", "application/json")
            .config()
            .timeout_global(Some(ASK_LIMIT))
            .build()
            .send(body.to_string())
            .map_err(gone)?;
        let status = reply.status();
        let text = reply.body_mut().with_config().limit(ASK_BYTES);
        let text = text.read_to_string().map_err(gone)?;
        if status != 200 {
            return Err(stream::error(&text).to_string());
        }
        serde_json::from_str(&text).map_err(|e| Error::Engine(e.to_string()).to_string())
    }

    /// Sends the whole chat and hands over the answer piece by piece. `stop` ends it early,
    /// which also stops the engine's work, because the connection closes.
    pub fn chat(
        &self,
        messages: &[Message],
        stop: &AtomicBool,
        mut on_piece: impl FnMut(Piece),
    ) -> Result<(), Error> {
        let body = json!({
            "messages": messages,
            "stream": true,
            "return_progress": true,
            "sse_ping_interval": 1,
        });
        let gone = |e: &dyn fmt::Display| {
            if stop.load(Ordering::Relaxed) {
                Error::Stopped
            } else if self.running() {
                Error::Engine(e.to_string())
            } else {
                Error::Ended
            }
        };
        let mut reply = self
            .agent
            .post(self.url("/v1/chat/completions"))
            .header("Authorization", format!("Bearer {}", self.key))
            .header("Content-Type", "application/json")
            .send(body.to_string())
            .map_err(|e| gone(&e))?;
        if reply.status() != 200 {
            let text = reply.body_mut().read_to_string().unwrap_or_default();
            return Err(stream::error(&text));
        }
        let mut lines = BufReader::new(reply.body_mut().as_reader());
        let mut line = String::new();
        loop {
            if stop.load(Ordering::Relaxed) {
                return Err(Error::Stopped);
            }
            line.clear();
            match lines.read_line(&mut line) {
                Ok(0) => return Err(gone(&"the answer broke off")),
                Ok(_) => {}
                Err(e) => return Err(gone(&e)),
            }
            match stream::read(line.trim_end())? {
                stream::Line::Done => return Ok(()),
                stream::Line::Pieces(p) => p.into_iter().for_each(&mut on_piece),
            }
        }
    }
}

impl Engine {
    /// Ends the process now, even if an answer is still coming in.
    pub fn end(&self) {
        let mut child = self.child.lock().unwrap_or_else(|e| e.into_inner());
        let _ = child.kill();
        let _ = child.wait();
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.end();
    }
}

/// Windows ends the engine if our program crashes. Without this it would keep the graphics memory.
#[cfg(windows)]
fn tie_to_us(child: &Child) -> Option<win32job::Job> {
    use std::os::windows::io::AsRawHandle;
    let mut limits = win32job::ExtendedLimitInfo::new();
    limits.limit_kill_on_job_close();
    let job = win32job::Job::create_with_limit_info(&limits).ok()?;
    job.assign_process(child.as_raw_handle() as isize).ok()?;
    Some(job)
}
