//! Reads llama-server's streamed answer, one line at a time.
use crate::Error;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    /// "system", "user" or "assistant".
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", tag = "kind", content = "value")]
pub enum Piece {
    /// Tokens of the chat read so far, and how many there are.
    Reading(u64, u64),
    Thinking(String),
    Text(String),
    /// The answer hit the end of the context.
    CutShort,
    /// Measured by the engine: tokens written, tokens per second.
    Speed(u64, f64),
}

pub(crate) enum Line {
    Pieces(Vec<Piece>),
    Done,
}

pub(crate) fn read(line: &str) -> Result<Line, Error> {
    let none = Ok(Line::Pieces(vec![]));
    let Some(data) = line.strip_prefix("data:").map(str::trim) else {
        // Blank lines and ": ping" lines. An "error:" line carries JSON as well.
        return match line.strip_prefix("error:") {
            Some(e) => Err(error(e)),
            None => none,
        };
    };
    if data == "[DONE]" {
        return Ok(Line::Done);
    }
    let Ok(v) = serde_json::from_str::<Value>(data) else {
        return none;
    };
    if v.get("error").is_some() {
        return Err(error(data));
    }
    let mut out = Vec::new();
    let p = &v["prompt_progress"];
    if let (Some(done), Some(all)) = (p["processed"].as_u64(), p["total"].as_u64()) {
        out.push(Piece::Reading(done, all));
    }
    let choice = &v["choices"][0];
    let text = |key: &str| {
        choice["delta"][key]
            .as_str()
            .filter(|s| !s.is_empty())
            .map(String::from)
    };
    out.extend(text("reasoning_content").map(Piece::Thinking));
    out.extend(text("content").map(Piece::Text));
    if choice["finish_reason"] == "length" {
        out.push(Piece::CutShort);
    }
    let t = &v["timings"];
    if let (Some(n), Some(speed)) = (
        t["predicted_n"].as_u64(),
        t["predicted_per_second"].as_f64(),
    ) {
        out.push(Piece::Speed(n, speed));
    }
    Ok(Line::Pieces(out))
}

/// `{"error":{"message":…,"type":…}}`, or plain text.
pub(crate) fn error(body: &str) -> Error {
    let v: Value = serde_json::from_str(body.trim()).unwrap_or_default();
    let e = v.get("error").unwrap_or(&v);
    if e["type"] == "exceed_context_size_error" {
        return Error::ChatTooLong;
    }
    let why = e["message"].as_str().unwrap_or(body.trim());
    Error::Engine(why.chars().take(300).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(line: &str) -> Vec<Piece> {
        match read(line).unwrap() {
            Line::Pieces(p) => p,
            Line::Done => panic!("done"),
        }
    }

    // Lines copied from llama-server b13598, shortened.
    #[test]
    fn reads_every_kind_of_line() {
        assert_eq!(
            pieces(
                r#"data: {"choices":[{"finish_reason":null,"index":0,"delta":{"role":"assistant","content":null}}],"prompt_progress":{"total":32,"cache":0,"processed":8,"time_ms":73}}"#
            ),
            [Piece::Reading(8, 32)]
        );
        assert_eq!(
            pieces(r#"data: {"choices":[{"finish_reason":null,"delta":{"content":"Hello"}}]}"#),
            [Piece::Text("Hello".into())]
        );
        assert_eq!(
            pieces(r#"data: {"choices":[{"delta":{"reasoning_content":"Hm"}}]}"#),
            [Piece::Thinking("Hm".into())]
        );
        assert_eq!(
            pieces(
                r#"data: {"choices":[{"finish_reason":"length","delta":{}}],"timings":{"predicted_n":6,"predicted_per_second":60.5}}"#
            ),
            [Piece::CutShort, Piece::Speed(6, 60.5)]
        );
        assert!(pieces("").is_empty() && pieces(": ping").is_empty());
        assert!(pieces("data: not json").is_empty());
        assert!(matches!(read("data: [DONE]"), Ok(Line::Done)));
    }

    #[test]
    fn errors_are_told_apart() {
        let long = r#"{"error":{"code":400,"message":"request (6031 tokens) exceeds","type":"exceed_context_size_error"}}"#;
        assert_eq!(error(long), Error::ChatTooLong);
        assert_eq!(
            error(r#"{"error":{"message":"bad"}}"#),
            Error::Engine("bad".into())
        );
        assert_eq!(error("plain"), Error::Engine("plain".into()));
        assert!(read(r#"data: {"error":{"message":"broke"}}"#).is_err());
    }
}
