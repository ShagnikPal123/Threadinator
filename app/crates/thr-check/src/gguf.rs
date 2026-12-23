//! Reads only the header of a GGUF file: a few MB at most, never the weights.
//! Files can come from anywhere, so every length in the file is treated as a claim, not a fact.
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

/// (tensor type, weights per block, bytes per block), from the official gguf package.
#[rustfmt::skip]
const SIZES: &[(u32, u64, u64)] = &[(0, 1, 4), (1, 1, 2), (2, 32, 18), (3, 32, 20), (6, 32, 22), (7, 32, 24), (8, 32, 34), (9, 32, 40), (10, 256, 84), (11, 256, 110), (12, 256, 144), (13, 256, 176), (14, 256, 210), (15, 256, 292), (16, 256, 66), (17, 256, 74), (18, 256, 98), (19, 256, 50), (20, 32, 18), (21, 256, 110), (22, 256, 82), (23, 256, 136), (24, 1, 1), (25, 1, 2), (26, 1, 4), (27, 1, 8), (28, 1, 8), (29, 256, 56), (30, 1, 2), (34, 256, 54), (35, 256, 66), (39, 32, 17), (40, 64, 36), (41, 128, 18)];

const MAX_KEY: u64 = 1 << 16;
const MAX_TEXT: u64 = 16 << 20;
const MAX_ENTRIES: u64 = 1 << 20;

#[derive(Debug, Default, Clone, PartialEq)]
pub struct Header {
    pub arch: String,
    pub name: String,
    pub kind: String,
    pub layers: u64,
    pub context: u64,
    pub experts: u64,
    pub experts_used: u64,
    pub split_count: u64,
    /// For the size of the chat memory. 0 means the file does not say it as one number.
    pub width: u64,
    pub heads: u64,
    pub heads_kv: u64,
    pub key_length: u64,
    pub value_length: u64,
    pub window: u64,
    pub params: u64,
    pub tensors: u64,
    /// Some layers use another kind of memory than the rest, so the chat takes less room.
    pub mixed: bool,
    /// Made to compare texts, not to write them.
    pub compares: bool,
    pub has_chat_template: bool,
    pub template_mentions_tools: bool,
    /// Bytes before the weights start, and how many bytes of weights the header promises.
    pub header_bytes: u64,
    pub weight_bytes: u64,
}

fn bad(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

struct Counted<R> {
    inner: R,
    read: u64,
}

impl<R: Read> Read for Counted<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.read += n as u64;
        Ok(n)
    }
}

struct Reader<R> {
    inner: Counted<R>,
}

impl<R: Read> Reader<R> {
    fn bytes<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut b = [0; N];
        self.inner.read_exact(&mut b)?;
        Ok(b)
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn skip(&mut self, n: u64) -> io::Result<()> {
        match io::copy(&mut self.inner.by_ref().take(n), &mut io::sink())? {
            got if got == n => Ok(()),
            _ => Err(io::ErrorKind::UnexpectedEof.into()),
        }
    }
    fn text(&mut self, max: u64) -> io::Result<String> {
        let len = self.u64()?;
        if len > max {
            return Err(bad("text is too long"));
        }
        let mut buf = Vec::new(); // grows with real data, never with the claimed length
        self.inner.by_ref().take(len).read_to_end(&mut buf)?;
        if buf.len() as u64 != len {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }
    fn number(&mut self, kind: u32) -> io::Result<Option<u64>> {
        Ok(match kind {
            0 | 1 | 7 => Some(self.bytes::<1>()?[0] as u64),
            2 | 3 => Some(u16::from_le_bytes(self.bytes()?) as u64),
            4 | 5 => Some(self.u32()? as u64),
            10 | 11 => Some(self.u64()?),
            6 => self.skip(4).map(|_| None)?,
            12 => self.skip(8).map(|_| None)?,
            _ => return Err(bad("unknown value type")),
        })
    }
    fn skip_array(&mut self, depth: u8) -> io::Result<()> {
        if depth > 4 {
            return Err(bad("arrays nested too deep"));
        }
        let kind = self.u32()?;
        let n = self.u64()?;
        let size = match kind {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => {
                for _ in 0..n {
                    let len = self.u64()?;
                    self.skip(len)?;
                }
                return Ok(());
            }
            9 => {
                for _ in 0..n {
                    self.skip_array(depth + 1)?;
                }
                return Ok(());
            }
            _ => return Err(bad("unknown array type")),
        };
        self.skip(
            n.checked_mul(size)
                .ok_or_else(|| bad("array is too long"))?,
        )
    }
}

/// Also checks that the weights are really there, to catch downloads that stopped early.
pub fn read(path: &Path) -> io::Result<Header> {
    let file = File::open(path)?;
    let size = file.metadata()?.len();
    let h = parse(BufReader::with_capacity(1 << 16, file))?;
    if h.tensors > 0 && h.header_bytes.saturating_add(h.weight_bytes) > size {
        return Err(bad("the file is cut off (unfinished download?)"));
    }
    Ok(h)
}

pub fn parse(inner: impl Read) -> io::Result<Header> {
    parse_inner(inner).map_err(|e| match e.kind() {
        io::ErrorKind::UnexpectedEof => bad("the file is cut off (unfinished download?)"),
        _ => e,
    })
}

fn parse_inner(inner: impl Read) -> io::Result<Header> {
    let mut r = Reader {
        inner: Counted { inner, read: 0 },
    };
    if &r.bytes::<4>()? != b"GGUF" {
        return Err(bad("not a GGUF file"));
    }
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        return Err(bad("GGUF version not supported"));
    }
    let tensors = r.u64()?;
    let entries = r.u64()?;
    if tensors > MAX_ENTRIES || entries > MAX_ENTRIES {
        return Err(bad("too many entries"));
    }
    let mut h = Header {
        tensors,
        ..Default::default()
    };
    for _ in 0..entries {
        let key = r.text(MAX_KEY)?;
        let kind = r.u32()?;
        match kind {
            8 => {
                let v = r.text(MAX_TEXT)?;
                match key.as_str() {
                    "general.architecture" => h.arch = v,
                    "general.name" => h.name = v,
                    "general.type" => h.kind = v,
                    "tokenizer.chat_template" => {
                        h.has_chat_template = true;
                        h.template_mentions_tools = v.contains("tools");
                    }
                    _ => {}
                }
            }
            9 => r.skip_array(0)?,
            _ => {
                let Some(v) = r.number(kind)? else { continue };
                // Model keys look like "llama.block_count". The first part is the architecture.
                match key.split_once('.').map(|(_, rest)| rest).unwrap_or("") {
                    "block_count" => h.layers = v,
                    "context_length" => h.context = v,
                    "embedding_length" => h.width = v,
                    "attention.head_count" => h.heads = v,
                    "attention.head_count_kv" => h.heads_kv = v,
                    "attention.key_length" => h.key_length = v,
                    "attention.value_length" => h.value_length = v,
                    "attention.sliding_window" => h.window = v,
                    "full_attention_interval" | "ssm.conv_kernel" | "shortconv.l_cache" => {
                        h.mixed = true
                    }
                    "pooling_type" => h.compares = v > 0,
                    "expert_count" => h.experts = v,
                    "expert_used_count" => h.experts_used = v,
                    "count" if key == "split.count" => h.split_count = v,
                    _ => {}
                }
            }
        }
    }
    for _ in 0..tensors {
        r.text(MAX_KEY)?;
        let dims = r.u32()?;
        if dims > 8 {
            return Err(bad("too many dimensions"));
        }
        let mut count = 1u64;
        for _ in 0..dims {
            count = count.saturating_mul(r.u64()?);
        }
        h.params = h.params.saturating_add(count);
        let kind = r.u32()?;
        let offset = r.u64()?;
        // A type we do not know still has to hold at least one byte.
        let size = SIZES
            .iter()
            .find(|s| s.0 == kind)
            .map_or(1, |s| count.div_ceil(s.1).saturating_mul(s.2));
        h.weight_bytes = h.weight_bytes.max(offset.saturating_add(size));
    }
    h.header_bytes = r.inner.read;
    Ok(h)
}
