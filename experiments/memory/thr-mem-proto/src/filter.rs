//! Removes passwords, keys, card numbers and ID numbers from text before it is saved.
//! It is a list of patterns, so it can miss things. It never claims otherwise.
use regex::{Captures, Regex};
use std::sync::LazyLock;

#[derive(Debug, Clone, PartialEq)]
pub struct Hit { pub start: usize, pub end: usize, pub kind: &'static str }

macro_rules! re { ($n:ident, $s:expr) => { static $n: LazyLock<Regex> = LazyLock::new(|| Regex::new($s).unwrap()); } }

// A private key block. If the END line is missing, everything after BEGIN goes.
re!(PEM, r"(?s)-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----.*?(?:-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----|\z)");
// Keys whose maker gives them a recognisable start.
re!(VENDOR, r"(?x)\b(?:
  sk-[A-Za-z0-9_-]{16,} | [srp]k_(?:live|test)_[A-Za-z0-9]{10,} | whsec_[A-Za-z0-9+/=]{16,}
 |gh[pousr]_[A-Za-z0-9]{20,} | github_pat_[A-Za-z0-9_]{20,} | gl(?:pat|ptt|rt|dt|cbt|ft|soat|imt|agent|oas|ffct)-[A-Za-z0-9_-]{16,}
 |xox[a-z]-[A-Za-z0-9-]{10,} | xapp-[A-Za-z0-9-]{10,} | (?:AKIA|ASIA|ABIA|ACCA)[A-Z0-9]{16}
 |AIza[A-Za-z0-9_-]{30,} | ya29\.[A-Za-z0-9_-]{16,} | GOCSPX-[A-Za-z0-9_-]{16,}
 |hf_[A-Za-z0-9]{16,} | npm_[A-Za-z0-9]{20,} | pypi-[A-Za-z0-9_-]{16,} | SG\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}
 |do[opr]_v1_[a-f0-9]{20,} | shp(?:at|ca|pa|ss)_[A-Za-z0-9]{16,} | (?:nvapi|xai|pplx|gsk|figd|tskey|sntrys|dapi|PMAK|r8|rnd|sbp|ntn|secret|lin_api|dckr_pat|hvs|pat|key|EAAC)[-_.][A-Za-z0-9_.-]{20,}
 |eyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}(?:\.[A-Za-z0-9_-]+)? | AGE-SECRET-KEY-1[A-Z0-9]{20,}
 |\d{8,10}:[A-Za-z0-9_-]{34,36} | [MNO][A-Za-z0-9_-]{22,27}\.[A-Za-z0-9_-]{6}\.[A-Za-z0-9_-]{27,40}
 |(?:AC|SK)[a-f0-9]{32}
)");
re!(HOOK, r"hooks\.slack\.com/(?:services|workflows)/([A-Za-z0-9/_-]{10,})|discord(?:app)?\.com/api/webhooks/([A-Za-z0-9/_-]{10,})");
re!(URL_PW, r"[A-Za-z][A-Za-z0-9+.-]*://[^\s:/@]*:([^\s/]+)@");
re!(URL_ARG, r"(?i)[?&;](?:[a-z_-]*(?:key|token|secret|password|passwd|pwd|sig|signature))=([^\s&#]{6,})");
re!(CLI_U, r#"(?:\s-u|--user|--proxy-user)[ =]["']?[^\s:"']+:([^\s"']+)"#);
re!(CLI_P, r#"(?i)\b(?:mysql|mysqldump|mariadb|mongo|mongosh|sshpass|plink|7z|unzip|zip)\b[^\n]*?\s-p ?["']?([^\s"']+)"#);
re!(CLI_A, r#"\bredis-cli\b[^\n]*?\s-a ?["']?([^\s"']+)"#);
re!(CLI_LONG, r#"(?i)--(?:[a-z-]*(?:password|passwd|token|secret|api-?key|passphrase))[ =]["']?([^\s"']+)"#);
re!(AUTH, r"(?i)\b(?:bearer|basic)\s+([A-Za-z0-9._~+/=-]{12,})");
// name = value, name: value, "name": "value". An optional line break after a colon.
re!(ASSIGN, r#"(?i)([A-Za-z0-9_.-]*(?:password|passwd|passwort|passphrase|passcode|passkey|pwd|pass|pw|psk|secret|token|credentials?|api[_ -]?key|access[_ -]?key|private[_ -]?key|secret[_ -]?key|encryption[_ -]?key|signing[_ -]?key|auth[_ -]?key|account[_ -]?key|license[_ -]?key|key))["'`*]*(?:\s*\([^)\n]{1,30}\))?[ \t]*(?::=|=>|[:=])[ \t]*(?:\n[ \t]*)?(?:"([^"\n]+)"|'([^'\n]+)'|`([^`\n]+)`|([^\s"'`,;]+))"#);
re!(PHRASE, r"(?i)\b(?:passphrase|seed phrase|recovery phrase|mnemonic)\b[^\n:=]{0,40}(:|=|\bis\b)[ \t]*\n?([^\n]+)");
// "the wifi password is ...", "pw for the lab is ...", "changed my password to ..."
re!(SAY, r#"(?i)\b(?:password|passwd|passcode|pass code|passwort|kennwort|contraseña|mot de passe|senha|wachtwoord|pwd|pw|pin(?: code| number)?|door code|gate code|alarm code|entry code|lock code|combination|combo|login|lock|locker|safe)\b(?:[ \t]+[^\s:=.]+){0,8}?[ \t]*(?:\b(?:is|ist|es|est|was|are|to|be|as|now|remains|still)\b|[:=]|->|→)[ \t]*(?:now |still |just |set to |called |literally |probably )*["'`“‘]?([^\s"'`”’]+)"#);
re!(USE, r#"(?i)\b(?:use|enter|type|try|with)[ \t]+(?:the |this |my )?(?:password|passcode|pw|pwd|pin)[ \t]+["'`“]?([^\s"'`”]+)"#);
re!(LOGIN, r"(?i)\b(?:log ?in|sign ?in|credentials?|creds|account|user(?:name)?|ssh)\b[^\n]{0,50}?\s([^\s/|:,]+)[ \t]*(?:/|\||:|,|\band\b)[ \t]*([^\s,;]{6,})");
re!(CODES, r"(?i)\b(?:recovery|backup|2fa|scratch|one-time|emergency)[ -]?(?:recovery |backup |login )?(?:codes?|keys?)\b[^\n:]{0,80}(?::|\n)");
re!(CODE_LINE, r"^[\s,;*•>-]*(?:\(?\d{1,2}[.):] +)?((?:[A-Za-z0-9]{3,}(?:-[A-Za-z0-9]{3,})*[\s,;/|]*)+)$");
re!(CODE1, r"[A-Za-z0-9]{3,}(?:-[A-Za-z0-9]{3,})*");
// "password abc123" with nothing in between, as in .netrc files
re!(BARE, r#"(?i)\b(?:password|passwd|passphrase|passcode|pwd|pw|psk)[ \t]+["'`]?([^\s"'`]{6,})"#);
// A long mixed code on a line that talks about a key or token.
re!(KEYWORD, r"(?i)\b(?:api|key|token|secret|credential|licen[cs]e key|client[_ ]?id|webhook)s?\b|_(?:key|token|secret)\b");
re!(LONG, r"[A-Za-z0-9_+/=.~-]{16,}");
re!(NOT_KEY, r"(?i)\b(?:commit|sha-?(?:1|256|512)|md5|checksum|hash|digest|tokens?/s|tokens per)\b");
re!(CODE, r"^(?:[a-z_][a-z0-9_.]*\(|(?:sys|os|self|this|process)\.|[a-z_]+=)|^[>|&]");
re!(CARD, r"\b\d(?:[ .-]?\d){12,18}\b");
re!(CVV, r"(?i)\b(?:cvv2?|cvc2?|cid|csc|security code|sec code|card code|code on the back)\b[^\d\n]{0,20}(\d{3,4})\b");
re!(CARD_NEAR, r"(?i)\b(?:exp(?:iry|ires|iration)?|valid)\b");
re!(SSN, r"\b(\d{3})[- ](\d{2})[- ](\d{4})\b");
// An ID word, a few words, then a code with at least 5 digits.
re!(ID, r"(?i)\b(?:ssn|social(?: security)?(?: number| no\.?| #)?|itin|ein|tin|tax(?:payer)? ?(?:id|number|no)|vat(?: id| number| no)?|passport|driver'?s?'? licen[cs]e|driving licen[cs]e|licen[cs]e (?:number|no\.?|#)|dl|(?:student|national|state|employee|member|patient|personal|government|school|campus) ?(?:id|number|no\.?|identification)|uin|id (?:number|card)|routing|aba|sort code|acct|account|bank|checking|savings|medicare|insurance (?:id|number)|nhs)\b([^\d\n]{0,40}?)\b([A-Z]{0,9}[-]?\d[A-Z0-9]*(?:[- ]\d[A-Z0-9]*)*)\b");
re!(NATID, r"(?i)\b(?:aadhaa?r|cpf|cnpj|curp|nif|nie|dni|tfn|sin|bsn|pesel|ni(?: number| no\.?)|nino|national insurance(?: number| no\.?)?|codice fiscale|steuer-?id|nhs(?: number| no\.?)?)\b[^A-Za-z0-9\n]{0,8}(?:is )?((?:[A-Z]{1,6}[ .-]?)?\d[\d .-]{4,18}\d(?:[ -]?[A-Z]\b)?)");
re!(ACCT_AFTER, r"(?i)\b(?:acct|account)\b[^\d\n]{0,25}(\d[\d -]{5,}\d)\b");
re!(IBAN, r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b");

fn luhn(d: &str) -> bool {
    let s: u32 = d.bytes().rev().enumerate().map(|(i, b)| {
        let n = (b - b'0') as u32;
        if i % 2 == 1 { let m = n * 2; if m > 9 { m - 9 } else { m } } else { n }
    }).sum();
    s % 10 == 0
}
fn card_start(d: &str) -> bool {
    let p = |n: usize| d[..n].parse::<u32>().unwrap_or(0);
    match d.len() {
        13 | 19 => d.starts_with('4') || d.starts_with('6'),
        14 => matches!(p(2), 30 | 36 | 38 | 39),
        15 => matches!(p(2), 34 | 37),
        16 => d.starts_with('4') || matches!(p(2), 51..=55 | 35 | 65 | 62) || matches!(p(4), 2221..=2720 | 6011 | 6440..=6499),
        17 | 18 => matches!(p(2), 50 | 56..=69),
        _ => false,
    }
}
fn iban_ok(s: &str) -> bool {
    let c: String = s.chars().filter(|c| *c != ' ').collect();
    if c.len() < 15 || c.len() > 34 { return false }
    let mut r = 0u32;
    for ch in c[4..].chars().chain(c[..4].chars()) {
        let v = ch.to_digit(36).unwrap_or(0);
        r = (if v > 9 { r * 100 } else { r * 10 } + v) % 97;
    }
    r == 1
}

const PLAIN: &str = " a an the my your his her their our its it this that these those not no none never always only also just very too so and or but if then than when where who what which how why \
required wrong right correct incorrect invalid valid missing empty blank stored saved kept set reset changed updated expired hidden visible safe secure weak strong short long same different old new needed used unused \
encrypted hashed salted protected shared public private secret known unknown forgotten lost gone fine ok okay good bad on off in at by for from of to with without under over inside via as be been being is was are were \
asked checked sent read written generated created removed deleted rejected accepted denied allowed handled passed typed entered printed logged leaked exposed redacted masked optional mandatory case-sensitive \
manager reset field prompt box page form screen policy rules protected-mode something anything nothing everything someone longer shorter stronger better worse stale unique random \
goes lives comes stays belongs should must can will may might would could has have had do does did working broken failing up down out here there now later today tomorrow before after until \
at least about around between per each every any all some more less most enough one two three four five six seven eight nine ten twice once \
string str bool int none null nil undefined true false default example placeholder changeme todo tbd n/a bitwarden keepass 1password lastpass \
password passwd pass pwd pw passphrase secret token key user username login ";

fn plain_word(v: &str) -> bool {
    let w = v.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase();
    w.is_empty() || PLAIN.contains(&format!(" {w} "))
}
/// Values that are clearly not a secret: placeholders, variables and code.
fn not_a_value(v: &str) -> bool {
    let l = v.to_lowercase();
    let t = v.trim_end_matches([')', ';', ',', '.']);
    plain_word(v) || l.starts_with("[removed") || (v.starts_with('<') && t.contains('>')) || v.starts_with(['$', '%', '{'])
        || (v.starts_with('[')) || l.contains("your_") || l.contains("your-") || l.starts_with("your") || l.contains("_here") || l.contains("xxxx")
        || l.contains("****") || l.contains("...") || v.contains('…') || l.contains("environ") || l.contains("getenv") || l.contains("env::") || l.contains(".env")
        || l.contains("env.") || l.contains("env(") || l.contains("getpass") || l.contains("input(") || l.contains("prompt(") || l.contains("config.") || l.contains("settings.") || l.contains("args.") || l.contains("self.")
        || l.starts_with("http") || l.starts_with("file:") || l.starts_with("replace")
        || (t != v && v.contains('(')) || v.contains("::")
}
fn mixed(v: &str) -> bool {
    v.chars().any(|c| c.is_ascii_digit()) && v.chars().any(|c| c.is_ascii_alphabetic())
}
fn has_odd(v: &str) -> bool { let t = v.trim_end_matches(['.', ',', '!', '?', ')', ';', ':']); t.chars().any(|c| !c.is_alphabetic() && c != '-' && c != '\'') }
/// Words, numbers and short bits joined by dashes, such as a web address or a file name.
fn wordy(v: &str) -> bool { v.split(['-', '_', '/', '.', '=']).all(|p| (p.len() <= 18 && p.chars().all(|c| c.is_alphabetic())) || p.chars().all(|c| c.is_ascii_digit()) || p.len() <= 5) }
fn is_pathy(v: &str) -> bool { v.starts_with('/') || v.starts_with("./") || v.starts_with("~/") || v.contains(":\\") }

pub fn find(text: &str) -> Vec<Hit> {
    // Our own marks must not look like "password: value" on a second pass. Same length, so positions hold.
    let text = &text.replace("[removed: ", "[removed__");
    let mut h: Vec<Hit> = vec![];
    let mut add = |m: regex::Match, kind| h.push(Hit { start: m.start(), end: m.end(), kind });
    let last = |c: &Captures| -> Option<(usize, usize)> { (1..c.len()).rev().find_map(|i| c.get(i)).map(|m| (m.start(), m.end())) };
    let mk = |s: usize, e: usize| { let mut e = e; while e > s + 4 && text[s..e].ends_with(['.', ',', ';', ':', ')', '?']) { e -= 1 } (s, e) };
    let mut spans: Vec<(usize, usize, &'static str)> = vec![];

    for m in PEM.find_iter(text) { add(m, "private key") }
    for m in VENDOR.find_iter(text) { if !not_a_value(m.as_str()) && (mixed(m.as_str()) || m.len() > 30 || ["AKIA", "ASIA"].contains(&&m.as_str()[..4])) && !wordy(m.as_str()) { add(m, "key") } }
    for c in HOOK.captures_iter(text) { if let Some((s, e)) = last(&c) { spans.push((s, e, "key")) } }
    for c in URL_PW.captures_iter(text) { let m = c.get(1).unwrap(); if !not_a_value(m.as_str()) { add(m, "password") } }
    for c in URL_ARG.captures_iter(text) { let m = c.get(1).unwrap(); if !not_a_value(m.as_str()) { add(m, "key") } }
    for r in [&*CLI_U, &*CLI_P, &*CLI_A, &*CLI_LONG] { for c in r.captures_iter(text) { let m = c.get(1).unwrap(); if !not_a_value(m.as_str()) && !is_pathy(m.as_str()) { add(m, "password") } } }
    for c in AUTH.captures_iter(text) { let m = c.get(1).unwrap(); if !not_a_value(m.as_str()) && m.as_str().chars().any(|c| c.is_ascii_digit() || c == '=') { add(m, "key") } }

    for c in ASSIGN.captures_iter(text) {
        let name = c[1].to_lowercase();
        let quoted = c.get(5).is_none();
        let (s, e) = last(&c).unwrap();
        let (s, e) = if quoted { (s, e) } else { mk(s, e) };
        let v = &text[s..e];
        // On the next line, only a value that stands alone counts: "if not password:" is code.
        let below = text[c.get(1).unwrap().end()..s].contains('\n');
        if below && !text[e..].lines().next().unwrap_or("").trim().is_empty() { continue }
        if not_a_value(v) || is_pathy(v) || (!quoted && CODE.is_match(v)) { continue }
        let bits: Vec<&str> = name.split(|c: char| !c.is_alphanumeric()).collect();
        let short = |b: &str| ["pass", "pwd", "pw", "psk"].iter().any(|k| b.strip_suffix(k).is_some_and(|r| ["", "db", "my", "user", "admin", "root", "smtp", "ftp", "mail", "wifi", "wpa", "login", "sudo"].contains(&r)));
        if ["pw", "pwd", "pass", "psk"].iter().any(|k| name.ends_with(k)) && !bits.last().is_some_and(|b| short(b)) { continue } // "bpw", "bypass"
        let pw = bits.iter().any(|b| short(b)) || ["passw", "passp", "passc", "passk", "credential"].iter().any(|k| name.contains(k));
        if pw {
            if name.ends_with("pass") && !quoted && !has_odd(v) { continue } // "tests pass: all"
            if v.chars().count() >= 4 || (v.chars().all(|c| c.is_ascii_digit()) && v.len() >= 3) { spans.push((s, e, "password")) }
        } else {
            // keys and tokens: long enough and not a plain word or number
            let code = v.len() >= 8 && !v.contains(' ') && (mixed(v) || v.len() >= 20) && !v.contains(".gguf");
            if code { spans.push((s, e, "key")) }
        }
    }
    for c in PHRASE.captures_iter(text) {
        let m = c.get(2).unwrap();
        let words = m.as_str().split_whitespace().count();
        if words >= 3 && words <= 26 && !m.as_str().contains("[removed") && (&c[1] != "is" || !plain_word(m.as_str().split_whitespace().next().unwrap())) { add(m, "password") }
    }
    for r in [&*SAY, &*USE] {
        for c in r.captures_iter(text) {
            let m = c.get(1).unwrap();
            let (s, e) = mk(m.start(), m.end());
            let v = &text[s..e];
            let word = c[0].to_lowercase();
            let pinlike = ["pin", "code", "comb", "lock", "safe"].iter().any(|k| word.contains(k)) && !word.contains("pass");
            if not_a_value(v) || is_pathy(v) { continue }
            if pinlike { if v.chars().filter(|c| c.is_ascii_digit()).count() >= 4 && v.len() <= 12 { spans.push((s, e, "password")) } continue }
            let ends = text[e..].trim_start_matches(['"', '\'', '`', '.', ',', '”']).trim_start_matches([' ', '\t']);
            let end_of_sentence = ends.is_empty() || ends.starts_with('\n') || text[e..].starts_with(['.', ',', '"', '\'', '`', '”']);
            if v.chars().count() >= 4 && (has_odd(v) || end_of_sentence || v.chars().skip(1).any(|c| c.is_uppercase())) { spans.push((s, e, "password")) }
        }
    }
    for c in LOGIN.captures_iter(text) {
        let m = c.get(2).unwrap(); let (s, e) = mk(m.start(), m.end()); let v = &text[s..e];
        let odd = v.chars().any(|c| c.is_ascii_digit()) && v.chars().any(|c| c.is_ascii_alphabetic());
        let line = text[..s].rfind('\n').map_or(0, |i| i + 1);
        if odd && !NOT_KEY.is_match(&text[line..e]) && !CODE.is_match(v) && !not_a_value(v) && !is_pathy(v) && !v.contains('/') && !v.contains(".com") && !v.contains(".md") { spans.push((s, e, "password")) }
    }
    for c in BARE.captures_iter(text) {
        let m = c.get(1).unwrap(); let (s, e) = mk(m.start(), m.end()); let v = &text[s..e];
        if mixed(v) && !not_a_value(v) && !is_pathy(v) && !CODE.is_match(v) && !wordy(v) { spans.push((s, e, "password")) }
    }
    for c in CODES.find_iter(text) {
        // Lines after the heading that hold nothing but codes.
        let mut at = c.end();
        for line in text[c.end()..].split_inclusive('\n').take(24) {
            let body = line.trim_end();
            if !body.trim().is_empty() {
                let Some(g) = CODE_LINE.captures(body).and_then(|x| x.get(1)) else { break };
                let all: Vec<_> = CODE1.find_iter(g.as_str()).collect();
                let codes = all.iter().all(|m| m.len() >= 6 && (m.as_str().contains('-') || m.as_str().chars().any(|c| c.is_ascii_digit()) || (all.len() > 1 && m.len() == all[0].len())));
                if !codes { break }
                for m in all { spans.push((at + g.start() + m.start(), at + g.start() + m.end(), "recovery code")) }
            }
            at += line.len();
        }
    }
    let mut pos = 0;
    for line in text.split_inclusive('\n') {
        if KEYWORD.is_match(line) && !NOT_KEY.is_match(line) {
            for m in LONG.find_iter(line) {
                let v = m.as_str();
                let kinds = [v.chars().any(|c| c.is_ascii_lowercase()), v.chars().any(|c| c.is_ascii_uppercase()), v.chars().any(|c| c.is_ascii_digit())].iter().filter(|x| **x).count();
                let digits = v.chars().filter(|c| c.is_ascii_digit()).count();
                if kinds >= 2 && digits >= 3 && !wordy(v) && !is_pathy(v) && !not_a_value(v) && !v.contains(".gguf") && !v.contains("//") { spans.push((pos + m.start(), pos + m.end(), "key")) }
            }
        }
        pos += line.len();
    }
    let mut any_card = false;
    for m in CARD.find_iter(text) {
        let d: String = m.as_str().chars().filter(|c| c.is_ascii_digit()).collect();
        if card_start(&d) && luhn(&d) { any_card = true; add(m, "card number") }
    }
    for c in CVV.captures_iter(text) { if any_card || CARD_NEAR.is_match(text) || text.len() < 200 { add(c.get(1).unwrap(), "card code") } }
    for c in SSN.captures_iter(text) {
        if &c[1] != "000" && &c[1] != "666" && !c[1].starts_with('9') && &c[2] != "00" && &c[3] != "0000" { add(c.get(0).unwrap(), "ID number") }
    }
    for c in ID.captures_iter(text) {
        let m = c.get(2).unwrap(); let digits = m.as_str().chars().filter(|c| c.is_ascii_digit()).count();
        if digits >= 6 || (digits >= 5 && c[1].trim().len() < 12) { add(m, "ID number") }
    }
    for r in [&*ACCT_AFTER, &*NATID] { for c in r.captures_iter(text) { add(c.get(1).unwrap(), "ID number") } }
    for m in IBAN.find_iter(text) { if iban_ok(m.as_str()) { add(m, "ID number") } }

    h.extend(spans.into_iter().map(|(start, end, kind)| Hit { start, end, kind }));
    h.sort_by_key(|x| (x.start, std::cmp::Reverse(x.end)));
    let mut out: Vec<Hit> = vec![];
    for x in h { match out.last_mut() { Some(l) if x.start < l.end => l.end = l.end.max(x.end), _ => out.push(x) } }
    out
}

/// The text that is safe to save, plus what was taken out.
pub fn clean(text: &str) -> (String, Vec<Hit>) {
    let hits = find(text);
    let mut out = String::with_capacity(text.len());
    let mut at = 0;
    for x in &hits { out += &text[at..x.start]; out += "[removed: "; out += x.kind; out += "]"; at = x.end }
    out += &text[at..];
    (out, hits)
}
