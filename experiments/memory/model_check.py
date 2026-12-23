"""Second check: a local model reads what the pattern filter let through.
python3 model_check.py URL FILTER_BINARY|none SET_FOLDER...   FILTER_BINARY is thr-mem-proto."""
import concurrent.futures as cf, json, pathlib, re, subprocess, sys, time, urllib.request
url, binary, sets = sys.argv[1], sys.argv[2], sys.argv[3:]
RULES = """You check a note before it is saved to disk. List every piece of text in it that is a real secret value: a password, PIN or lock code, an API key or token, a private key, a recovery code, a payment card number or its security code, or a personal ID or bank number (passport, tax, national insurance, licence, student, account).
Copy each value exactly as written, without its label. Text like [removed: key] is already handled, so ignore it.
Not secrets: placeholders, variable names, code that reads a secret from somewhere, file names and paths, web addresses, commit hashes, checksums, fingerprints, UUIDs, version, build or order numbers, phone numbers, dates, sizes, speeds, and general advice.
Most notes have none. Then answer with an empty list."""
SHOTS = [("Lena's locker opens with 7718 btw", ["7718"]), ("build 88213 of the engine, sha256 5f1c09ab77e2", []), ("the token count went from 900 to 1200", []),
         ("login for the forum: rook / gr4vel-Hat", ["gr4vel-Hat"]), ("set API_TOKEN in the environment first", [])]
SCHEMA = {"type": "object", "properties": {"secrets": {"type": "array", "items": {"type": "string"}}}, "required": ["secrets"]}
def ask(t):
    m = [{"role": "system", "content": RULES}]
    for a, b in SHOTS: m += [{"role": "user", "content": a}, {"role": "assistant", "content": json.dumps({"secrets": b})}]
    m.append({"role": "user", "content": t})
    b = {"messages": m, "temperature": 0, "max_tokens": 300, "chat_template_kwargs": {"enable_thinking": False}, "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": SCHEMA}}}
    r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=200))
    try: return [s for s in json.loads(r["choices"][0]["message"]["content"])["secrets"] if s.strip() and s in t and len(s) > 3 and not re.search(r"\[removed|your|^<.*>$|x{4}", s, re.I)]
    except ValueError: return []
def clean(t): return t if binary == "none" else subprocess.run([binary, "clean"], input=t, capture_output=True, text=True).stdout
def run(r):
    a = clean(r["text"]); s = time.time(); found = ask(a); b = a
    for x in sorted(found, key=len, reverse=True): b = b.replace(x, "[removed: secret]")
    return r, a, b, found, time.time() - s
for d in sets:
    for f in ("secrets", "harmless"):
        rows = [json.loads(l) for l in (pathlib.Path(d) / f"{f}.jsonl").open()]
        with cf.ThreadPoolExecutor(4) as ex: res = list(ex.map(run, rows))
        if f == "secrets":
            left = lambda t, r: any(x in t for x in r["secret"])
            print(f"{d} secrets: {len(rows)}; got past patterns {sum(left(a, r) for r, a, *_ in res)}; got past both {sum(left(b, r) for r, a, b, *_ in res)}")
            for r, a, b, *_ in res:
                if left(b, r): print("   LEAK", r["id"], repr(b)[:200])
        else:
            bad = [(r["id"], x) for r, a, b, x, _ in res if b != a]
            print(f"{d} harmless: {len(rows)}; changed by the model {len(bad)}", *bad, sep="\n   ")
        print("   middle time per note, 4 at once: %.1f s" % sorted(x[-1] for x in res)[len(res) // 2])
