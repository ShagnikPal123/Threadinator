"""Save a read chat to disk, restart the server, load it back: time, size, same answer? usage: disk.py locomo10.json START_COMMAND PORT tokens"""
import sys, json, time, subprocess, urllib.request, os, data, recall
path, cmd, port, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); U = f"http://127.0.0.1:{port}"
def post(p, b): return json.load(urllib.request.urlopen(urllib.request.Request(U + p, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900))
def start():
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    while True:
        time.sleep(.5)
        try: urllib.request.urlopen(U + "/health"); return p
        except OSError: pass
def stop(p): subprocess.run(["pkill", "-x", "llama-server"]); p.wait()
def ask(h): return post("/completion", {"prompt": h + "\n\nMelanie:", "n_predict": 16, "temperature": 0, "id_slot": 0, "cache_prompt": True})
sid, turns, _ = next(data.locomo(path)); ch = recall.Chat(turns); h = ch.show(range(ch.recent(n), len(turns)))
p = start(); a = ask(h); c = ask(h); s = post("/slots/0?action=save", {"filename": "t.bin"}); stop(p)
os.system("sync; echo 3 > /proc/sys/vm/drop_caches")   # so the file really comes from the disk
p = start(); r = post("/slots/0?action=restore", {"filename": "t.bin"}); b = ask(h); stop(p)
print(json.dumps({"tokens": s["n_saved"], "file_MB": round(s["n_written"] / 1e6, 1), "text_KB": round(len(h.encode()) / 1e3, 1), "read_s": round(a["timings"]["prompt_ms"] / 1e3, 1),
    "save_s": round(s["timings"]["save_ms"] / 1e3, 2), "restore_s": round(r["timings"]["restore_ms"] / 1e3, 2), "reread_tokens": b["timings"]["prompt_n"], "reload_equals_kept_in_memory": c["content"] == b["content"], "kept_in_memory_equals_first_read": a["content"] == c["content"], "texts": [a["content"], c["content"], b["content"]]}))
