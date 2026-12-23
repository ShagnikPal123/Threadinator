"""Meaning vectors for LoCoMo turns and questions, through a llama-server run with --embeddings. usage: embed.py locomo10.json URL out.npz"""
import sys, json, urllib.request, numpy as np, data
def emb(url, xs):
    o = []
    for i in range(0, len(xs), 64):
        r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/embeddings", json.dumps({"input": xs[i:i+64]}).encode(), {"Content-Type": "application/json"})))
        o += [d["embedding"] for d in sorted(r["data"], key=lambda d: d["index"])]
    v = np.array(o, dtype=np.float32); return v / np.linalg.norm(v, axis=1, keepdims=True)
if __name__ == "__main__":
    Z = {}
    for sid, turns, qa in data.locomo(sys.argv[1]):
        Z[sid + "/t"] = emb(sys.argv[2], [f"title: none | text: {s}: {x}" for _, s, x in turns])
        Z[sid + "/q"] = emb(sys.argv[2], ["task: search result | query: " + q["q"] for q in qa]); print(sid, flush=True)
    np.savez(sys.argv[3], **Z)
