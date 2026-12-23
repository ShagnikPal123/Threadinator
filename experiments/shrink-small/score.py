"""Score GGUF files against the original with llama.cpp's own KL tool, on text no method ever saw.
usage: python score.py BASE.gguf TEXT_DIR RESULTS.json CTX CHUNKS model.gguf [more.gguf ...]   (LLAMA_LIB set)"""
import datetime, json, os, re, subprocess, sys
base, tdir, res, ctx, ch, *models = sys.argv[1:]; B = os.environ["LLAMA_LIB"] + "/llama-perplexity"; TESTS = ["news", "rust", "hamlet"]
run = lambda m, t, *a: subprocess.run(c := [B, "-m", m, "-f", f"{tdir}/test_{t}.txt", "-c", ctx, "-b", "2048", "--chunks", ch, "-t", "4", *a], capture_output=True, text=True, errors="replace")
for m in models:
    out = json.load(open(res)) if os.path.exists(res) else {}; r = dict(file_bytes=os.path.getsize(m), date=datetime.date.today().isoformat(), ctx=int(ctx), chunks=int(ch), build="llama-cpp-python 0.3.38 vendored llama.cpp f5e6915, -march=native, CPU")
    for t in TESTS:
        lg = f"{base}.{t}.{ctx}.{ch}.logits"
        if not os.path.exists(lg): assert run(base, t, "--kl-divergence-base", lg).returncode == 0
        o = run(m, t, "--kl-divergence", "--kl-divergence-base", lg); s = o.stdout + o.stderr
        g = lambda p: [float(x) for x in re.search(p + r"\s*:?\s*([-\d.]+) ±\s*([-\d.]+)", s).groups()]
        k, p, q = g("Mean    KLD"), g("Same top p"), g(r"Mean PPL\(Q\)"); r[t] = dict(kl=k[0], kl_se=k[1], top1=p[0], ppl=q[0])
    r["kl_mean"] = round(sum(r[t]["kl"] for t in TESTS) / 3, 6); n = os.path.basename(m).removesuffix(".gguf"); out[n] = r; json.dump(out, open(res, "w"), indent=1)
    print(f"{n:34s} {r['file_bytes']/1e6:7.1f} MB  mean KL {r['kl_mean']:.4f} | " + "  ".join(f"{t} KL {r[t]['kl']:.4f} top {r[t]['top1']:.1f}% ppl {r[t]['ppl']:.2f}" for t in TESTS), flush=True)
